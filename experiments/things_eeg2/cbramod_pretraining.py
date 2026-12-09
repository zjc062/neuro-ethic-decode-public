"""Paired CBraMod initialization experiment on genuine 200 Hz THINGS-EEG2 epochs."""

from __future__ import annotations

import csv
import fcntl
import math
import random
import statistics
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import (
    archived_checkpoints_match,
    current_config_paths,
    retrieval,
    stimulus_splits_path,
    trials_path,
)

ARMS = ("pretrained", "random")
VARIANTS = ("aligned", "pairing_control", "no_eeg_prior")


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RetrievalModel(nn.Module):
    """Map a genuine one-second EEG epoch into the 512-dimensional image space.

    Parameters
    ----------
    seed : int
        Random backbone seed. Both arms initialize the projection head at seed + 10000.
    dropout : float
        Drop probability for the backbone and the two hidden projection layers.
    backbone_weights : str or Path, optional
        Local Braindecode CBraMod safetensors file applied before removing the
        reconstruction projection. With no file, the backbone uses its initializer.

    Attributes
    ----------
    backbone : braindecode.models.CBraMod
        Trainable encoder returning one 200-dimensional token per EEG channel.
    head : torch.nn.Sequential
        Projects the flattened 63 tokens into CLIP image space.
    """

    def __init__(self, seed=33, dropout=0.1, backbone_weights=None):
        super().__init__()
        from braindecode.models import CBraMod

        _seed_all(seed)
        self.backbone = CBraMod(
            n_chans=63,
            n_times=200,
            sfreq=200,
            drop_prob=dropout,
            return_encoder_output=True,
        )
        if backbone_weights is not None:
            from safetensors.torch import load_file

            self.backbone.load_state_dict(
                load_file(str(backbone_weights), device="cpu"), strict=True
            )
        self.backbone.proj_out = nn.Identity()
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad_(name != "patch_embedding.mask_encoding")
        _seed_all(seed + 10000)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(63 * 200, 800),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(800, 200),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(200, 512),
        )

    def forward(self, values):
        """Compute unnormalized EEG query embeddings.

        Parameters
        ----------
        values : torch.Tensor
            Batch of shape (trials, 63, 200), in baseline-corrected microvolts / 100.

        Returns
        -------
        torch.Tensor
            One 512-dimensional vector per trial or averaged query.
        """
        tokens = self.backbone(values)
        if tokens.shape[1:] != (63, 1, 200):
            raise ValueError(f"Unexpected CBraMod token shape {tokens.shape}")
        return self.head(tokens)


def _settings(config, subject, seed):
    settings = dict(
        current_config_paths(retrieval.read_json(config)),
        subject=int(subject),
        seed=int(seed),
    )
    base = retrieval.load_retrieval_config(settings["base_config"])
    if settings["seed"] != base["seed"] or settings["subject"] not in base["subjects"]:
        raise ValueError(
            "Participant or seed does not match the reference retrieval design"
        )
    return settings, base


def _subject_dir(settings):
    return (
        Path(settings["run_root"])
        / f"seed-{settings['seed']:02d}"
        / f"sub-{settings['subject']:02d}"
    )


def _epochs_path(settings):
    return (
        Path(settings["cached_epochs_root"])
        / f"sub-{settings['subject']:02d}"
        / "epochs_200hz.npy"
    )


def _configure_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def prepare_epochs(config, subject, seed=33):
    """Adapt the 1000 Hz FIF recordings at exactly the prepared trial boundaries.

    Parameters
    ----------
    config : str or Path
        Matched-training JSON specifying the prepared trial table and epoch cache.
    subject : int
        THINGS-EEG2 participant number.
    seed : int
        The seed used to select rows in the reference trial table.

    Notes
    -----
    Writes a float32 (trials, 63, 200) NPY in the row order of the trial table. Polyphase resampling
    precedes scaling to microvolts, subtraction of the first 40-sample baseline,
    and division by 100. Each one-second window starts 200 ms before stimulus onset.
    """
    import mne
    from scipy.signal import resample_poly

    settings, base = _settings(config, subject, seed)
    prepared = Path(base["scratch"]) / f"sub-{int(subject):02d}"
    metadata = retrieval.read_json(prepared / "prepared.json")
    if metadata["config"] != base:
        raise ValueError("The prepared trials use a different retrieval configuration")
    records = pd.read_csv(trials_path(prepared))
    if not np.array_equal(records.epoch_row.to_numpy(), np.arange(len(records))):
        raise ValueError("Reference epoch rows are not contiguous and ordered")
    output = _epochs_path(settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npy", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        epochs = np.lib.format.open_memmap(
            temporary, mode="w+", dtype="float32", shape=(len(records), 63, 200)
        )
        for source, trials in records.groupby("source", sort=True):
            with mne.io.read_raw_fif(source, preload=False, verbose="ERROR") as raw:
                picks = mne.pick_types(
                    raw.info, eeg=True, eog=False, stim=False, exclude=[]
                )
                if (
                    raw.info["sfreq"] != 1000
                    or [raw.ch_names[p] for p in picks] != metadata["channels"]
                ):
                    raise ValueError(
                        f"Unexpected sample rate or channel order in {source}"
                    )
                trials = trials.sort_values("onset_sample")
                for begin in range(0, len(trials), 64):
                    batch = trials.iloc[begin : begin + 64]
                    samples = batch.onset_sample.to_numpy(np.int64)
                    first, last = int(samples.min()) - 200, int(samples.max()) + 800
                    if first < 0 or last > raw.n_times:
                        raise ValueError("Reference epoch falls outside recording")
                    signal = raw.get_data(picks=picks, start=first, stop=last)
                    indices = samples[:, None] - first + np.arange(-200, 800)[None]
                    data = signal[:, indices].transpose(1, 0, 2)
                    values = resample_poly(data, 1, 5, axis=-1, padtype="constant") * 1e6
                    values -= values[:, :, :40].mean(axis=-1, keepdims=True)
                    values /= 100
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite 200 Hz EEG")
                    epochs[batch.epoch_row.to_numpy()] = values.astype(np.float32)
        epochs.flush()
        del epochs
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _predict(model, arrays, batch_size, device):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(arrays), batch_size):
            x = np.array(arrays[start : start + batch_size], dtype=np.float32, copy=True)
            chunks.append(model(torch.as_tensor(x, device=device)).cpu().numpy())
    return np.concatenate(chunks)


def _save_checkpoint(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _open_epochs(settings, records):
    epochs = np.load(_epochs_path(settings), mmap_mode="r", allow_pickle=False)
    if epochs.shape != (len(records), 63, 200) or epochs.dtype != np.float32:
        raise ValueError("Expected one float32 63-channel 200 Hz epoch per trial")
    return epochs


def train(config, subject, arm, seed=33, device="cuda"):
    """Fit one initialization and select the earliest maximum development R4 top-1/top-5.

    Parameters
    ----------
    config : str or Path
        Matched-training JSON specifying inputs, optimizer, and run directory.
    subject : int
        Participant number defining the FIT/DEV trials and output directory.
    arm : {"pretrained", "random"}
        Initial backbone weights. Both arms share head and dropout seeds and batches.
    seed : int
        Fixed seed for the per-epoch shuffle and the paired initialization.
    device : str
        Torch training device.

    Notes
    -----
    Uses FIT-eligible single trials for optimization and four-trial EEG averages
    from the 200-image DEV gallery for model selection. The last completed epoch
    is the resumable boundary. The best checkpoint and training history are saved
    under the arm directory.
    """
    from .contrastive_retrieval import multi_positive_infonce

    subject, seed = int(subject), int(seed)
    settings, base = _settings(config, subject, seed)
    if arm not in ARMS:
        raise ValueError(f"Unknown initialization {arm}")
    _configure_torch()
    run = _subject_dir(settings) / arm
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completion = run / "training_complete.json"
        if completion.exists():
            completed = retrieval.read_json(completion)
            if (
                not retrieval.same_retrieval_config(completed["config"], settings)
                or completed["base_config"] != base
                or completed["arm"] != arm
            ):
                raise ValueError("Existing completed run uses a different protocol")
            if not (run / "best.pt").exists():
                raise FileNotFoundError(run / "best.pt")
            return
        prepared = Path(base["scratch"]) / f"sub-{int(subject):02d}"
        if retrieval.read_json(prepared / "prepared.json")["config"] != base:
            raise ValueError(
                "Reference preparation differs from the requested configuration"
            )
        records = pd.read_csv(trials_path(prepared))
        epochs = _open_epochs(settings, records)
        targets = np.load(Path(base["clip"]) / "features.npy", mmap_mode="r")
        if targets.shape != (16740, 512):
            raise ValueError("Expected the complete THINGS-EEG2 CLIP gallery")
        eligible = records[records.fit_eligible.astype(bool)]
        rows = eligible.epoch_row.to_numpy(np.int64)
        labels = eligible.image_row.to_numpy(np.int64)
        gallery = pd.read_csv(prepared / "development_gallery.csv")
        queries, _ = retrieval.make_queries(base, records, gallery, 4)
        if (
            not len(rows)
            or len(np.unique(rows)) != len(rows)
            or set(rows).intersection(r for q in queries for r in q["epoch_rows"])
        ):
            raise ValueError("Invalid fit/development support")
        dev_x = retrieval.query_inputs(epochs, queries)
        dev_y = np.asarray(targets[gallery.row.to_numpy()], np.float32)
        dev_columns = np.array([q["target_column"] for q in queries])

        batch_size = settings["batch_size"]
        steps = math.ceil(len(rows) / batch_size)
        resume_path = run / "checkpoint.pt"
        # A restart only needs its own optimizer/model state.
        weights = (
            settings["backbone_weights"]
            if arm == "pretrained" and not resume_path.exists()
            else None
        )
        model = RetrievalModel(seed, settings["dropout"], weights).to(device)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in model.backbone.parameters() if p.requires_grad],
                    "lr": settings["backbone_lr"],
                },
                {"params": model.head.parameters(), "lr": settings["head_lr"]},
            ],
            weight_decay=settings["weight_decay"],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=settings["epochs"] * steps, eta_min=settings["eta_min"]
        )
        _seed_all(seed + 20000)
        history, best_rank, best_epoch = [], (-1, -1), None
        update_proof = None
        if resume_path.exists():
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            if (
                not retrieval.same_retrieval_config(state["config"], settings)
                or state["base_config"] != base
                or state["arm"] != arm
                or state["device"] != str(device)
                or state["steps_per_epoch"] != steps
            ):
                raise ValueError("Checkpoint belongs to a different training run")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["cpu_rng"])
            if state["cuda_rng"]:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            history, best_rank, best_epoch = (
                state["history"],
                tuple(state["best_rank"]),
                state["best_epoch"],
            )
            update_proof = state.get("update_proof")
            del state
        for epoch in range(len(history), settings["epochs"]):
            order = np.random.default_rng([seed, epoch, 731]).permutation(len(rows))
            loss_sum, correct = 0.0, 0
            model.train()
            for start in range(0, len(order), batch_size):
                positions = order[start : start + batch_size]
                x = torch.as_tensor(
                    np.array(epochs[rows[positions]], copy=True), device=device
                )
                ids = labels[positions]
                y = torch.as_tensor(
                    np.array(targets[ids], dtype=np.float32, copy=True), device=device
                )
                identity = torch.as_tensor(ids, dtype=torch.long, device=device)
                if update_proof is None:
                    probe = model.backbone.patch_embedding.proj_in[0].weight
                    before = probe.detach().clone()
                optimizer.zero_grad(set_to_none=True)
                loss, logits, _ = multi_positive_infonce(
                    model(x), y, identity, settings["temperature"]
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite contrastive loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
                )
                if update_proof is None:
                    gradients = [
                        p.grad
                        for p in model.backbone.parameters()
                        if p.requires_grad and p.grad is not None
                    ]
                    if (
                        not gradients
                        or not all(torch.isfinite(g).all() for g in gradients)
                        or probe.grad is None
                        or not torch.count_nonzero(probe.grad)
                    ):
                        raise ValueError(
                            "A finite backbone gradient and nonzero first-convolution gradient are required"
                        )
                optimizer.step()
                scheduler.step()
                if update_proof is None:
                    change = float((probe.detach() - before).abs().max().cpu())
                    if not math.isfinite(change) or change <= 0:
                        raise ValueError("The first convolution did not update")
                    update_proof = dict(
                        finite_backbone_gradients=True,
                        first_conv_weight_max_change=change,
                        trainable_backbone_parameters=sum(
                            p.numel()
                            for p in model.backbone.parameters()
                            if p.requires_grad
                        ),
                        trainable_head_parameters=sum(
                            p.numel() for p in model.head.parameters()
                        ),
                    )
                loss_sum += float(loss.detach()) * len(positions)
                correct += int((identity[logits.argmax(1)] == identity).sum())
            scores = retrieval.unit(_predict(model, dev_x, batch_size, device)) @ dev_y.T
            metrics = retrieval.closed_metrics(scores, dev_columns)
            rank = metrics["top1"], metrics["top5"]
            if rank > best_rank:
                best_rank, best_epoch = rank, epoch + 1
                _save_checkpoint(
                    run / "best.pt",
                    dict(
                        model=model.state_dict(),
                        config=settings,
                        arm=arm,
                        epoch=best_epoch,
                        development_R4=metrics,
                    ),
                )
            history.append(
                dict(
                    epoch=epoch + 1,
                    global_step=(epoch + 1) * steps,
                    development_R4=metrics,
                    mean_training_infonce=loss_sum / len(rows),
                    training_inbatch_accuracy=correct / len(rows),
                    lr=[g["lr"] for g in optimizer.param_groups],
                )
            )
            _save_checkpoint(
                resume_path,
                dict(
                    config=settings,
                    base_config=base,
                    arm=arm,
                    device=str(device),
                    steps_per_epoch=steps,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    history=history,
                    best_rank=best_rank,
                    best_epoch=best_epoch,
                    update_proof=update_proof,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
                ),
            )
        retrieval.save_json(run / "training_history.json", history)
        retrieval.save_json(
            completion,
            dict(
                config=settings,
                base_config=base,
                arm=arm,
                epochs_completed=len(history),
                optimizer_steps=len(history) * steps,
                fit_trials=len(rows),
                steps_per_epoch=steps,
                best_epoch=best_epoch,
                best_development_R4=dict(zip(("top1", "top5"), best_rank)),
                update_proof=update_proof,
                calibration_or_test_scored=False,
            ),
        )


def _same_training_design(saved, current):
    # Archived and public reports use different storage and scheduler settings.
    keys = (
        "subject",
        "seed",
        "epochs",
        "batch_size",
        "backbone_lr",
        "head_lr",
        "eta_min",
        "weight_decay",
        "dropout",
        "temperature",
        "gradient_clip",
    )
    if not archived_checkpoints_match(saved, current) or not all(
        saved[key] == current[key] for key in keys
    ):
        return False
    repository = saved.get("checkpoint_repository")
    if repository is None:
        # The named archived protocol predates recording the external weight file.
        if saved.get("version") != "image_cbramod_matched_finetuning_v2":
            return False
        bundled = retrieval.read_json(
            Path(__file__).resolve().parents[2]
            / "settings/configs/things_eeg2/cbramod_pretraining.json"
        )
        repository = bundled["checkpoint_repository"]
        weights = bundled["backbone_weights"]
    else:
        weights = saved.get("backbone_weights")
    return (
        repository == current["checkpoint_repository"]
        and weights is not None
        and Path(weights).name == Path(current["backbone_weights"]).name
    )


def _same_gallery_design(saved, current):
    keys = (
        "seed",
        "subjects",
        "concept_counts",
        "epoch_start_s",
        "epoch_stop_s_exclusive",
        "epoch_hz",
        "gallery_size",
        "d05_candidate_count",
        "calibration_absent_far",
    )
    return all(saved[key] == current[key] for key in keys)


def _completion(settings, base, arm):
    run = _subject_dir(settings) / arm
    summary = retrieval.read_json(run / "training_complete.json")
    proof = summary.get("update_proof", {})
    movement = proof.get("first_conv_weight_max_change", 0.0)
    trials = summary["fit_trials"]
    steps = math.ceil(trials / settings["batch_size"])
    if (
        not _same_training_design(summary["config"], settings)
        or not _same_gallery_design(summary["base_config"], base)
        or summary["arm"] != arm
        or proof.get("finite_backbone_gradients") is not True
        or not (math.isfinite(movement) and movement > 0)
        or trials <= 0
        or summary["steps_per_epoch"] != steps
        or summary["epochs_completed"] != settings["epochs"]
        or summary["optimizer_steps"] != steps * settings["epochs"]
        or not 1 <= summary["best_epoch"] <= settings["epochs"]
        or summary["calibration_or_test_scored"]
    ):
        raise ValueError(f"Incomplete or incompatible training record in {run}")
    return {**summary, "config": current_config_paths(summary["config"])}


def evaluate_pair(config, subject, seed=33, device="cpu"):
    """Evaluate both initializations after matched training is complete.

    Parameters
    ----------
    config : str or Path
        JSON with the retrieval design, epoch cache, and paired-model run root.
    subject : int
        THINGS-EEG2 participant number.
    seed : int
        Shared training and retrieval seed.
    device : str
        Torch prediction device. The published evaluation used CPU.

    Notes
    -----
    The held-out EEG is averaged before inference for R4. Per-arm reports
    calibrate all six R1/R4 operating points before scoring test queries.
    """
    subject, seed = int(subject), int(seed)
    settings, base = _settings(config, subject, seed)
    completions = {arm: _completion(settings, base, arm) for arm in ARMS}
    if len({(c["fit_trials"], c["optimizer_steps"]) for c in completions.values()}) != 1:
        raise ValueError(
            "The two initializations have unequal fit support or update counts"
        )
    _configure_torch()
    # Only the selected checkpoint is needed for inference. Both completion
    # records and both checkpoints must agree before any test queries are scored.
    folder = _subject_dir(settings)
    chosen = {}
    for arm in ARMS:
        state = torch.load(
            folder / arm / "best.pt", map_location="cpu", weights_only=True
        )
        if (
            not _same_training_design(state["config"], settings)
            or state["arm"] != arm
            or state["epoch"] != completions[arm]["best_epoch"]
        ):
            raise ValueError(f"Selected checkpoint is inconsistent for {arm}")
        chosen[arm] = state

    prepared = Path(base["scratch"]) / f"sub-{subject:02d}"
    records = pd.read_csv(trials_path(prepared))
    stimuli = pd.read_csv(stimulus_splits_path(prepared), keep_default_na=False)
    targets = np.load(Path(base["clip"]) / "features.npy", mmap_mode="r")
    epochs = _open_epochs(settings, records)
    prior = targets[
        records.loc[records.fit_eligible.astype(bool), "image_row"].to_numpy()
    ].mean(axis=0)
    run_root = str(folder.parent)
    evaluation_config = dict(
        base,
        scratch=run_root,
        results=run_root,
        epoch_hz=200,
        cbramod_finetune_protocol=settings,
    )
    reports = {}
    for arm in ARMS:
        state = chosen.pop(arm)
        model = RetrievalModel(seed, settings["dropout"]).to(device)
        model.load_state_dict(state.pop("model"), strict=True)
        history = retrieval.read_json(folder / arm / "training_history.json")
        development = dict(
            best_epoch=state["epoch"],
            history=history,
            fitting_trials=completions[arm]["fit_trials"],
            selection="Development R4 top1, top5, then earliest epoch",
        )
        provenance = dict(
            encoder_arm=arm,
            full_backbone_finetuning=True,
            seed=seed,
            checkpoint_repository=settings["checkpoint_repository"]
            if arm == "pretrained"
            else None,
            paired_training_completions=completions,
            identical_training_budget=True,
            r4_averaging_before_encoder=True,
            trained_on_test=False,
            trained_on_calibration=False,
        )
        report = retrieval.evaluate(
            evaluation_config,
            subject,
            arm,
            partial(_predict, model, batch_size=settings["batch_size"], device=device),
            epochs,
            records,
            stimuli,
            targets,
            prior,
            development,
            provenance,
            prepared_dir=prepared if subject == 1 else None,
        )
        report["limitations"] = [
            s for s in report["limitations"] if not s.startswith("Box averaging")
        ]
        retrieval.save_json(folder / f"{arm}_results.json", report)
        reports[arm] = report["conditions"]
        del model

    if subject != 1:
        return
    contrasts = {}
    for repeat in ("1", "4"):
        cells = {arm: reports[arm][repeat]["aligned"] for arm in ARMS}
        outcomes = {
            arm: dict(closed_top1=cell["test_closed"]["top1"], **cell["test"])
            for arm, cell in cells.items()
        }
        contrasts[repeat] = {
            **outcomes,
            "pretrained_minus_random": {
                key: outcomes["pretrained"][key] - outcomes["random"][key]
                for key in (
                    "closed_top1",
                    "present_correct_accepted_rate",
                    "absent_false_acceptance",
                    "present_acceptance",
                )
            },
        }
    retrieval.save_json(
        folder / "matched_pretraining_comparison.json",
        dict(
            status="completed",
            config=settings,
            paired_training_completions=completions,
            contrasts=contrasts,
        ),
    )


def summarize_cohort(config, seed=33):
    """Aggregate both trained arms with equal participant weighting.

    Parameters
    ----------
    config : str or Path
        JSON naming the run root with participants 1–10. The participant-1
        pilot supplies the first pair of reports.
    seed : int
        Shared seed used to train both initializations.

    Notes
    -----
    Writes participant-level operating points to CSV and their arithmetic means
    to JSON for every repeat count, initialization, and control condition.
    """
    settings, base = _settings(config, 1, seed)
    rows, conditions, completions = [], {}, {}
    queries_per_repeat = {"1": 4 * base["gallery_size"], "4": base["gallery_size"]}
    metrics = (
        "present_correct_accepted_rate",
        "present_wrong_accepted_rate",
        "absent_false_acceptance",
        "present_acceptance",
        "present_forced_accuracy",
    )
    for subject in base["subjects"]:
        person = dict(settings, subject=subject)
        paired = {arm: _completion(person, base, arm) for arm in ARMS}
        if len({(x["fit_trials"], x["optimizer_steps"]) for x in paired.values()}) != 1:
            raise ValueError(f"Unmatched training support for participant {subject}")
        completions[str(subject)] = {
            arm: {
                key: val[key]
                for key in (
                    "epochs_completed",
                    "optimizer_steps",
                    "fit_trials",
                    "best_epoch",
                )
            }
            for arm, val in paired.items()
        }
        for arm in ARMS:
            report = retrieval.read_json(_subject_dir(person) / f"{arm}_results.json")
            if (
                report["subject"] != subject
                or report["model"] != arm
                or not _same_training_design(
                    report["config"]["cbramod_finetune_protocol"], person
                )
            ):
                raise ValueError(
                    "Evaluation reports must match the participant, arm and protocol"
                )
            for repeat in ("1", "4"):
                for variant in VARIANTS:
                    cell = report["conditions"][repeat][variant]
                    if cell["test"]["n"] != queries_per_repeat[repeat]:
                        raise ValueError("Incomplete R1/R4 query support")
                    rates = {key: cell["test"][key] for key in metrics}
                    rates.update(
                        closed_top1=cell["test_closed"]["top1"],
                        closed_top5=cell["test_closed"]["top5"],
                    )
                    leaf = (
                        conditions.setdefault(repeat, {})
                        .setdefault(arm, {})
                        .setdefault(variant, {"by_subject": {}})
                    )
                    leaf["by_subject"][str(subject)] = rates
                    rows.append(
                        dict(
                            subject=subject,
                            arm=arm,
                            repeats=int(repeat),
                            variant=variant,
                            queries=cell["test"]["n"],
                            threshold=cell["threshold"],
                            **rates,
                        )
                    )
    for arms in conditions.values():
        for variants in arms.values():
            for leaf in variants.values():
                values = list(leaf["by_subject"].values())
                leaf["participant_mean"] = {
                    key: statistics.mean(row[key] for row in values) for key in values[0]
                }
    output = Path(settings["cohort_results"])
    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output, mode="w", newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(output / "participant_operating_points.csv")
    retrieval.save_json(
        output / "summary.json",
        dict(
            status="completed",
            participants=len(base["subjects"]),
            seed=int(seed),
            arms=list(ARMS),
            completed_training_cells=len(base["subjects"]) * len(ARMS),
            newly_trained_cells=(len(base["subjects"]) - 1) * len(ARMS),
            reused_pilot_subject=1,
            paired_training_completions=completions,
            conditions=conditions,
            query_counts_per_participant={
                f"R{k}": n for k, n in queries_per_repeat.items()
            },
            gallery_images=base["gallery_size"],
            d05_candidates=base["d05_candidate_count"],
            aggregation="Equal participant means",
        ),
    )
