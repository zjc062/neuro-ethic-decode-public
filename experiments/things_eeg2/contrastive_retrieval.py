"""Fit the THINGS-EEG2 contrastive EEGNet and evaluate development-selected weights."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .eegnet import EEGNetEmbedding, channel_moments, predict
from .retrieval import (
    closed_metrics,
    derangement,
    emit,
    evaluate,
    load_prepared,
    load_retrieval_config,
    make_queries,
    query_inputs,
    same_retrieval_config,
    save_json,
    unit,
)


def multi_positive_infonce(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    image_ids: torch.Tensor,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric contrastive loss with one or more positives per image.

    Parameters
    ----------
    predictions : torch.Tensor
        Predicted image embeddings for a batch of EEG trials, shape ``(B, D)``.
    targets : torch.Tensor
        CLIP embeddings of the presented images in matching trial order,
        shape ``(B, D)``. Both inputs are L2-normalized along the feature axis.
    image_ids : torch.Tensor
        Image identities, shape ``(B,)``. Repeated presentations of one image
        contribute to the positive set in both retrieval directions.
    temperature : float
        Divisor applied to each cosine similarity, 0.07 in the reference fit.

    Returns
    -------
    loss : torch.Tensor
        Scalar mean of the EEG-to-image and image-to-EEG losses.
    logits : torch.Tensor
        Temperature-scaled cosine similarities, shape ``(B, B)``.
    positive : torch.Tensor
        Boolean matrix of matching image identities, shape ``(B, B)``.
    """
    brain = nn.functional.normalize(predictions, dim=1)
    target = nn.functional.normalize(targets, dim=1)
    logits = (brain @ target.T) / temperature
    positive = image_ids[:, None] == image_ids[None, :]
    positives = logits.masked_fill(~positive, -torch.inf)
    row_loss = torch.logsumexp(logits, dim=1) - torch.logsumexp(positives, dim=1)
    col_loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(positives, dim=0)
    loss = (row_loss.mean() + col_loss.mean()) / 2
    return loss, logits, positive


def fit(config: str | Path | dict, subject: int) -> dict:
    """Fit a participant's EEGNet with multi-positive image retrieval loss.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        Contrastive recipe, including a reference configuration for the prepared
        THINGS-EEG2 epochs. Each fit trial has 63 channels, 100 time samples
        and one 512-dimensional CLIP target. Paths are relative to the project root.
    subject : int
        Participant number. The pilot's four-repeat development retrieval must
        meet the top-1 criterion and outperform its pairing control before
        any calibration, testing or additional participant fits.

    Returns
    -------
    dict
        Calibration and held-out reports at one and four repeats for a fitted
        participant, or the saved pilot decision when the development gate fails.

    Raises
    ------
    ValueError
        A subsequent participant was requested after the pilot stopped, or
        their fit lacks a passing cohort decision for the supplied settings.
    """
    settings = load_retrieval_config(config)
    base = load_retrieval_config(settings["base_config"])
    gate_settings = settings["competence_gate"]
    if settings["seed"] != base["seed"]:
        raise ValueError(
            "Contrastive and reference settings must use the same split seed."
        )
    if type(subject) is not int or subject not in gate_settings["subjects_after_pass"]:
        raise ValueError("Choose a participant in the configured contrastive cohort.")
    root = Path(settings["scratch"])
    scratch = root / f"sub-{subject:02d}"
    results = Path(settings["results"]) / f"sub-{subject:02d}"
    is_pilot = subject == gate_settings["pilot_subject"]
    cohort_path = root / "cohort_decision_before_test.json"
    pilot_failure = (
        Path(settings["results"])
        / f"sub-{gate_settings['pilot_subject']:02d}"
        / "gate_failed.json"
    )
    if pilot_failure.exists():
        failure = _read_pilot_failure(pilot_failure, settings, base)
        if is_pilot:
            return failure
        raise ValueError(
            f"{failure['status']}: the contrastive pilot failed its development criterion. "
            f"Participant {subject} cannot enter the cohort. See {pilot_failure}."
        )
    if not is_pilot:
        if not cohort_path.exists():
            raise ValueError("Fit the pilot participant before the rest of the cohort.")
        decision = json.loads(cohort_path.read_text())
        if (
            not decision["pilot_gate_passed"]
            or not same_retrieval_config(decision["settings"], settings)
            or not same_retrieval_config(decision["base_config"], base)
            or subject not in decision["subjects"]
        ):
            raise ValueError(
                "The pilot decision does not cover this participant and configuration."
            )

    scratch.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    frozen_path = scratch / "frozen_before_training.json"
    if frozen_path.exists():
        previous = json.loads(frozen_path.read_text())
        if not same_retrieval_config(
            previous["settings"], settings
        ) or not same_retrieval_config(previous["base_config"], base):
            raise ValueError("Use a new output directory for changed training settings.")
    else:
        save_json(frozen_path, dict(settings=settings, base_config=base, subject=subject))
    result_path = results / "contrastive_results.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if (
            previous["subject"] != subject
            or previous["model"] != "contrastive"
            or not same_retrieval_config(
                previous["config"].get("contrastive_protocol"), settings
            )
        ):
            raise ValueError("The existing result belongs to another fit.")
        return previous

    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    device = torch.device("cpu")
    original_scratch, _, records, stimuli, image_features = load_prepared(base, subject)
    epochs = np.load(original_scratch / "epochs.npy", mmap_mode="r")
    fit_mask = records.fit_eligible.to_numpy(dtype=bool)
    x = np.asarray(epochs[fit_mask])
    image_rows = records.loc[fit_mask, "image_row"].to_numpy(dtype=np.int64)
    y = np.asarray(image_features[image_rows])
    mean_np, scale_np = channel_moments(x)
    mean = torch.tensor(mean_np[None, :, None], device=device, dtype=torch.float32)
    scale = torch.tensor(scale_np[None, :, None], device=device, dtype=torch.float32)
    np.savez(scratch / "normalization.npz", mean=mean_np, scale=scale_np)
    dev_gallery = pd.read_csv(original_scratch / "development_gallery.csv")
    dev_queries, _ = make_queries(base, records, dev_gallery, 4)
    dev_x = query_inputs(epochs, dev_queries)
    dev_y = image_features[dev_gallery.row.to_numpy()]
    dev_columns = np.array([q["target_column"] for q in dev_queries])
    pairing = derangement(base, dev_queries)
    dev_gallery.to_csv(scratch / "development_gallery.csv", index=False)
    save_json(scratch / "development_queries.json", dev_queries)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(image_rows)
        ),
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    model = EEGNetEmbedding().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    checkpoint = scratch / "checkpoint.pt"
    best_path = scratch / "best.pt"
    history, best_rank, start_epoch, best_epoch = [], (-1, -1), 0, None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if not same_retrieval_config(
            saved["settings"], settings
        ) or not same_retrieval_config(saved["base_config"], base):
            raise ValueError("Checkpoint settings differ from the current fit.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_rank, start_epoch = (
            saved["history"],
            tuple(saved["best_rank"]),
            saved["epoch"],
        )
        best_epoch = saved["best_epoch"]
        torch.set_rng_state(saved["rng"].cpu())
    started = time.time()
    emit(
        dict(
            stage="CONTRASTIVE_TRAIN_START",
            subject=subject,
            training_trials=len(x),
            epochs=settings["epochs"],
            resume_epoch=start_epoch,
            temperature=settings["temperature"],
            gate=settings["competence_gate"],
            device="cpu",
        )
    )
    for epoch in range(start_epoch, settings["epochs"]):
        model.train()
        loss_total = 0.0
        correct = 0
        observations = 0
        positive_total = 0.0
        for values, targets, identities in loader:
            values = (values.to(device) - mean) / scale
            targets = targets.to(device)
            identities = identities.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, logits, positive = multi_positive_infonce(
                model(values), targets, identities, settings["temperature"]
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite contrastive training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            loss_total += float(loss.detach()) * len(values)
            observations += len(values)
            correct += int((identities[logits.argmax(dim=1)] == identities).sum())
            positive_total += float(positive.sum())
        dev_prediction = predict(model, dev_x, mean, scale, settings["batch_size"])
        scores = unit(dev_prediction) @ dev_y.T
        metrics = closed_metrics(scores, dev_columns)
        row = dict(
            epoch=epoch + 1,
            mean_training_infonce=loss_total / observations,
            training_inbatch_image_accuracy=correct / observations,
            mean_inbatch_positive_count=positive_total / observations,
            development_R4=metrics,
            elapsed_s=time.time() - started,
        )
        history.append(row)
        emit(row)
        rank = (metrics["top1"], metrics["top5"])
        if rank > best_rank:
            best_rank = rank
            best_epoch = epoch + 1
            temp = best_path.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(best_path)
        temp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                settings=settings,
                base_config=base,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch + 1,
                history=history,
                best_rank=best_rank,
                best_epoch=best_epoch,
                rng=torch.get_rng_state(),
            ),
            temp,
        )
        temp.replace(checkpoint)
        save_json(results / "training_history.json", history)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    dev_prediction = unit(predict(model, dev_x, mean, scale, settings["batch_size"]))
    dev_scores = dev_prediction @ dev_y.T
    dev_metrics = closed_metrics(dev_scores, dev_columns)
    pairing_metrics = closed_metrics(dev_scores[pairing], dev_columns)
    np.savez(
        scratch / "development_predictions.npz",
        query_embeddings=dev_prediction,
        gallery_embeddings=dev_y,
        scores=dev_scores,
        target=dev_columns,
        pairing_source=pairing,
    )
    passed = (
        dev_metrics["top1"] >= settings["competence_gate"]["minimum_development_R4_top1"]
        and dev_metrics["top1"] > pairing_metrics["top1"]
    )
    gate = dict(
        subject=subject,
        settings=settings,
        base_config=base,
        pilot_gate_applied=is_pilot,
        passed=passed if is_pilot else None,
        development_R4=dev_metrics,
        development_pairing_R4=pairing_metrics,
        best_epoch=best_epoch,
        epochs_completed=len(history),
        calibration_or_test_scored=False,
        interpretation=settings["interpretation"],
        timestamp_unix=time.time(),
    )
    save_json(results / "development_gate.json", gate)
    emit(dict(stage="DEVELOPMENT_GATE", **gate))
    if is_pilot and not passed:
        failure = dict(**gate, status="STOP_NO_ESCALATION_NO_TEST_SCORING")
        save_json(pilot_failure, failure)
        emit(
            dict(
                stage="STOP_GATE_FAILED",
                subject=subject,
                test_scored=False,
                additional_people_authorized=False,
            )
        )
        return failure
    if is_pilot:
        decision = dict(
            settings=settings,
            base_config=base,
            pilot_gate_passed=True,
            gate=gate,
            subjects=gate_settings["subjects_after_pass"],
            decision="Use the same settings for the full cohort regardless of individual outcomes.",
            frozen_before_pilot_test=True,
            timestamp_unix=time.time(),
        )
        if cohort_path.exists():
            previous = json.loads(cohort_path.read_text())
            if (
                not same_retrieval_config(previous["settings"], settings)
                or not same_retrieval_config(previous["base_config"], base)
                or not previous["pilot_gate_passed"]
            ):
                raise ValueError("The saved cohort decision uses different settings.")
            decision = previous
        else:
            save_json(cohort_path, decision)
        save_json(
            Path(settings["results"]) / "cohort_decision_before_test.json", decision
        )
        emit(dict(stage="COHORT_FROZEN_BEFORE_TEST", subjects=decision["subjects"]))
    evaluation_config = dict(
        base,
        scratch=settings["scratch"],
        results=settings["results"],
        eegnet_epochs=settings["epochs"],
        eegnet_loss=settings["loss"],
        contrastive_protocol=settings,
    )
    save_json(scratch / "evaluation_config.json", evaluation_config)
    return evaluate(
        evaluation_config,
        subject,
        "contrastive",
        lambda z: predict(model, z, mean, scale, settings["batch_size"]),
        epochs,
        records,
        stimuli,
        image_features,
        y.mean(axis=0),
        dict(
            selection=settings["checkpoint_selection"],
            history=history,
            best_epoch=best_epoch,
            development_gate=gate,
            fitting_trials=len(x),
        ),
        dict(
            architecture=settings["architecture"],
            loss=settings["loss"],
            temperature=settings["temperature"],
            parameter_count=sum(p.numel() for p in model.parameters()),
            device="cpu",
            seed=settings["seed"],
            trained_on_test=False,
            trained_on_calibration=False,
            exploratory_model_family_selection=True,
            cohort_decision=str(cohort_path),
        ),
        prepared_dir=original_scratch,
    )


def _read_pilot_failure(path: Path, settings: dict, base: dict) -> dict:
    failure = json.loads(path.read_text())
    if (
        not same_retrieval_config(failure["settings"], settings)
        or not same_retrieval_config(failure["base_config"], base)
        or failure["subject"] != settings["competence_gate"]["pilot_subject"]
        or failure["status"] != "STOP_NO_ESCALATION_NO_TEST_SCORING"
        or failure["pilot_gate_applied"] is not True
        or failure["passed"] is not False
        or failure["calibration_or_test_scored"] is not False
    ):
        raise ValueError("The saved failed-pilot report does not match this experiment.")
    return failure


def summarize_cohort(config: str | Path | dict) -> dict:
    """Summarize the completed contrastive cohort or report the failed pilot.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        The contrastive recipe used for training. The pilot's saved decision
        determines whether the cohort progressed to calibration and testing.

    Returns
    -------
    dict
        The saved development decision after pilot failure. After pilot
        success, returns participant- and stimulus-resampled retrieval and
        acceptance estimates across the configured participants.
    """
    from .retrieval_summary import summarize

    settings = load_retrieval_config(config)
    pilot = f"sub-{settings['competence_gate']['pilot_subject']:02d}"
    failure = Path(settings["results"]) / pilot / "gate_failed.json"
    if failure.exists():
        return _read_pilot_failure(
            failure, settings, load_retrieval_config(settings["base_config"])
        )
    evaluation = Path(settings["scratch"]) / pilot / "evaluation_config.json"
    return summarize(
        config=evaluation,
        model="contrastive",
        expected_subjects=len(settings["competence_gate"]["subjects_after_pass"]),
    )
