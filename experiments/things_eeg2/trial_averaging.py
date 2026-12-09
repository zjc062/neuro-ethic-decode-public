"""Measure THINGS-EEG2 retrieval from one, two and four repeats using frozen CBraMod.

The matched fine-tuning experiment supplies the development-selected checkpoint,
the exact endpoint queries and the R1/R4 scores for each person. New R2 queries
combine the same four original EEG trials in two cross-session pairs.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from . import retrieval, trials_path
from .trial_averaging_metrics import (
    VARIANTS,
    derangement,
    grouped_queries,
    metrics,
    packed_scores,
    summarize,
    threshold_from_calibration,
    unit,
)

_REPOSITORY = Path(__file__).resolve().parents[2]
_SETTINGS = _REPOSITORY / "settings/configs/things_eeg2/trial_averaging.json"


def _save_json(path, value):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def _records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _publication_link(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except (NotImplementedError, OSError) as exc:
        raise OSError(
            f"Could not create an output symlink at {path}. Choose a fresh output directory "
            "to publish the cohort as regular files."
        ) from exc


@contextmanager
def _staged_outputs(output):
    """Publish a complete cohort with one rename while the caller holds the writer lock."""
    store = output / ".repetition-outputs"
    if not store.exists() and not store.is_symlink():
        with TemporaryDirectory(dir=output) as tmp:
            initial = Path(tmp) / "store"
            initial.mkdir()
            shutil.copystat(output, initial)
            (initial / "a").mkdir()
            shutil.copystat(output, initial / "a")
            _publication_link(initial / "current", "a", directory=True)
            (initial / "format").write_text("repetition-outputs-v1\n")
            initial.rename(store)
    marker = store / "format"
    if (
        store.is_symlink()
        or marker.is_symlink()
        or not marker.is_file()
        or marker.read_text() != "repetition-outputs-v1\n"
    ):
        raise FileExistsError(
            f"Repetition output storage path is already in use: {store}"
        )
    current = store / "current"
    if not current.is_symlink():
        raise ValueError(
            "The repetition storage pointer is not a symlink. For a dereferenced copy, "
            "choose a fresh output directory."
        )
    previous = current.readlink()
    if previous not in (Path("a"), Path("b")):
        raise ValueError(f"Unexpected repetition output generation: {previous}")
    pending = store / ("b" if previous.name == "a" else "a")
    if (store / previous).is_symlink() or pending.is_symlink() or not current.is_dir():
        raise ValueError("Repetition output generations must be local directories.")
    if pending.exists():
        shutil.rmtree(
            pending
        )  # Left by a terminated writer; never the active generation.
    pending.mkdir()
    shutil.copystat(output, pending)
    added = []
    try:
        yield pending
        artifacts = list(pending.rglob("*"))
        for artifact in artifacts:
            relative = artifact.relative_to(pending)
            if artifact.is_dir() and any(
                (root / relative).is_symlink() for root in (pending, current, output)
            ):
                raise ValueError(
                    f"Repetition output directory cannot be a symlink: {relative}"
                )
        # Keep the original public file paths, including in pre-existing participant
        # directories. During migration each link serves the old bytes until the switch.
        with TemporaryDirectory(dir=store) as tmp:
            link = Path(tmp) / "link"
            for artifact in artifacts:
                relative = artifact.relative_to(pending)
                public = output / relative
                prior_file = current / relative
                if artifact.is_dir():
                    public.mkdir(parents=True, exist_ok=True)
                    prior_file.mkdir(parents=True, exist_ok=True)
                    shutil.copystat(public, prior_file)
                    shutil.copystat(public, artifact)
                    continue
                target = Path(
                    os.path.relpath(
                        store.resolve() / "current" / relative, public.parent.resolve()
                    )
                )
                if public.is_symlink() and public.readlink() == target:
                    continue
                if public.exists():
                    prior_file.parent.mkdir(parents=True, exist_ok=True)
                    if not prior_file.exists() or not public.samefile(prior_file):
                        try:
                            link.hardlink_to(public.resolve())
                        except OSError:  # Legacy file may live on a different filesystem.
                            shutil.copy2(public, link)
                        link.replace(prior_file)
                elif public.is_symlink():
                    raise FileExistsError(
                        f"Unresolved symlink at repetition output: {public}"
                    )
                else:
                    added.append(public)
                _publication_link(link, target)
                link.replace(public)
            _publication_link(link, pending.name, directory=True)
            link.replace(current)
    finally:
        # Inspect the pointer even on interruption immediately after the commit.
        committed = current.readlink().name == pending.name
        if not committed:
            for public in added:
                if public.is_symlink():
                    public.unlink()
        obsolete = store / previous if committed else pending
        shutil.rmtree(obsolete)


@contextmanager
def _output_destination(output):
    """Serialize first publication and later replacement using the same sibling lock."""
    from filelock import FileLock

    output = Path(os.path.abspath(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(
        str(output.parent / f".{output.name}.repetition-writer.lock"), timeout=0
    ):
        if output.exists() or output.is_symlink():
            with (
                FileLock(str(output / ".writer.lock"), timeout=0),
                _staged_outputs(output) as staged,
            ):
                yield staged
        else:
            with TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / "cohort"
                staged.mkdir()
                yield staged
                if output.exists() or output.is_symlink():
                    raise FileExistsError(
                        f"Output appeared during cohort evaluation: {output}"
                    )
                staged.rename(output)


@dataclass
class Participant:
    """Frozen model, EEG and retrieval inputs from a single participant.

    Attributes
    ----------
    subject : int
        THINGS-EEG2 participant number, from 1 to 10.
    model_dir : pathlib.Path
        Pretrained-arm fine-tuning output for seed 33 and this participant.
    cache_dir : pathlib.Path
        Prepared 200-Hz epochs with 63 channels. Values are scaled in units
        of 100 microvolts using the training experiment's input adapter.
    trial_dir : pathlib.Path
        Original retrieval trial table, including split and epoch-row identity.
    report_dir : pathlib.Path
        Participant fine-tuning report with saved R1/R4 operating points.
    """

    subject: int
    model_dir: Path
    cache_dir: Path
    trial_dir: Path
    report_dir: Path
    training_config: Path
    retrieval_config: dict
    inference_batch_size: int
    calibration_check_queries: dict

    def queries(self):
        """Return R1/R2/R4 query groups for the calibration and held-out images."""
        records = _records(trials_path(self.trial_dir))
        epochs = self.epochs()
        if len(records) != len(epochs) or any(
            int(r["epoch_row"]) != i for i, r in enumerate(records)
        ):
            raise ValueError("Trial rows must match the ordered 200-Hz EEG epochs.")
        queries = {}
        size = self.retrieval_config["gallery_size"]
        for split in ("calibration", "test"):
            singles, fours = [
                json.loads((self.model_dir / f"{split}_R{r}_queries.json").read_text())
                for r in (1, 4)
            ]
            gallery = _records(self.model_dir / f"{split}_gallery.csv")
            images = [g["stimulus_id"] for g in gallery]
            if len(set(images)) != size or images != [q["stimulus_id"] for q in fours]:
                raise ValueError(
                    "Endpoint queries and the fixed gallery must have the same image order."
                )
            queries[split] = grouped_queries(singles, fours, images=size)
            for q in fours:
                if int(q["subject"]) != self.subject:
                    raise ValueError("Participant mismatch in retrieval query.")
                for i, trial, session in zip(
                    q["epoch_rows"], q["trial_ids"], q["sessions"], strict=True
                ):
                    row = records[i]
                    if (
                        i < 0
                        or row["query_id"] != trial
                        or int(row["subject"]) != self.subject
                        or int(row["session"]) != session
                        or row["stimulus_id"] != q["stimulus_id"]
                        or row["partition"] != split
                        or row["fit_eligible"].lower() not in {"0", "false"}
                    ):
                        raise ValueError(
                            "Query and source EEG trial differ in identity or split."
                        )
        cal, test = queries["calibration"][4], queries["test"][4]
        calibration_trials = {trial for q in cal for trial in q["trial_ids"]}
        test_trials = {trial for q in test for trial in q["trial_ids"]}
        if (
            calibration_trials & test_trials
            or {q["stimulus_id"] for q in cal} & {q["stimulus_id"] for q in test}
            or [q["sessions"] for q in cal] != [q["sessions"] for q in test]
        ):
            raise ValueError(
                "Calibration and test need disjoint images and matched session templates."
            )
        return queries

    def epochs(self):
        """Memory-map float32 EEG with axes (trial, channel, sample at 200 Hz)."""
        data = np.load(
            self.cache_dir / "epochs_200hz.npy", mmap_mode="r", allow_pickle=False
        )
        if data.ndim != 3 or data.shape[1:] != (63, 200) or data.dtype != np.float32:
            raise ValueError(
                "Expected float32 epochs with 63 channels and 200 samples at 200 Hz."
            )
        return data

    def score(self, split, queries, device, output, thresholds=None):
        """Reuse the saved endpoints and compute the two-repeat predictions.

        Parameters
        ----------
        split : {"calibration", "test"}
            The calibration gallery and the test gallery have disjoint images.
        queries : dict
            Trial groups for this split, indexed by repeat count (1, 2, 4).
        device : str
            PyTorch inference device. The reference cohort used CPU.
        output : pathlib.Path
            Participant directory for new R2 scores and the trial groups.
        thresholds : dict or None
            Nine frozen calibration thresholds, required for test.

        Returns
        -------
        list of dict
            Nine rows with per-query acceptance fractions and one correct
            retained yield per image (200 images).
        """
        if split not in {"calibration", "test"} or (split == "test") != (
            thresholds is not None
        ):
            raise ValueError(
                "Supply frozen calibration thresholds only when scoring test."
            )
        import torch

        from .inference_time import load_frozen_model

        model = load_frozen_model(
            self.model_dir / "best.pt",
            self.model_dir / "training_complete.json",
            device,
            subject=self.subject,
            training_config=self.training_config,
        )
        epochs = self.epochs()

        def predict(query_list):
            output_batches = []
            with torch.inference_mode():
                for start in range(0, len(query_list), self.inference_batch_size):
                    # Average the EEG before the nonlinear encoder, in native float32 order.
                    batch = np.stack(
                        [
                            epochs[q["epoch_rows"]].mean(axis=0)
                            for q in query_list[start : start + self.inference_batch_size]
                        ]
                    )
                    if not np.isfinite(batch).all():
                        raise ValueError("Nonfinite query EEG.")
                    output_batches.append(
                        model(torch.as_tensor(batch, device=device)).cpu().numpy()
                    )
            return unit(np.concatenate(output_batches))

        endpoint_scores = {}
        packed_by_condition = {}
        gallery = prior = None
        size = self.retrieval_config["gallery_size"]
        for r in (1, 4):
            for variant in VARIANTS:
                with np.load(
                    self.model_dir / f"{split}_R{r}_{variant}.npz", allow_pickle=False
                ) as saved:
                    scores = saved["full_scores"]
                    packed = packed_scores(
                        scores, queries[r], config=self.retrieval_config
                    )
                    if not np.array_equal(
                        saved["target"], packed["target"]
                    ) or not np.array_equal(
                        saved["omitted_foil"], packed["omitted_foil"]
                    ):
                        raise ValueError(
                            "Endpoint score columns differ from the saved stimulus menus."
                        )
                    packed_by_condition[r, variant] = packed
                    pairing = (
                        derangement(queries[r], self.retrieval_config["seed"])
                        if variant == "pairing_control"
                        else np.arange(len(scores))
                    )
                    if not np.array_equal(saved["pairing_source"], pairing):
                        raise ValueError(
                            "Endpoint controls and current trial order disagree."
                        )
                    if variant == "aligned":
                        g = saved["gallery_embeddings"]
                        if g.shape != (size, 512) or (
                            gallery is not None and not np.array_equal(gallery, g)
                        ):
                            raise ValueError(
                                "R1 and R4 require the same gallery embeddings."
                            )
                        gallery = g
                        if split == "calibration":
                            count = self.calibration_check_queries[str(r)]
                            expected = saved["query_embeddings"][:count]
                            if not np.allclose(
                                predict(queries[r][:count]),
                                expected,
                                rtol=1e-4,
                                atol=2e-5,
                            ):
                                raise ValueError(
                                    "Frozen checkpoint or EEG inputs differ from saved calibration embeddings."
                                )
                    if r == 1 and variant == "no_eeg_prior":
                        embeddings = saved["query_embeddings"]
                        if (
                            embeddings.shape != (size * 4, 512)
                            or not (embeddings == embeddings[:1]).all()
                        ):
                            raise ValueError(
                                "Expected a fixed no-EEG prior within each participant."
                            )
                        if not np.array_equal(saved["gallery_embeddings"], gallery):
                            raise ValueError(
                                "Aligned and prior score galleries disagree."
                            )
                        prior = embeddings[:1]
                    endpoint_scores[r, variant] = scores
        r2_predictions = predict(queries[2])

        paired = derangement(queries[2], self.retrieval_config["seed"])
        for variant, embedding in (
            ("aligned", r2_predictions),
            ("pairing_control", r2_predictions[paired]),
            ("no_eeg_prior", np.repeat(prior, len(r2_predictions), axis=0)),
        ):
            scores = embedding @ gallery.T
            packed = packed_scores(scores, queries[2], config=self.retrieval_config)
            endpoint_scores[2, variant] = scores
            packed_by_condition[2, variant] = packed
            path = output / f"{split}_R2_{variant}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                full_scores=scores,
                query_embeddings=embedding,
                gallery_embeddings=gallery,
                pairing_source=paired
                if variant == "pairing_control"
                else np.arange(len(scores)),
                **packed,
            )
            tmp.replace(path)
        _save_json(output / f"{split}_R2_queries.json", queries[2])

        reference_cutoffs = json.loads(
            (self.model_dir / "frozen_before_test.json").read_text()
        )["thresholds"]
        reference_test = None
        if split == "test":
            reference_test = json.loads(
                (self.report_dir / "pretrained_results.json").read_text()
            )["conditions"]
        rows = []
        for r in (1, 2, 4):
            for variant in VARIANTS:
                scores = endpoint_scores[r, variant]
                packed = packed_by_condition[r, variant]
                threshold = (
                    threshold_from_calibration(
                        packed["absent_max"],
                        self.retrieval_config["calibration_absent_far"],
                    )
                    if thresholds is None
                    else thresholds[f"R{r}_{variant}"]
                )
                row = dict(
                    subject=self.subject,
                    repeats=r,
                    variant=variant,
                    **metrics(scores, packed, threshold),
                )
                if r in (1, 4):
                    if threshold != reference_cutoffs[str(r)][variant]["threshold"]:
                        raise ValueError(
                            "Reused R1/R4 cutoff differs from the original calibration."
                        )
                    if reference_test is not None:
                        ref = reference_test[str(r)][variant]
                        for key in (
                            "present_accepted_n",
                            "present_correct_accepted_n",
                            "present_wrong_accepted_n",
                            "absent_accepted_n",
                        ):
                            if row[key] != ref["test"][key]:
                                raise ValueError(
                                    f"Reused R{r} endpoint count changed: {key}"
                                )
                        if row["closed_top1"] != ref["test_closed"]["top1"]:
                            raise ValueError(f"Reused R{r} closed-gallery top-1 changed.")
                kept = packed["present_correct"] & (packed["present_max"] > threshold)
                row["per_image_correct_retained_yield"] = (
                    kept.reshape(size, 4 // r).mean(1).tolist()
                )
                rows.append(row)
        return rows


def run(
    model_root,
    epochs_root,
    trial_root,
    output_dir,
    device="cpu",
    report_root=None,
    config=_SETTINGS,
):
    """Evaluate the within-person effect of one, two and four EEG repetitions.

    Parameters
    ----------
    model_root : str or pathlib.Path
        Parent of the seed-33 fine-tuning directory with the selected model,
        R1/R4 scores, query lists and gallery ordering for each participant.
    epochs_root : str or pathlib.Path
        Parent of the participant directories with genuine 63-by-200 EEG epochs.
    trial_root : str or pathlib.Path
        Parent of the participant directories with the original trial tables.
    output_dir : str or pathlib.Path
        Destination for split-specific query scores, thresholds and cohort report.
        A new destination receives regular files. When publishing into an existing
        directory, files link into a hidden ``.repetition-outputs`` directory.
        Include that directory when copying those results, or dereference the links.
    device : str
        PyTorch device used for frozen-model inference.
    report_root : str or pathlib.Path, optional
        Parent of seed-33 participant directories containing pretrained_results.json.
        Defaults to model_root, as produced by the public matched fine-tuning experiment.
    config : str or pathlib.Path
        Trial averaging settings, including the training configuration and inference batch size.

    Returns
    -------
    dict
        Cohort summary and all 90 test rows. Thresholds for all ten people are
        calibrated and saved before any two-repeat test prediction is made.
    """
    import torch

    settings = retrieval.read_json(config)
    training = _REPOSITORY / settings["training_config"]
    base = retrieval.read_json(_REPOSITORY / retrieval.read_json(training)["base_config"])
    batch_size = settings["inference_batch_size"]
    checks = settings["calibration_check_queries"]
    if batch_size < 1 or any(checks[str(r)] < 1 for r in (1, 4)):
        raise ValueError(
            "Inference batch size and calibration check counts must be positive"
        )
    seed_dir = f"seed-{base['seed']}"
    with _output_destination(output_dir) as staged:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        inputs, queries, thresholds = {}, {}, {}
        for subject in base["subjects"]:
            sub = f"sub-{subject:02d}"
            person = Participant(
                subject,
                Path(model_root) / seed_dir / sub / "pretrained",
                Path(epochs_root) / sub,
                Path(trial_root) / sub,
                Path(model_root if report_root is None else report_root) / seed_dir / sub,
                training,
                base,
                batch_size,
                checks,
            )
            inputs[subject] = person
            queries[subject] = person.queries()
            destination = staged / sub
            destination.mkdir(exist_ok=True)
            rows = person.score(
                "calibration", queries[subject]["calibration"], device, destination
            )
            _save_json(
                destination / "calibration.json",
                dict(subject=subject, split="calibration", rows=rows),
            )
            thresholds[str(subject)] = {
                f"R{r['repeats']}_{r['variant']}": r["threshold"] for r in rows
            }
        _save_json(staged / "frozen_before_test.json", {"thresholds": thresholds})
        tested = []
        for subject, person in inputs.items():
            destination = staged / f"sub-{subject:02d}"
            rows = person.score(
                "test",
                queries[subject]["test"],
                device,
                destination,
                thresholds[str(subject)],
            )
            _save_json(
                destination / "test.json", dict(subject=subject, split="test", rows=rows)
            )
            tested.extend(rows)
        result = summarize(tested, base)
        _save_json(staged / "summary.json", result)
    return result
