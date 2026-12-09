"""Adapt the early-session THINGS-EEG2 decoder using a labeled session-three prefix."""

from __future__ import annotations

import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import trials_path
from .contrastive_retrieval import multi_positive_infonce
from .eegnet import EEGNetEmbedding, channel_moments, predict
from .retrieval import (
    closed_metrics,
    d05_arrays,
    operating_metrics,
    query_inputs,
    same_retrieval_config,
    save_json,
    support_overlap,
    unit,
)

CONFIG = "settings/configs/things_eeg2/session_calibration.json"
UPDATE_ARMS = ("target_updates", "source_replay_updates")


def _read(path):
    return json.loads(Path(path).read_text())


def _moments(mean, scale):
    return tuple(
        torch.as_tensor(a, dtype=torch.float32)[None, :, None] for a in (mean, scale)
    )


def _covered_seconds(records, frequency, start, stop):
    intervals = sorted(zip(records.onset_sample + start, records.onset_sample + stop))
    total = 0
    last_stop = -1
    for begin, stop in intervals:
        total += max(0, stop - max(begin, last_stop))
        last_stop = max(last_stop, stop)
    return float(total / frequency)


class SessionRefresh:
    """Load one participant's prepared THINGS-EEG2 trials and early-to-late fit.

    Parameters
    ----------
    config : str or Path
        Refresh JSON with paths to the EEG preparation and session-transfer settings.
    subject : int
        Participant included in the refresh cohort.

    Attributes
    ----------
    epochs : numpy.memmap
        Prepared EEG in microvolts, shape (trials, 63 channels, 100 time samples).
    features : numpy.memmap
        Unit-normalized CLIP targets, shape (16740 images, 512 features).
    records : pandas.DataFrame
        Ordered trial metadata. Each epoch row indexes the first axis of `epochs`.
    source_norm : tuple of torch.Tensor
        Source-fit channel mean and scale, each with shape (1, 63, 1).
    """

    def __init__(self, config, subject):
        self.config = _read(config)
        if subject not in self.config["subjects"]:
            raise ValueError(f"Subject {subject} is outside the refresh cohort")
        self.subject = subject
        self.base = _read(self.config["base_config"])
        transfer = _read(self.config["transfer_config"])
        target_sessions = {self.config["prefix_session"], self.config["test_session"]}
        directions = [
            direction["name"]
            for direction in transfer["directions"]
            if set(direction["source_sessions"]) == set(self.config["source_sessions"])
            and target_sessions.issubset(direction["target_sessions"])
        ]
        if len(directions) != 1:
            raise ValueError(
                "Expected one transfer direction matching the refresh sessions"
            )
        self.source = Path(transfer["scratch"]) / directions[0] / f"sub-{subject:02d}"
        self.inference_batch_size = transfer["batch_size"]
        self.output = Path(self.config["results"]) / f"sub-{subject:02d}"
        epochs_dir = Path(self.base["scratch"]) / f"sub-{subject:02d}"
        self.records = pd.read_csv(trials_path(epochs_dir))
        if (
            not self.records.query_id.is_unique
            or set(self.records.subject) != {subject}
            or not np.array_equal(self.records.epoch_row, np.arange(len(self.records)))
        ):
            raise ValueError("Expected unique subject-specific trials in epoch order")
        self.epochs = np.load(epochs_dir / "epochs.npy", mmap_mode="r")
        self.features = np.load(Path(self.base["clip"]) / "features.npy", mmap_mode="r")
        with np.load(self.source / "normalization.npz") as values:
            self.source_norm = _moments(values["mean"], values["scale"])

    def source_model(self):
        """Load the development-selected source-session EEGNet from `best.pt`.

        Returns
        -------
        EEGNetEmbedding
            Float32 CPU decoder, with a 512-feature image output.
        """
        model = EEGNetEmbedding().float()
        model.load_state_dict(
            torch.load(self.source / "best.pt", weights_only=True, map_location="cpu")
        )
        return model

    def training_rows(self):
        """Separate unlabeled prefix, prefix-fit, prefix-calibration and source-fit rows.

        Returns
        -------
        tuple
            Four data frames in that order, plus counts and physical support
            durations in seconds. The raw recording header supplies the duration.
        """
        from mne.io import read_raw_fif

        c = self.config
        table = self.records
        prefix = table[(table.session == c["prefix_session"]) & (table.split == "train")]
        target_fit = prefix[prefix.fit_eligible]
        calibration = prefix[prefix.used_calibration]
        source_fit = table[table.fit_eligible & table.session.isin(c["source_sessions"])]
        previous = pd.read_csv(self.source / "selected_training_trials.csv")
        if previous.query_id.tolist() != source_fit.query_id.tolist():
            raise ValueError(
                "Source replay requires the same ordered trials used by the source decoder"
            )
        if (
            len(prefix) != c["expected_prefix_windows"]
            or calibration.empty
            or min(len(target_fit), len(source_fit)) < c["batch_size"]
            or not target_fit.partition.eq("fit").all()
            or not source_fit.partition.eq("fit").all()
        ):
            raise ValueError("Invalid refresh training or calibration trial selection")
        origins = prefix.source.unique()
        if len(origins) != 1:
            raise ValueError("Prefix trials must come from the same recording")
        with read_raw_fif(origins[0], preload=False, verbose="ERROR") as raw:
            frequency, length = float(raw.info["sfreq"]), int(raw.n_times)
        start = round(frequency * self.base["epoch_start_s"])
        stop = round(frequency * self.base["epoch_stop_s_exclusive"])
        if (
            stop <= start
            or not prefix.raw_sfreq.eq(frequency).all()
            or (prefix.onset_sample + start < 0).any()
            or (prefix.onset_sample + stop > length).any()
        ):
            raise ValueError("Prepared epoch windows do not match the prefix recording")
        if support_overlap(target_fit, calibration, stop - start).any():
            raise ValueError("Refresh training and calibration windows overlap")
        exposure = dict(
            raw_record=str(origins[0]),
            raw_samples=length,
            raw_seconds=length / frequency,
            retained_unlabeled_windows=len(prefix),
            decoder_labeled_windows=len(target_fit),
            threshold_labeled_windows=len(calibration),
            source_fit_windows=len(source_fit),
            prefix_window_union_seconds=_covered_seconds(prefix, frequency, start, stop),
            decoder_window_union_seconds=_covered_seconds(
                target_fit, frequency, start, stop
            ),
            threshold_window_union_seconds=_covered_seconds(
                calibration, frequency, start, stop
            ),
            session_sequence=[
                *c["source_sessions"],
                c["prefix_session"],
                c["test_session"],
            ],
        )
        return prefix, target_fit, calibration, source_fit, exposure

    def update(self, rows, norm):
        """Apply matched contrastive updates to a fresh copy of the source model.

        Parameters
        ----------
        rows : pandas.DataFrame
            Eligible, ordered source replay or target prefix fit trials.
        norm : tuple of torch.Tensor
            Two (1, 63, 1) tensors giving the training-arm channel mean and scale.

        Returns
        -------
        tuple
            Updated decoder and the counts of steps and trial presentations.
        """
        c = self.config
        torch.manual_seed(c["seed"])
        np.random.seed(c["seed"])
        random.seed(c["seed"])
        rng = np.random.default_rng(c["seed"])
        model = self.source_model().train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
        )
        batch_size = c["batch_size"]
        identifiers = rows.image_row.to_numpy()
        epoch_rows = rows.epoch_row.to_numpy()
        presented = np.zeros(len(rows), dtype=int)
        discarded = 0
        steps = 0
        # Preserve full minibatches from successive shuffled passes; drop each exhausted tail.
        while steps < c["optimizer_steps"]:
            order = rng.permutation(len(rows))
            usable = len(rows) // batch_size * batch_size
            for start in range(0, usable, batch_size):
                batch = order[start : start + batch_size]
                image_rows = identifiers[batch]
                features = torch.from_numpy(self.features[image_rows])
                eeg = torch.from_numpy(self.epochs[epoch_rows[batch]])
                optimizer.zero_grad(set_to_none=True)
                predicted = model((eeg - norm[0]) / norm[1])
                loss, _, _ = multi_positive_infonce(
                    predicted, features, torch.from_numpy(image_rows), c["temperature"]
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite refresh contrastive loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), c["gradient_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                presented[batch] += 1
                steps += 1
                if start + batch_size == usable:
                    discarded += len(rows) - usable
                if steps == c["optimizer_steps"]:
                    break
        return model, dict(
            steps=steps,
            presentations=int(presented.sum()),
            distinct_windows=int(np.count_nonzero(presented)),
            discarded_tail_windows=discarded,
        )

    def scores(self, model, inputs, norm, gallery):
        """Compute cosine similarity to the split-specific image gallery.

        Parameters
        ----------
        model : EEGNetEmbedding
            Fitted EEG decoder.
        inputs : numpy.ndarray
            EEG with shape (queries, 63 channels, 100 time samples).
        norm : tuple of torch.Tensor
            Per-channel standardization parameters of shape (1, 63, 1).
        gallery : numpy.ndarray
            Fixed unit-length CLIP targets of shape (200, 512).

        Returns
        -------
        numpy.ndarray
            Scores of shape (queries, 200).
        """
        return unit(predict(model, inputs, *norm, self.inference_batch_size)) @ gallery.T

    def _check_native_scores(self, actual, expected, columns):
        c = self.config
        row_ids = np.arange(len(columns))
        rank = (actual >= actual[row_ids, columns, None]).sum(axis=1)
        old_rank = (expected >= expected[row_ids, columns, None]).sum(axis=1)
        if (
            actual.shape != expected.shape
            or not np.allclose(
                actual, expected, atol=c["native_score_atol"], rtol=c["native_score_rtol"]
            )
            or not np.array_equal(rank, old_rank)
        ):
            raise ValueError("Native scores or ranks differ from the source transfer fit")

    def _source_cutoff(self, gallery):
        old = self.source / "contrastive"
        q = _read(old / "calibration_R1_queries.json")
        scores = self.scores(
            self.source_model(), query_inputs(self.epochs, q), self.source_norm, gallery
        )
        with np.load(old / "calibration_R1_aligned.npz") as saved:
            self._check_native_scores(
                scores, saved["full_scores"], [row["target_column"] for row in q]
            )
        absent = d05_arrays(self.base, scores, q)["absent_max"]
        cutoff = float(
            np.quantile(
                absent, 1 - self.config["calibration_absent_far"], method="higher"
            )
        )
        frozen = _read(old / "frozen_before_test.json")["thresholds"]["1"]["aligned"][
            "threshold"
        ]
        if cutoff != frozen:
            raise ValueError(
                "Source calibration cutoff differs from the source transfer fit"
            )
        return cutoff


def fit_prefix(config=CONFIG, subject=1):
    """Fit the two update arms and calibrate refresh thresholds on session three.

    Parameters
    ----------
    config : str or Path
        Refresh JSON including fixed source sessions, prefix support and optimizer settings.
    subject : int
        Participant to calibrate. The saved early-to-late model and its source
        calibration scores must already exist.

    Notes
    -----
    Writes `prefix_fit.pt` with updated weights, prefix moments, frozen cutoffs
    and exposure counts. Session-four EEG is first scored in `evaluate_sessions`.
    """
    data = SessionRefresh(config, subject)
    c = data.config
    if c["optimizer_steps"] <= 0 or c["batch_size"] <= 0:
        raise ValueError(
            "Use positive numbers of optimizer steps and presentations per minibatch"
        )
    data.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=c["cpu_threads"]):
        prefix, target_fit, cal, replay, exposure = data.training_rows()
        mean, scale = channel_moments(data.epochs[prefix.epoch_row.to_numpy()])
        norm = _moments(mean, scale)
        gallery_table = pd.read_csv(data.source / "contrastive/calibration_gallery.csv")
        gallery = data.features[gallery_table.row.to_numpy()]
        source_threshold = data._source_cutoff(gallery)
        column = {name: i for i, name in enumerate(gallery_table.stimulus_id)}
        queries = [
            dict(
                query_id=row.query_id,
                stimulus_id=row.stimulus_id,
                target_column=column[row.stimulus_id],
            )
            for row in cal.itertuples()
        ]
        cal_eeg = data.epochs[cal.epoch_row.to_numpy()]
        states, thresholds, training = {}, {}, {}
        for arm in ("prefix_normalization_plus_threshold", *UPDATE_ARMS):
            if arm == "prefix_normalization_plus_threshold":
                model = data.source_model()
            else:
                rows, train_norm = (
                    (target_fit, norm)
                    if arm == "target_updates"
                    else (replay, data.source_norm)
                )
                model, training[arm] = data.update(rows, train_norm)
                states[arm] = model.state_dict()
            scores = data.scores(model, cal_eeg, norm, gallery)
            menus = d05_arrays(data.base, scores, queries)
            threshold = float(
                np.quantile(
                    menus["absent_max"], 1 - c["calibration_absent_far"], method="higher"
                )
            )
            thresholds[arm] = {
                "value": threshold,
                "rows": len(queries),
                "calibration_metrics": operating_metrics(menus, threshold),
            }
        state = {
            "subject": subject,
            "settings": c,
            "thresholds": thresholds,
            "models": states,
            "prefix_mean": norm[0],
            "prefix_scale": norm[1],
            "fit": training,
            "exposure": exposure,
            "calibration_query_ids": cal.query_id.tolist(),
            "source_threshold": source_threshold,
        }
        with NamedTemporaryFile(dir=data.output, delete=False) as tmp:
            checkpoint = Path(tmp.name)
        try:
            torch.save(state, checkpoint)
            checkpoint.replace(data.output / "prefix_fit.pt")
        finally:
            checkpoint.unlink(missing_ok=True)


def _evaluate_session(data, state):
    c = data.config
    subject = data.subject
    prior_run = data.source / "contrastive"
    threshold = state["source_threshold"]
    original_queries = _read(prior_run / "target_test_R1_queries.json")
    selected = [
        i
        for i, query in enumerate(original_queries)
        if query["sessions"] == [c["test_session"]]
    ]
    queries = [original_queries[i] for i in selected]
    query_ids = [q["query_id"] for q in queries]
    if len(queries) != c["expected_queries"][str(subject)] or len(set(query_ids)) != len(
        queries
    ):
        raise ValueError("Unexpected number of distinct R1 queries for the test session")
    for query in queries:
        if len(query["epoch_rows"]) != 1:
            raise ValueError("Expected singleton trial queries")
        row = data.records.iloc[query["epoch_rows"][0]]
        if (
            row.split != "test"
            or row.session != c["test_session"]
            or [row.query_id] != query["trial_ids"]
            or row.stimulus_id != query["stimulus_id"]
        ):
            raise ValueError(
                "Test-session query differs from the prepared EEG trial table"
            )
    inputs = query_inputs(data.epochs, queries)
    gallery_table = pd.read_csv(prior_run / "test_gallery.csv")
    gallery = data.features[gallery_table.row.to_numpy()]
    norm = (state["prefix_mean"], state["prefix_scale"])
    reports, arrays = {}, {"query_id": np.asarray(query_ids)}
    with threadpool_limits(limits=c["cpu_threads"]):
        source_model = data.source_model()
        source_scores = data.scores(source_model, inputs, data.source_norm, gallery)
        with np.load(prior_run / "target_test_R1_aligned.npz") as source:
            expected = source["full_scores"][selected]
        columns = np.array([q["target_column"] for q in queries])
        data._check_native_scores(source_scores, expected, columns)
        source_menus = d05_arrays(data.base, source_scores, queries)
        expected_menus = d05_arrays(data.base, expected, queries)
        for key in ("present_max", "absent_max"):
            if not np.array_equal(
                source_menus[key] > threshold, expected_menus[key] > threshold
            ):
                raise ValueError(
                    "Native operating decisions differ from the source transfer fit"
                )
        prefix_scores = data.scores(source_model, inputs, norm, gallery)
        for arm in c["arms"]:
            if arm in UPDATE_ARMS:
                model = data.source_model()
                model.load_state_dict(state["models"][arm])
                scores = data.scores(model, inputs, norm, gallery)
            else:
                scores = source_scores if arm == "native_no_refresh" else prefix_scores
            cutoff = (
                threshold
                if arm in ("native_no_refresh", "prefix_normalization_only")
                else state["thresholds"][arm]["value"]
            )
            menus = (
                source_menus
                if arm == "native_no_refresh"
                else d05_arrays(data.base, scores, queries)
            )
            reports[arm] = dict(
                operating=operating_metrics(menus, cutoff),
                closed=closed_metrics(scores, columns),
            )
            arrays[arm + "__scores"] = scores
            arrays[arm + "__present_correct"] = menus["present_correct"]
            arrays[arm + "__present_accepted"] = menus["present_max"] > cutoff
            arrays[arm + "__absent_accepted"] = menus["absent_max"] > cutoff
    with NamedTemporaryFile(dir=data.output, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(data.output / "query_results.npz")
    report = dict(
        person=subject,
        queries=len(queries),
        arms=reports,
        fit=state["fit"],
        exposure=state["exposure"],
    )
    save_json(data.output / "summary.json", report)
    return report


def evaluate_sessions(config=CONFIG):
    """Evaluate all five access conditions on the same session-four R1 queries.

    Parameters
    ----------
    config : str or Path
        Refresh JSON used to generate the cohort's `prefix_fit.pt` files. All
        participant cutoffs and updates are loaded before any test EEG is scored.

    Notes
    -----
    Writes `sub-*/query_results.npz` (one score matrix of shape (queries, 200)
    per arm, paired query IDs, decisions) and per-participant `summary.json`.
    """
    c = _read(config)
    states = {}
    for subject in c["subjects"]:
        file = Path(c["results"]) / f"sub-{subject:02d}" / "prefix_fit.pt"
        state = torch.load(file, weights_only=True, map_location="cpu")
        if state["subject"] != subject or not same_retrieval_config(state["settings"], c):
            raise ValueError("Prefix checkpoint and evaluation settings differ")
        states[subject] = state
    for subject, state in states.items():
        _evaluate_session(SessionRefresh(config, subject), state)


def summarize(config=CONFIG):
    """Average the target-update versus source-replay contrast across people.

    Parameters
    ----------
    config : str or Path
        Refresh JSON specifying participants and their saved `summary.json` folders.

    Returns
    -------
    dict
        Equal-participant primary contrast and mean retrieval/acceptance metrics
        for the five arms. Also writes `summary.json` at the cohort results root.
    """
    c = _read(config)
    output = Path(c["results"])
    per_person = [_read(output / f"sub-{p:02d}" / "summary.json") for p in c["subjects"]]
    primary = []
    for subject, report in zip(c["subjects"], per_person, strict=True):
        if (
            report["person"] != subject
            or report["queries"] != c["expected_queries"][str(subject)]
        ):
            raise ValueError(
                "Unexpected participant or query support in saved refresh results"
            )
        arms = report["arms"]
        primary.append(
            arms["target_updates"]["operating"]["present_correct_accepted_rate"]
            - arms["source_replay_updates"]["operating"]["present_correct_accepted_rate"]
        )
    metric_names = {
        "operating": (
            "present_correct_accepted_rate",
            "absent_false_acceptance",
            "present_acceptance",
        ),
        "closed": ("top1", "top5", "mean_rank"),
    }
    means = {
        arm: {
            section: {
                metric: float(
                    np.mean([p["arms"][arm][section][metric] for p in per_person])
                )
                for metric in metrics
            }
            for section, metrics in metric_names.items()
        }
        for arm in c["arms"]
    }
    result = dict(
        participants=len(per_person),
        queries=sum(p["queries"] for p in per_person),
        conditions=len(c["arms"]),
        new_fits=len(UPDATE_ARMS) * len(per_person),
        primary_target_minus_source_replay_equal_person=float(np.mean(primary)),
        primary_per_person=primary,
        equal_person=means,
        per_person=per_person,
        limitations=c["limitations"],
    )
    save_json(output / "summary.json", result)
    return result
