"""Chronological word prediction using fixed Nieuwland EEG and language scores."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..language.fusion_context import opaque_query_id
from ..language.fusion_metrics import equal_person, fuse, metrics
from ..language.fusion_scoring import FrozenScorer
from ..language.window_tables import history_table_path
from .word_history_policy import ARMS, eligible, rollout, schedule


def _read(path):
    return json.loads(Path(path).read_text())


def _save(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(report, out, allow_nan=False, indent=2)
        out.write("\n")
    Path(out.name).replace(path)


def _arrays(path, fields):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in fields}


class ContextScores:
    """Score a fixed menu of candidate words after a predicted prefix.

    Parameters
    ----------
    model : FrozenScorer
        Frozen GPT-2 scorer on the selected device.
    candidates : sequence of str
        Word strings in the native split-specific gallery order.
    """

    def __init__(self, model, candidates):
        self._score = lru_cache(maxsize=8192)(lambda text: model.score(text, candidates))

    def __call__(self, prefix):
        """Return summed token log probabilities, one per candidate word."""
        return self._score(prefix)


class WordHistorySplit:
    """EEG windows aligned with fixed neural scores and transcript-conditioned LM scores.

    Parameters
    ----------
    config : dict
        Split input paths and the frozen calibration of context/neural fusion.
    split : {'val', 'test'}
        All rows and prefix events come from this split.
    """

    def __init__(self, config, split):
        if "contrasts" in config:
            self.contrasts = config["contrasts"]
        else:
            # Older settings predate configurable comparisons.
            settings = Path(__file__).resolve().parents[2] / "settings/configs/nieuwland"
            self.contrasts = _read(settings / "word_history.json")["contrasts"]
        paths = config["splits"][split]
        with history_table_path(paths, split).open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        neural = _arrays(
            paths["neural"], ("scores", "event_id", "truth", "subject", "candidate_texts")
        )
        self.neural = neural["scores"]
        self.subject = neural["subject"]
        self.truth = neural["truth"]
        self.candidates = neural["candidate_texts"].tolist()
        self.oracle = _arrays(
            paths["oracle"],
            (
                "scores",
                "contexts",
                "row_to_context",
                "prior",
                "query_id",
                "candidate_texts",
            ),
        )
        self.calibration = _read(config["calibration"])["result"][
            "oracle_past_transcript"
        ]
        for key, value in config["fixed_calibration"].items():
            if self.calibration[key] != value:
                raise ValueError(f"Unexpected oracle-validation calibration for {key}")
        ids = [r["event_id"] for r in self.rows]
        if not ids or neural["event_id"].tolist() != ids or len(set(ids)) != len(ids):
            raise ValueError(
                "Neural scores and EEG windows must have the same event IDs in the same order"
            )
        if self.subject.tolist() != [r["subject"] for r in self.rows] or any(
            r["split"] != split for r in self.rows
        ):
            raise ValueError(
                "Participant IDs or split labels differ between scores and EEG windows"
            )
        if len(set(self.candidates)) != len(self.candidates) or not self.candidates:
            raise ValueError("Candidate words must be unique")
        if (
            self.candidates != _read(paths["menu"])["candidate_texts"]
            or self.candidates != self.oracle["candidate_texts"].tolist()
        ):
            raise ValueError(
                "Neural and language-model galleries must have the same candidate order"
            )
        if (
            self.neural.shape != (len(ids), len(self.candidates))
            or not np.isfinite(self.neural).all()
        ):
            raise ValueError("Invalid neural score matrix")
        if (
            self.truth.shape != (len(ids),)
            or self.truth.dtype.kind not in "iu"
            or np.any((self.truth < 0) | (self.truth >= len(self.candidates)))
        ):
            raise ValueError("Invalid target columns in neural scores")
        if [self.candidates[i] for i in self.truth] != [r["text"] for r in self.rows]:
            raise ValueError("Words in the EEG window table disagree with target columns")
        if self.oracle["query_id"].tolist() != [opaque_query_id(i) for i in ids]:
            raise ValueError(
                "Oracle scores and EEG windows must have the same query IDs in the same order"
            )
        mapping = self.oracle["row_to_context"]
        if (
            mapping.shape != (len(ids),)
            or mapping.dtype.kind not in "iu"
            or np.any((mapping < 0) | (mapping >= len(self.oracle["contexts"])))
            or self.oracle["scores"].shape
            != (len(self.oracle["contexts"]), len(self.candidates))
            or self.oracle["prior"].shape != (len(self.candidates),)
        ):
            raise ValueError("Invalid oracle history indices or scores")
        self.groups = schedule(self.rows)

    def recurrent(self, events, score):
        """Roll out four policies using only completed earlier events.

        Parameters
        ----------
        events : list of dict
            One chronological sequence with onset and stop in seconds.
        score : callable
            Maps a prefix of predicted words to log scores in gallery order.

        Returns
        -------
        dict
            Four score matrices of shape (sequence length, gallery size).
        """
        c = self.calibration
        return rollout(
            events,
            self.candidates,
            self.neural,
            score,
            c["temperature"],
            c["lambda"],
            c["neural_scale"],
        )[0]

    def anchors(self, indices, language):
        """Score five reference arms for selected rows using matched LM scores.

        Parameters
        ----------
        indices : sequence of int
            Row indices in this split's EEG window table.
        language : dict
            Context likelihoods, row-to-context lookup and empty-prefix prior.

        Returns
        -------
        dict
            Scores for oracle C/CN, neural N, empty-prefix P and nohistory CN.
        """
        context = language["scores"][language["row_to_context"][indices]]
        neural = self.neural[indices]
        prior = np.broadcast_to(language["prior"], neural.shape)
        c = self.calibration
        return dict(
            oracle_C=context / c["temperature"],
            oracle_CN=fuse(context, neural, c),
            N=neural,
            P=prior / c["temperature"],
            nohistory_CN=fuse(prior, neural, c),
        )


class _Readout:
    def __init__(self, split):
        self.split = split
        self.values = {}

    def add(self, indices, scores):
        truth = self.split.truth[indices]
        for arm, values in scores.items():
            stats = metrics(values, truth)
            stats["emitted_top1"] = (values.argmax(1) == truth).astype(float)
            if arm not in self.values:
                self.values[arm] = {
                    k: np.full(len(self.split.rows), np.nan) for k in stats
                }
            for k, v in stats.items():
                self.values[arm][k][indices] = v

    def summary(self, history_counts):
        subjects = self.split.subject
        for stats in self.values.values():
            if any(not np.isfinite(v).all() for v in stats.values()):
                raise ValueError("Incomplete or nonfinite history evaluation")
        people = sorted(set(subjects))
        per_person = []
        for person in people:
            mask = subjects == person
            per_person.append(
                dict(
                    subject=str(person),
                    rows=int(mask.sum()),
                    arms={
                        a: {k: float(values[mask].mean()) for k, values in stats.items()}
                        for a, stats in self.values.items()
                    },
                )
            )
        effects = {
            a + "-minus-" + b: {
                k: equal_person(v - self.values[b][k], subjects)
                for k, v in self.values[a].items()
            }
            for a, b in self.split.contrasts
        }
        nonempty, ongoing = history_counts
        return dict(
            status="complete",
            rows=len(subjects),
            participants=len(people),
            candidates=len(self.split.candidates),
            exclusions=0,
            effects=effects,
            per_person=per_person,
            arms={
                a: {k: equal_person(v, subjects) for k, v in stats.items()}
                for a, stats in self.values.items()
            },
            history_nonempty=nonempty,
            history_empty=len(subjects) - nonempty,
            ongoing_predecessors_excluded=ongoing,
        )


def _history_counts(events):
    return (
        sum(bool(eligible(events, e)) for e in events),
        sum(p["start"] < e["start"] < p["stop"] for e in events for p in events),
    )


def profile_validation(config):
    """Check oracle scores and replay the prescribed chronological VAL slice.

    Parameters
    ----------
    config : str or Path
        JSON with local snapshot, native split files and validation query count.

    Returns
    -------
    dict
        Validation support, group count and maximum oracle score discrepancy.
    """
    c = _read(config)
    data = WordHistorySplit(c, "val")
    score = ContextScores(
        FrozenScorer(c["snapshot"], device=c["device"]), data.candidates
    )
    errors = []
    for i in {0, len(data.oracle["contexts"]) // 2, len(data.oracle["contexts"]) - 1}:
        calculated = score(str(data.oracle["contexts"][i]))
        original = data.oracle["scores"][i]
        if (
            not np.allclose(calculated, original, atol=2e-4, rtol=2e-5)
            or calculated.argmax() != original.argmax()
        ):
            raise ValueError("GPT-2 validation scores disagree with the native oracle")
        errors.append(float(np.max(np.abs(calculated - original))))
    count = groups = 0
    limit = c["validation_queries"]
    for _, events in data.groups:
        prefix = events[: limit - count]
        scores = data.recurrent(prefix, score)
        replay = data.recurrent(prefix, score)
        if any(not np.array_equal(scores[a], replay[a]) for a in ARMS):
            raise ValueError("Chronological replay differs on validation")
        count += len(prefix)
        groups += 1
        if count == limit:
            break
    if count != limit:
        raise ValueError("Validation split does not cover the configured profile size")
    result = dict(
        rows=count,
        groups=groups,
        max_oracle_error=max(errors),
        calibration=data.calibration,
        snapshot=c["snapshot"],
        device=c["device"],
    )
    _save(Path(c["output"]) / "validation.json", result)
    return result


def evaluate_test(config):
    """Evaluate nine history conditions with fixed oracle-VAL fusion on TEST.

    Parameters
    ----------
    config : str or Path
        History experiment JSON specifying the local GPT-2 checkpoint and frozen scores.

    Returns
    -------
    dict
        Equal-participant candidate retrieval metrics and paired arm contrasts.
    """
    c = _read(config)
    profile = _read(Path(c["output"]) / "validation.json")
    data = WordHistorySplit(c, "test")
    if (
        profile["rows"] != c["validation_queries"]
        or profile["calibration"] != data.calibration
        or profile["snapshot"] != c["snapshot"]
        or profile["device"] != c["device"]
    ):
        raise ValueError(
            "Validation parity and replay must use the same frozen model and calibration"
        )
    score = ContextScores(
        FrozenScorer(c["snapshot"], device=c["device"]), data.candidates
    )
    readout = _Readout(data)
    nonempty = ongoing = 0
    for _, events in data.groups:
        indices = [e["index"] for e in events]
        scores = data.recurrent(events, score)
        scores.update(data.anchors(indices, data.oracle))
        readout.add(indices, scores)
        n, o = _history_counts(events)
        nonempty += n
        ongoing += o
    result = readout.summary((nonempty, ongoing))
    _save(Path(c["output"]) / "summary.json", result)
    return result
