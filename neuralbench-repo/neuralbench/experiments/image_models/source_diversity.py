"""Compare source-participant diversity and source-trial count in THINGS-EEG2.

The three pooled EEGNet models share targets, source development/calibration
queries, optimization budget and initialization. Each fit uses only its arm's
EEG and its own channel normalization. R1 and R4 test the same three held-out
people with cutoffs frozen before opening their EEG.
"""

from __future__ import annotations

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from ..image_core import trials_path
from ..image_core.eegnet import EEGNetEmbedding, predict
from ..image_core.retrieval import (
    closed_metrics,
    d05_arrays,
    derangement,
    operating_metrics,
    query_inputs,
    unit,
)
from .eegnet_training import check_personal_reference, train_fixed_updates

SOURCE_PEOPLE = (7, 10, 4, 6)
DEV_CAL_PEOPLE = (7, 10)
TARGET_PEOPLE = (1, 2, 3)
ARMS = {
    "two_people_two_trials": (SOURCE_PEOPLE[:2], 2),
    "four_people_one_trial": (SOURCE_PEOPLE, 1),
    "four_people_two_trials": (SOURCE_PEOPLE, 2),
}
VARIANTS = ("aligned", "pairing_control", "no_eeg_prior")


def _read(path):
    return json.loads(path.read_text())


def _write(path, writer):
    """Publish complete results, including on retried runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            writer(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    _write(path, lambda stream: stream.write(data))


def select_sources(records):
    """Select source trials shared across the three model fits.

    Parameters
    ----------
    records
        Mapping from the four source participant IDs to trial tables with
        stimulus IDs, session numbers, FIT eligibility and original EEG row indices.

    Returns
    -------
    dict
        Ordered trial rows per arm. The first two arms have equal numbers of
        trials, while the third doubles the second arm's trial count.
    """
    groups = {}
    for person in SOURCE_PEOPLE:
        rows = records[person]
        eligible = rows.loc[rows.fit_eligible]
        if set(eligible.partition) != {"fit"} or set(eligible.split) != {"train"}:
            raise ValueError(
                f"Participant {person} has eligible rows outside training FIT"
            )
        pool = defaultdict(list)
        for row in eligible.itertuples():
            pool[row.stimulus_id, int(row.session)].append(row)
        for key, trials in pool.items():
            # This ordering defines which original measurements enter each arm.
            trials.sort(
                key=lambda row: sha256(
                    f"source_diversity_v1:trial:{row.query_id}".encode()
                ).hexdigest()
            )
        groups[person] = {
            key: trials[:2] for key, trials in pool.items() if len(trials) >= 2
        }
    keys = sorted(set.intersection(*(set(table) for table in groups.values())))
    if not keys:
        raise ValueError(
            "No image/session pairs with two eligible trials in every source"
        )
    for key in keys:
        images = {
            (r.image_key, r.image_row, r.concept)
            for p in SOURCE_PEOPLE
            for r in groups[p][key]
        }
        if len(images) != 1:
            raise ValueError(f"Inconsistent gallery identity across people for {key}")
    return {
        arm: [row for key in keys for p in people for row in groups[p][key][:count]]
        for arm, (people, count) in ARMS.items()
    }


class SourcePanel:
    """Load participant-aligned THINGS EEG and the frozen reference galleries.

    Parameters
    ----------
    prepared
        Directory with the reference EEG trial table and epochs per participant.
    reference
        Directory with the contrastive model's split-specific queries and galleries.
    features
        Path to the 16,740 × 512 normalized CLIP feature matrix.
    """

    def __init__(self, prepared, reference, features):
        self.prepared = Path(prepared)
        self.reference = Path(reference)
        self.features = np.load(features, mmap_mode="r")
        if self.features.shape != (16740, 512):
            raise ValueError("Expected the 16,740 THINGS CLIP image vectors")
        self.records = {}
        self.epochs = {}
        self.channels = None

    def load_person(self, person):
        """Return a participant's trial table and memory-mapped (trial, 63, 100) EEG."""
        if person not in self.records:
            path = self.prepared / f"sub-{person:02d}"
            channels = _read(path / "prepared.json")["channels"]
            if self.channels is not None and channels != self.channels:
                raise ValueError(f"EEG channel ordering differs for person {person}")
            self.channels = channels
            rows = pd.read_csv(trials_path(path))
            if rows.fit_eligible.dtype != bool or set(rows.subject) != {person}:
                raise ValueError(
                    f"Invalid FIT mask or subject identity for person {person}"
                )
            if not rows.query_id.is_unique or not np.array_equal(
                rows.epoch_row, np.arange(len(rows))
            ):
                raise ValueError(f"EEG rows are not aligned for person {person}")
            eeg = np.load(path / "epochs.npy", mmap_mode="r")
            if eeg.shape != (len(rows), 63, 100):
                raise ValueError(
                    f"Expected 63 × 100 EEG samples per trial for person {person}"
                )
            self.records[person], self.epochs[person] = rows, eeg
        return self.records[person], self.epochs[person]

    def query_set(self, person, split, repeat):
        """Build one participant's query EEG and 200-image gallery.

        Parameters
        ----------
        person
            Participant ID in the requested split.
        split
            Development, calibration or test partition of the reference experiment.
            Use the lowercase name.
        repeat
            Number of EEG trials averaged within each query (1 or 4).
        """
        path = self.reference / f"sub-{person:02d}"
        if split == "development":
            queries = _read(path / "development_queries.json")
            gallery = pd.read_csv(path / "development_gallery.csv")
        else:
            queries = _read(path / "contrastive" / f"{split}_R{repeat}_queries.json")
            gallery = pd.read_csv(path / "contrastive" / f"{split}_gallery.csv")
        targets = np.array([q["target_column"] for q in queries], dtype=int)
        if len(gallery) != 200 or len(queries) != 800 // repeat:
            raise ValueError(f"Unexpected {split} gallery or R{repeat} query count")
        for q, image in zip(queries, gallery.iloc[targets].stimulus_id, strict=True):
            if (
                image != q["stimulus_id"]
                or person != q["subject"]
                or len(q["epoch_rows"]) != repeat
            ):
                raise ValueError("Query identities do not match the requested gallery")
        rows, epochs = self.load_person(person)
        epoch_rows = np.array([q["epoch_rows"] for q in queries]).ravel()
        selected = rows.iloc[epoch_rows]
        ids = [trial for q in queries for trial in q["trial_ids"]]
        partition = "dev" if split == "development" else split
        if (
            selected.query_id.tolist() != ids
            or set(selected.partition) != {partition}
            or not np.array_equal(
                selected.stimulus_id, np.repeat(gallery.iloc[targets].stimulus_id, repeat)
            )
        ):
            raise ValueError(
                "Query trial identities or partition disagree with the prepared EEG"
            )
        return {
            "queries": queries,
            "x": query_inputs(epochs, queries),
            "targets": targets,
            "gallery": self._image_vectors(gallery.row.to_numpy()),
            "pairing": derangement({"seed": 33}, queries),
        }

    def _image_vectors(self, rows):
        vectors = np.asarray(self.features[rows])
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-4):
            raise ValueError("THINGS CLIP inputs must be finite unit vectors")
        return vectors

    def fit_arrays(self, rows):
        """Return FIT EEG, projected CLIP targets and image-row IDs in trial order."""
        x = np.empty((len(rows), 63, 100), dtype=np.float32)
        for person in sorted({r.subject for r in rows}):
            indices = [i for i, row in enumerate(rows) if row.subject == person]
            _, eeg = self.load_person(person)
            x[indices] = eeg[[rows[i].epoch_row for i in indices]]
        image_ids = np.array([r.image_row for r in rows], dtype=np.int64)
        return x, self._image_vectors(image_ids), image_ids


def _score(net, norm, data):
    return unit(predict(net, data["x"], *norm, 256)) @ data["gallery"].T


def _variants(net, norm, prior, data):
    aligned = _score(net, norm, data)
    return {
        "aligned": aligned,
        "pairing_control": aligned[data["pairing"]],
        "no_eeg_prior": np.repeat(prior[None], len(aligned), axis=0) @ data["gallery"].T,
    }


def fit_sources(prepared, reference, features, output, profile_only=False):
    """Train three source models and calibrate all thresholds on people 7 and 10.

    Parameters
    ----------
    prepared
        Root of the prepared EEG epochs and trial tables.
    reference
        Root of the contrastive experiment's saved queries and galleries.
    features
        NumPy file of frozen, normalized CLIP embeddings in image-row order.
    output
        Destination for the pooled fits, development histories and calibration scores.
    profile_only : bool
        Time and checkpoint the first official 163-update interval of the
        four-participant, two-trial arm. The full fit resumes that interval.

    Returns
    -------
    dict
        FIT trial count and development-selected optimizer step for each arm.
    """
    panel = SourcePanel(prepared, reference, features)
    sources = select_sources({p: panel.load_person(p)[0] for p in SOURCE_PEOPLE})
    expected = [2824, 2824, 5648]
    if [len(rows) for rows in sources.values()] != expected:
        raise ValueError(
            "The original source panel requires 706 matched image/session keys"
        )
    development = [panel.query_set(p, "development", 4) for p in DEV_CAL_PEOPLE]
    probe = development[0]
    check_personal_reference(
        panel.reference / "sub-07",
        "development",
        4,
        probe["x"],
        probe["gallery"],
        probe["targets"],
    )
    calibration = (
        {}
        if profile_only
        else {
            r: [panel.query_set(p, "calibration", r) for p in DEV_CAL_PEOPLE]
            for r in (1, 4)
        }
    )
    output = Path(output)

    def dev_metrics(net, norm):
        per_person = [
            closed_metrics(_score(net, norm, d), d["targets"]) for d in development
        ]
        return {
            name: float(np.mean([p[name] for p in per_person]))
            for name in ("top1", "top5", "mean_rank", "mean_target_score")
        }

    fits = {}
    profiled_arm = "four_people_two_trials"
    if profile_only:
        sources = {profiled_arm: sources[profiled_arm]}
    for arm, rows in sources.items():
        x, y, ids = panel.fit_arrays(rows)
        net, norm, prior, history, best_step = train_fixed_updates(
            x,
            y,
            ids,
            dev_metrics,
            profile_only=profile_only,
            profile_checkpoint=output / "profile_checkpoint.pt"
            if arm == profiled_arm
            else None,
        )
        if profile_only:
            report = {"arm": arm, **history[0]}
            _write_json(output / "training_profile.json", report)
            return report
        thresholds = {}
        score_arrays = {}
        for repeat, datasets in calibration.items():
            absent = defaultdict(list)
            for person, data in zip(DEV_CAL_PEOPLE, datasets, strict=True):
                for variant, value in _variants(net, norm, prior, data).items():
                    packed = d05_arrays({"seed": 33}, value, data["queries"])
                    absent[variant].append(packed["absent_max"])
                    score_arrays[f"sub{person}_R{repeat}_{variant}"] = value
            thresholds[str(repeat)] = {
                variant: float(np.quantile(np.concatenate(values), 0.95, method="higher"))
                for variant, values in absent.items()
            }
        _write(
            output / arm / "calibration_scores.npz",
            lambda stream: np.savez_compressed(stream, **score_arrays),
        )
        fits[arm] = {
            "weights": net.state_dict(),
            "norm": norm,
            "prior": torch.from_numpy(prior),
            "thresholds": thresholds,
            "fit_trials": len(rows),
            "best_step": best_step,
        }
        _write_json(output / arm / "history.json", history)
    _write(output / "source_models.pt", lambda stream: torch.save(fits, stream))
    return {
        arm: {"fit_trials": fit["fit_trials"], "best_step": fit["best_step"]}
        for arm, fit in fits.items()
    }


def compare_targets(prepared, reference, features, output):
    """Score held-out participants 1, 2 and 3 with the frozen source fits.

    Parameters
    ----------
    prepared
        Root of the prepared EEG epochs and trial tables.
    reference
        Root of the saved test queries, galleries and personal reference models.
    features
        NumPy file of frozen CLIP image embeddings.
    output
        Directory containing the three calibrated source fits. Per-query scores,
        participant-level metrics and the cohort summary are written here.

    Returns
    -------
    dict
        The cohort report, including the per-person R4 top-1 contrasts.
    """
    output = Path(output)
    fits = torch.load(output / "source_models.pt", map_location="cpu", weights_only=True)
    if set(fits) != set(ARMS):
        raise ValueError("Held-person scoring requires the complete three-arm source fit")
    models = {}
    for arm, fit in fits.items():
        net = EEGNetEmbedding().float()
        net.load_state_dict(fit["weights"])
        models[arm] = net.eval()

    panel = SourcePanel(prepared, reference, features)
    panel.channels = _read(
        Path(prepared) / f"sub-{SOURCE_PEOPLE[0]:02d}" / "prepared.json"
    )["channels"]
    summaries = []
    for person in TARGET_PEOPLE:
        result, saved = {}, {}
        personal_dir = Path(reference) / f"sub-{person:02d}"
        personal_reference = {}
        for repeat in (1, 4):
            key = str(repeat)
            data = panel.query_set(person, "test", repeat)
            personal_reference[key] = check_personal_reference(
                personal_dir, "test", repeat, data["x"], data["gallery"], data["targets"]
            )
            saved[f"R{repeat}_query_ids"] = np.array(
                [q["query_id"] for q in data["queries"]]
            )
            result[key] = {}
            for arm, net in models.items():
                fit = fits[arm]
                result[key][arm] = {}
                for variant, scores in _variants(
                    net, fit["norm"], fit["prior"].numpy(), data
                ).items():
                    packed = d05_arrays({"seed": 33}, scores, data["queries"])
                    result[key][arm][variant] = dict(
                        closed=closed_metrics(scores, data["targets"]),
                        operating=operating_metrics(
                            packed, fit["thresholds"][key][variant]
                        ),
                    )
                    saved[f"R{repeat}_{arm}_{variant}"] = scores
        destination = output / f"target-{person:02d}"
        _write(
            destination / "query_outputs.npz",
            lambda stream: np.savez_compressed(stream, **saved),
        )
        entry = {
            "person": person,
            "native_personal_reference": personal_reference,
            "metrics": result,
        }
        _write_json(destination / "summary.json", entry)
        summaries.append(entry)
    summary = aggregate(summaries)
    _write_json(output / "training_summary.json", summary)
    return summary


def aggregate(summaries):
    """Compare arms on the same held-out people.

    Parameters
    ----------
    summaries
        Per-participant test reports with R1 and R4 metrics for each source arm
        and prediction condition (aligned, pairing control and no-EEG prior).

    Returns
    -------
    dict
        Equal-person means and paired R4 top-1 differences for changing the
        source panel or doubling its trial count.
    """
    if {s["person"] for s in summaries} != set(TARGET_PEOPLE) or len(summaries) != 3:
        raise ValueError(
            "The source-diversity summary requires held-out people 1, 2 and 3"
        )
    summaries = sorted(summaries, key=lambda s: s["person"])
    means = {}
    for repeat in ("1", "4"):
        means[repeat] = {}
        for arm in ARMS:
            means[repeat][arm] = {}
            for variant in VARIANTS:
                observations = [s["metrics"][repeat][arm][variant] for s in summaries]
                means[repeat][arm][variant] = {
                    section: {
                        key: float(np.mean([o[section][key] for o in observations]))
                        for key in keys
                    }
                    for section, keys in (
                        ("closed", ("top1", "top5", "mean_rank")),
                        (
                            "operating",
                            (
                                "present_correct_accepted_rate",
                                "absent_false_acceptance",
                                "present_acceptance",
                            ),
                        ),
                    )
                }
    contrasts = {}
    for name, left, right in (
        ("source_people", "four_people_one_trial", "two_people_two_trials"),
        ("source_trials", "four_people_two_trials", "four_people_one_trial"),
    ):
        differences = [
            s["metrics"]["4"][left]["aligned"]["closed"]["top1"]
            - s["metrics"]["4"][right]["aligned"]["closed"]["top1"]
            for s in summaries
        ]
        contrasts[name] = {
            "per_target": differences,
            "equal_person": float(np.mean(differences)),
        }
    return {
        "people": 3,
        "pooled_fits": 3,
        "unique_R1_queries": 2400,
        "unique_R4_queries": 600,
        "equal_person": means,
        "primary_R4_closed_top1_contrasts": contrasts,
        "per_person": summaries,
    }
