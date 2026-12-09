"""Nested half-span and full-prefix conditions at the same labeled update budget."""

import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from ..artifact_paths import existing_path
from . import sentence_windows_path
from .calibration import fit as native
from .calibration.data import Data, matched_schedule
from .calibration.export import group_schedule, grouped_rows
from .calibration.protocol import check_access, read, save_json, support


def _exposure(rows):
    """Summarize one contiguous-record dose in windows, texts, trials and seconds."""
    result = support(rows)
    result["trials"] = result.pop("original_trials")
    return result


def prepare_design(config):
    """Select nested earlier calibration prefixes by timestamps alone.

    Parameters
    ----------
    config : path-like
        Dose settings pointing to a completed access experiment. For each selected recording,
        the half span ends at the midpoint of the full prefix collection interval.
    """
    cfg = read(config)
    previous = read(cfg["source_config"])
    contracts = read(Path(previous["results"]) / "access_contract.json")["contracts"]
    people = []
    for access in contracts:
        if not access["eligible"]:
            raise ValueError(
                "The dose comparison requires all original target participants"
            )
        label = access["subject"].split("/")[-1]
        fold_path = Path(previous["scratch"]) / "folds" / label / "fold.json"
        fold = read(fold_path)
        if (
            fold["access"] != access
            or fold["adaptation_steps"] != cfg["adaptation_steps"]
        ):
            raise ValueError(
                "Dose and source folds must use the same support and update budget"
            )
        sentence_windows = pd.read_csv(
            sentence_windows_path(fold["prepared"]), float_precision="round_trip"
        )
        prefix = sentence_windows.iloc[access["prefix_rows"]]
        if not (prefix.split.eq("train") & prefix.timeline.eq(access["timeline"])).all():
            raise ValueError(
                f"{label} prefix contains windows outside the selected training record"
            )
        test = sentence_windows.iloc[access["test_rows"]]
        if test.window_start.min() < access["prefix_cutoff"]:
            raise ValueError(f"{label} has a test window preceding the end of the prefix")
        end = prefix.window_start + prefix.window_duration
        midpoint = float((prefix.window_start.min() + end.max()) / 2)
        half = prefix.loc[end <= midpoint]
        if half.text.nunique() < cfg["target_slots"] or len(half) >= len(prefix):
            raise ValueError(
                f"{label} has insufficient distinct sentences for the half-span dose"
            )
        people.append(
            {
                "subject": access["subject"],
                "label": label,
                "source_fold": str(fold_path),
                "doses": {
                    "half_span": half.array_row.tolist(),
                    "full_prefix": prefix.array_row.tolist(),
                },
                "half_cutoff": midpoint,
                "full_cutoff": access["prefix_cutoff"],
                "exposure": {
                    "half_span": _exposure(half),
                    "full_prefix": _exposure(prefix),
                },
                "test_event_ids": access["test_event_ids"],
                "test_rows": access["test_rows"],
            }
        )
    design = {
        "config": cfg,
        "participants": people,
        "query_count": sum(len(p["test_rows"]) for p in people),
    }
    path = Path(cfg["results"]) / "prefix_dose_design.json"
    previous_design = existing_path(path, "dose_manifest.json")
    if previous_design.exists():
        saved = read(previous_design)
        if (
            not _matches_dose_config(saved["config"], cfg)
            or {**saved, "config": cfg} != design
        ):
            raise ValueError("Use a new output directory for changed dose settings")
    save_json(path, design)


class DoseData(Data):
    """Load source transforms from the original fold and personal transforms for this dose.

    Parameters
    ----------
    fold : dict
        The access fold restricted to half-span or full-prefix TRAIN rows.
    """

    def load_norms(self):
        """Load the original source EEG/target transforms and the dose-specific prefix scaler."""
        old = Path(self.fold["source_fold"]["folder"])
        with np.load(old / "source_input_scaler.npz") as z:
            self.norms["source"] = (
                z["center"].astype(np.float32),
                z["scale"].astype(np.float32),
            )
            assert set(z["rows"].tolist()) == set(self.c["source_train_rows"])
        with np.load(self.root / "prefix_input_scaler.npz") as z:
            self.norms["prefix"] = (
                z["center"].astype(np.float32),
                z["scale"].astype(np.float32),
            )
            assert set(z["rows"].tolist()) == self.prefix
        with np.load(old / "target_scaler.npz") as z:
            self.y_mean = torch.from_numpy(z["mean"].copy())
            self.y_scale = torch.from_numpy(z["scale"].copy())
            assert set(z["rows"].tolist()) == set(self.c["source_train_rows"])


def prepare_dose(cfg, person, dose):
    """Assemble the matched update schedule for a nested prefix.

    Parameters
    ----------
    cfg : dict
        Adaptation steps, target slots and output paths.
    person : dict
        Frozen source fold and eligible half/full rows.
    dose : str
        half_span or full_prefix.

    Returns
    -------
    DoseData
        Per-participant inputs, fitted robust channel transforms and 64-example batches.
    """
    source_fold = read(person["source_fold"])
    folder = Path(cfg["scratch"]) / person["label"] / dose
    results = Path(cfg["results"]) / person["label"] / dose
    folder.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    access = deepcopy(source_fold["access"])
    access["prefix_rows"] = person["doses"][dose]
    if dose == "half_span":
        access["prefix_cutoff"] = person["half_cutoff"]
    sentence_windows = pd.read_csv(sentence_windows_path(source_fold["prepared"]))
    access["prefix_event_ids"] = sentence_windows.iloc[
        access["prefix_rows"]
    ].event_id.tolist()
    source = grouped_rows(sentence_windows, access["source_train_rows"])
    prefix = grouped_rows(sentence_windows, access["prefix_rows"])
    targets, _ = group_schedule(
        prefix, cfg["target_slots"], cfg["seed"], cfg["adaptation_steps"]
    )
    schedule = matched_schedule(
        source, targets, sentence_windows.text.to_dict(), cfg["seed"]
    )
    seen = set(schedule.ravel())
    check_access(
        access, "same_prefix_labeled", sorted(seen), sentence_windows, "model_training"
    )
    if seen.intersection(access["prefix_rows"]) != set(access["prefix_rows"]):
        raise ValueError("Dose schedule does not cover all selected prefix rows")
    schedule_path = folder / "prefix_labeled_schedule.npy"
    if schedule_path.exists() and not np.array_equal(np.load(schedule_path), schedule):
        raise ValueError("Saved dose schedule differs from the selected prefix")
    np.save(schedule_path, schedule)
    fold = dict(
        source_fold,
        access=access,
        folder=str(folder),
        results=str(results),
        source_fold=source_fold,
        dose=dose,
        target_slots=cfg["target_slots"],
        adaptation_steps=cfg["adaptation_steps"],
        schedules={"prefix_labeled": str(schedule_path)},
    )
    path = folder / "fold.json"
    if path.exists() and read(path) != fold:
        raise ValueError("Existing dose fold settings differ")
    save_json(path, fold)
    data = DoseData(fold)
    check_access(
        access, "earlier_unlabeled_prefix", access["prefix_rows"], sentence_windows
    )
    x = np.asarray(data.X[access["prefix_rows"]])
    scaler = RobustScaler().fit(x.transpose(0, 2, 1).reshape(-1, 128))
    path = folder / "prefix_input_scaler.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(
            stream, center=scaler.center_, scale=scaler.scale_, rows=access["prefix_rows"]
        )
    path.with_suffix(".tmp").replace(path)
    data.load_norms()
    if dose == "full_prefix":
        with np.load(Path(source_fold["folder"]) / "prefix_input_scaler.npz") as old:
            np.testing.assert_array_equal(
                data.norms["prefix"][0], old["center"].astype(np.float32)
            )
            np.testing.assert_array_equal(
                data.norms["prefix"][1], old["scale"].astype(np.float32)
            )
    return data


@torch.no_grad()
def scores(data, checkpoint, normalization, rows):
    """Score one dose-specific model against the source-standardized gallery.

    Parameters
    ----------
    data : DoseData
        Fold and normalization supports.
    checkpoint : path-like
        Source-replay or labeled adaptation weights.
    normalization : str
        Source or prefix channel transform.
    rows : sequence of int
        Held-out personal TEST rows.

    Returns
    -------
    torch.Tensor
        Retrieval scores shaped (queries, gallery sentences).
    """
    net = native.model(data.fold["config"]["seed"])
    net.load_state_dict(
        torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    )
    net.eval()
    gallery = data.targets(data.fold["gallery_rows"])
    parts = []
    for begin in range(0, len(rows), 64):
        x, _ = data.batch(rows[begin : begin + 64], target_norm=normalization)
        value = native.loss_function().get_scores(net(x), gallery)
        assert torch.isfinite(value).all()
        parts.append(value)
    return torch.cat(parts)


def evaluate(cfg, person, data):
    """Score the same held-out windows across the five matched-dose conditions.

    Parameters
    ----------
    cfg : dict
        Dose settings.
    person : dict
        Frozen target participant and later TEST event IDs.
    data : dict
        DoseData for half_span and full_prefix.

    Returns
    -------
    dict
        Full-gallery top-1, top-5, reciprocal rank and prefix exposures.
    """
    out = Path(cfg["results"]) / person["label"]
    complete = out / "complete.json"
    half, full = data["half_span"], data["full_prefix"]
    old = full.fold["source_fold"]
    rows = person["test_rows"]
    ids = full.sentence_windows.iloc[rows].event_id.to_numpy(dtype=str)
    assert ids.tolist() == person["test_event_ids"]
    lookup = {t: i for i, t in enumerate(full.fold["gallery_texts"])}
    target = np.asarray(
        [lookup[t] for t in full.sentence_windows.iloc[rows].text], dtype=np.int64
    )
    replay = Path(old["folder"]) / "source_replay_final.pt"
    arms = [
        ("no_extra_target", full, replay, "source"),
        ("half_span_unlabeled", half, replay, "prefix"),
        ("full_prefix_unlabeled", full, replay, "prefix"),
        ("half_span_labeled", half, half.root / "prefix_labeled_final.pt", "prefix"),
        ("full_prefix_labeled", full, full.root / "prefix_labeled_final.pt", "prefix"),
    ]
    result = {}
    checks = {}
    for arm, d, checkpoint, norm in arms:
        value = scores(d, checkpoint, norm, rows)
        ranks = native.Rank._compute_ranks_from_scores(
            value, value[torch.arange(len(rows)), torch.from_numpy(target)][:, None], None
        ).numpy()
        if arm in ["no_extra_target", "full_prefix_unlabeled"]:
            oldarm = (
                "no_extra_target"
                if arm == "no_extra_target"
                else "earlier_unlabeled_prefix"
            )
            with np.load(Path(old["results"]) / (oldarm + "_predictions.npz")) as z:
                assert np.array_equal(z["event_ids"], ids) and np.array_equal(
                    z["target_columns"], target
                )
                assert np.array_equal(z["gallery_texts"], full.fold["gallery_texts"])
                np.testing.assert_allclose(
                    value.numpy(), z["scores"], rtol=2e-5, atol=2e-5
                )
                np.testing.assert_allclose(ranks, z["ranks"], rtol=0, atol=1e-6)
                checks[arm] = dict(
                    all_query_ranks_match=True,
                    score_max_absolute_error=float(
                        np.max(np.abs(value.numpy() - z["scores"]))
                    ),
                )
        np.savez_compressed(
            out / (arm + ".npz"),
            event_id=ids,
            scores=value.numpy(),
            ranks=ranks,
            target=target,
        )
        result[arm] = dict(
            queries=len(rows),
            correct_top1=int((ranks < 1).sum()),
            top1=float((ranks < 1).mean()),
            top5=float((ranks < 5).mean()),
            mrr=float((1 / (1 + ranks)).mean()),
        )
    report = dict(
        status="complete",
        subject=person["subject"],
        queries=len(rows),
        candidates=len(lookup),
        arms=result,
        parity=checks,
        exposure=person["exposure"],
    )
    save_json(complete, report)
    return report


def _matches_dose_config(saved, current):
    """Accept the previous location of the bundled source calibration settings."""
    return saved == current or (
        current.get("source_config") == "settings/configs/zuco/calibration.json"
        and saved == {**current, "source_config": "settings/configs/zuco/access.json"}
    )


def run_person(config, person_index, score_test=True):
    """Fit two dose-specific models from the original source checkpoint.

    Parameters
    ----------
    config : path-like
        Settings for the matched two-slot adaptation protocol.
    person_index : int
        Zero-based participant in the fixed nested-prefix design.
    score_test : bool
        False fits both doses without a held-out forward pass. True scores both on common TEST queries.
    """
    cfg = read(config)
    design = read(
        existing_path(
            Path(cfg["results"]) / "prefix_dose_design.json", "dose_manifest.json"
        )
    )
    if not _matches_dose_config(design["config"], cfg):
        raise ValueError("Dose settings differ from the selected trial design")
    person = design["participants"][person_index]
    output = Path(cfg["results"])
    finished = {
        dose
        for dose in cfg["doses"]
        if (
            Path(cfg["scratch"]) / person["label"] / dose / "prefix_labeled_final.pt"
        ).is_file()
        and (output / person["label"] / dose / "prefix_labeled_complete.json").is_file()
    }
    if (
        not score_test
        and len(finished) == len(cfg["doses"])
        and (output / "profile.json").exists()
    ):
        report = read(output / "profile.json")
        if report["subject"] != person["subject"] or not _matches_dose_config(
            report["config"], cfg
        ):
            raise ValueError("Existing dose profile belongs to a different design")
        return
    started = time.monotonic()
    torch.set_num_threads(cfg["threads"])
    with threadpool_limits(cfg["threads"]):
        data = {}
        for dose in cfg["doses"]:
            data[dose] = prepare_dose(cfg, person, dose)
            native.adapt(data[dose], "prefix_labeled")
        if score_test:
            evaluate(cfg, person, data)
        else:
            elapsed = time.monotonic() - started
            save_json(
                output / "profile.json",
                {
                    "subject": person["subject"],
                    "config": cfg,
                    "elapsed_seconds": elapsed,
                    "projected_remaining_cpu_hours_2x": (
                        2 * (11 * elapsed + 12 * 20 + 300) / 3600
                        if not finished
                        else None
                    ),
                    "new_fits": len(data) - len(finished),
                    "fits": len(data),
                    "steps_per_fit": cfg["adaptation_steps"],
                    "test_access": False,
                },
            )
