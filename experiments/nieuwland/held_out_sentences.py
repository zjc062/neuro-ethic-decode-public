"""Nieuwland word decoding with the author's sentence-item families held out."""

import json
from pathlib import Path

from ..artifact_paths import renamed_keyword
from ..language.window_tables import window_table_path


def _canonical_sentence(value):
    if not isinstance(value, str):
        raise ValueError("Missing source sentence")
    return " ".join(value.split())


def family_catalog(workbook):
    """Build the seed-33 train, validation and test assignments before model fitting.

    Parameters
    ----------
    workbook : path-like
        Author workbook REPLICATION_ITEMS.xlsx from the Nieuwland stimuli archive.

    Returns
    -------
    dict
        Exact source sentences and experiment/item IDs for 320 variants of
        160 families. The 128/16/16 split is at the family level.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    sheets = pd.read_excel(
        workbook,
        sheet_name=["Delong_Replication", "Control_experiment"],
        engine="calamine",
    )
    variants = []
    for sheet, experiment in [
        ("Control_experiment", "control"),
        ("Delong_Replication", "delong"),
    ]:
        table = sheets[sheet]
        if len(table) != 80 or sorted(table["Item Number"].astype(int)) != list(
            range(1, 81)
        ):
            raise RuntimeError(f"Unexpected author item identities in {sheet}")
        for _, row in table.iterrows():
            item = int(row["Item Number"])
            if experiment == "control":
                sentences = [
                    (variant, row[variant]) for variant in ("correct", "incorrect")
                ]
            else:
                sentences = [
                    (
                        variant,
                        " ".join(
                            [
                                row["Sentence context"],
                                row[article],
                                row[noun],
                                row["Sentence Ending"],
                            ]
                        ),
                    )
                    for variant, article, noun in [
                        ("expected", "Expected", "Expected.1"),
                        ("unexpected", "Unexpected", "Unexpected.1"),
                    ]
                ]
            for variant, sentence in sentences:
                variants.append(
                    {
                        "source_experiment": experiment,
                        "source_item": item,
                        "source_variant": variant,
                        "family_id": f"{experiment}:{item:03d}",
                        "original_sentence": _canonical_sentence(sentence),
                    }
                )
    if len(variants) != 320 or len({v["original_sentence"] for v in variants}) != 320:
        raise RuntimeError("Source sentence lookup is ambiguous or incomplete")
    families = sorted({v["family_id"] for v in variants})
    train_val, test = train_test_split(
        families, test_size=0.1, random_state=33, shuffle=True
    )
    train, val = train_test_split(
        train_val, test_size=0.1 / 0.9, random_state=33, shuffle=True
    )
    mapping = {
        family: split
        for split, values in [("train", train), ("val", val), ("test", test)]
        for family in values
    }
    for variant in variants:
        variant["split"] = mapping[variant["family_id"]]
    counts = {
        split: sum(value == split for value in mapping.values())
        for split in ("train", "val", "test")
    }
    if counts != {"train": 128, "val": 16, "test": 16}:
        raise RuntimeError("Unexpected catalog split counts")
    return {
        "family_split_counts": counts,
        "family_split_mapping": mapping,
        "variants": variants,
    }


def attach_family_identity(events, catalog_record):
    """Assign workbook family identity and split to original text rows.

    Parameters
    ----------
    events : pandas.DataFrame
        Original Word and Sentence events within the full native study or one
        row per segmented window. The original split is kept in reference_split.
    catalog_record : dict
        Workbook variants and fixed family-to-split mapping from family_catalog.

    Returns
    -------
    pandas.DataFrame
        A copy in input order; non-text events retain EEG timeline information.
    """
    import pandas as pd

    lookup = {row["original_sentence"]: row for row in catalog_record["variants"]}
    out = events.copy()
    if "reference_split" in out:
        raise RuntimeError("Refusing to apply family adapter twice")
    out["reference_split"] = out["split"]
    text_rows = out.type.isin(["Word", "Sentence"])
    sentences = out.loc[text_rows, "sentence"].copy()
    sentence_rows = out.loc[text_rows, "type"].eq("Sentence")
    sentences.loc[sentence_rows] = out.loc[sentences.index[sentence_rows], "text"]
    normalized = sentences.map(_canonical_sentence)
    missing = sorted(set(normalized) - set(lookup))
    if missing:
        raise RuntimeError(
            f"Unmatched original sentences ({len(missing)}); no rows dropped: {missing[:10]}"
        )
    for field in ("source_experiment", "source_item", "source_variant", "family_id"):
        values = {sentence: row[field] for sentence, row in lookup.items()}
        out[field] = pd.Series(index=out.index, dtype="object")
        out.loc[text_rows, field] = normalized.map(values)
    out["split"] = out.family_id.map(catalog_record["family_split_mapping"])
    words = out.loc[out.type.eq("Word")]
    if words[["family_id", "split"]].isna().any().any():
        raise RuntimeError("Retained Word lacks verified family/split")
    if (words.groupby("family_id").split.nunique() > 1).any():
        raise RuntimeError("Family crossed split")
    return out


def _coverage(frame, split_field):
    columns = {
        "participants": "subject",
        "timelines": "timeline",
        "families": "family_id",
        "sentences": "sentence",
        "unique_cleaned_target_word_labels": "text",
    }
    return {
        str(split): {
            "rows": len(group),
            **{
                name: int(group[column].nunique())
                for name, column in columns.items()
                if column in group
            },
        }
        for split, group in frame.groupby(split_field, sort=True)
    }


def _overlaps(frame, split_field):
    output = {}
    for field in ("family_id", "sentence", "text"):
        groups = {
            split: set(group[field].dropna())
            for split, group in frame.groupby(split_field)
        }
        output[field] = {
            f"{a}__{b}": len(groups.get(a, set()) & groups.get(b, set()))
            for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
        }
    return output


def _raw_window_overlap(frame, split_field):
    """Count half-open epoch-support intersections across splits, metadata only."""
    import numpy as np

    if not {"timeline", "window_start", "window_duration", split_field}.issubset(
        frame.columns
    ):
        raise RuntimeError("Actual native window-support metadata is missing")
    if (
        frame.timeline.isna().any()
        or not frame[split_field].isin(["train", "val", "test"]).all()
    ):
        raise RuntimeError("Native window timeline/split identity is missing")
    totals = {
        split: {"windows": 0, "overlapping_other_split_windows": 0}
        for split in ("train", "val", "test")
    }
    per_timeline = {}
    for timeline, group in frame.groupby("timeline", sort=False):
        starts = group.window_start.to_numpy(dtype=float)
        stops = starts + group.window_duration.to_numpy(dtype=float)
        splits = group[split_field].to_numpy()
        if (
            not np.isfinite(starts).all()
            or not np.isfinite(stops).all()
            or (stops <= starts).any()
        ):
            raise RuntimeError("Invalid native window intervals")
        affected = np.zeros(len(group), dtype=bool)
        for split in totals:
            chosen = splits == split
            totals[split]["windows"] += int(chosen.sum())
            other = np.flatnonzero(~chosen)
            ordered = other[np.argsort(starts[other], kind="stable")]
            merged = []
            for index in ordered:
                lo, hi = starts[index], stops[index]
                if merged and lo <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            if not merged or not chosen.any():
                continue
            bounds = np.asarray(merged)
            selected = np.flatnonzero(chosen)
            candidate = np.searchsorted(bounds[:, 1], starts[selected], side="right")
            in_range = candidate < len(bounds)
            hit = np.zeros(len(selected), dtype=bool)
            hit[in_range] = bounds[candidate[in_range], 0] < stops[selected[in_range]]
            affected[selected[hit]] = True
            totals[split]["overlapping_other_split_windows"] += int(hit.sum())
        per_timeline[str(timeline)] = {
            "windows": len(group),
            "overlapping_other_split_windows": int(affected.sum()),
        }
    total_affected = sum(
        row["overlapping_other_split_windows"] for row in totals.values()
    )
    return {
        "definition": "A window counts once if its half-open[start,start+duration) intersects any other-split window from the same native timeline; exact exported segment intervals, no filter-support expansion.",
        "windows": len(frame),
        "overlapping_other_split_windows": total_affected,
        "by_split": totals,
        "by_timeline": per_timeline,
        "raw_eeg_read": False,
        "purging_performed": False,
    }


def prepare(workbook, reference, output):
    """Regroup the reference events and windows by source sentence family.

    Parameters
    ----------
    workbook : path-like
        Nieuwland stimulus workbook from the prepared study.
    reference : path-like
        Word reference run directory containing events and a window table for each split.
    output : path-like
        Directory receiving family_catalog.json, events.pkl and coverage and
        raw-window overlap counts for the two split schemes.
    """
    import pandas as pd

    reference, output = Path(reference), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = family_catalog(workbook)
    events = attach_family_identity(pd.read_pickle(reference / "events.pkl"), catalog)
    windows = pd.concat(
        [
            pd.read_csv(
                window_table_path(reference / f"{split}_windows.csv", split),
                keep_default_na=False,
            )
            for split in ("train", "val", "test")
        ],
        ignore_index=True,
    )
    if windows.event_id.duplicated().any():
        raise ValueError("A reference window appears more than once")
    windows = attach_family_identity(windows, catalog)
    events.to_pickle(output / "events.pkl")
    words = events.loc[events.type.eq("Word")]
    for split in ("train", "val", "test"):
        windows.loc[windows.split.eq(split)].to_csv(
            output / f"{split}_windows.csv", index=False
        )
    coverage = {}
    for key in ("reference_split", "split"):
        coverage[key] = {
            "word_events": _coverage(words, key),
            "windows": _coverage(windows, key),
            "overlap": _overlaps(windows, key),
            "raw_window_overlap": _raw_window_overlap(windows, key),
        }
    (output / "family_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


@renamed_keyword("manifest", "windows")
def full_gallery_readout(true, pred, windows, results):
    """Score all held-out windows against their complete held-out word gallery.

    Parameters
    ----------
    true, pred : numpy.ndarray of shape (n_windows, 300)
        spaCy targets and EEGNet predictions in matched chronological order.
    windows : pandas.DataFrame
        Test-window labels and participant IDs in the same order as pred.
    results : pathlib.Path
        Directory receiving the participant CSV and full-gallery summary JSON.

    Returns
    -------
    dict
        Pooled and equal-participant top-1 accuracy with native midrank ties.
    """
    import numpy as np
    import pandas as pd
    import torch

    from neuraltrain.losses.losses import ClipLoss
    from neuraltrain.metrics.metrics import Rank
    from neuraltrain.metrics.utils import agg_per_group

    labels = windows.text.astype(str).tolist()
    gallery, gallery_labels = agg_per_group(
        torch.from_numpy(true), groups=labels, agg_func="mean"
    )
    gallery_labels = [str(value) for value in gallery_labels]
    columns = {label: index for index, label in enumerate(gallery_labels)}
    if len(columns) != len(gallery_labels) or set(columns) != set(labels):
        raise RuntimeError("Native family full-gallery text identities changed")
    # Exact word labels, not unique vector rows, define the native candidate
    # universe. Equal-vector distinct labels remain present and use native ties.
    criterion = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    rank = np.empty(len(labels), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(labels), 256):
            stop = min(start + 256, len(labels))
            scores = criterion.get_scores(torch.from_numpy(pred[start:stop]), gallery)
            correct = torch.tensor([columns[label] for label in labels[start:stop]])
            true_scores = scores.gather(1, correct[:, None])
            rank[start:stop] = Rank._compute_ranks_from_scores(
                scores, true_scores, None
            ).numpy()
    people = windows.subject.astype(str).to_numpy()
    rows = []
    for person in sorted(set(people)):
        mask = people == person
        rows.append(
            dict(
                subject=person,
                windows=int(mask.sum()),
                correct=int((rank[mask] < 1).sum()),
                top1=float(np.mean(rank[mask] < 1)),
            )
        )
    pd.DataFrame(rows).to_csv(
        results / "participant_full_gallery_metrics.csv", index=False
    )
    summary = dict(
        status="complete",
        gallery_size=len(gallery_labels),
        gallery_labels=gallery_labels,
        distinct_target_vector_count=int(np.unique(gallery.numpy(), axis=0).shape[0]),
        participants=len(rows),
        windows=len(labels),
        correct=int((rank < 1).sum()),
        participant_macro_top1=float(np.mean([row["top1"] for row in rows])),
        pooled_top1=float(np.mean(rank < 1)),
        per_participant=rows,
        primary="Equal-participant mean of single-window full-gallery top1; native midrank ties.",
        target_aggregation="Native mean target per exact cleaned text label; no vector deduplication.",
        inference="Descriptive only; no baseline difference, CIs, bootstrap or significance.",
    )
    (results / "full_gallery_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def evaluate(output):
    """Write full-gallery word accuracy for the held-out source families.

    Parameters
    ----------
    output : path-like
        Family run directory containing aligned test predictions and metadata.
    """
    import numpy as np
    import pandas as pd

    root = Path(output)
    with np.load(root / "test_predictions.npz", allow_pickle=False) as arrays:
        windows = pd.DataFrame({"text": arrays["text"], "subject": arrays["subject"]})
        return full_gallery_readout(arrays["y_true"], arrays["y_pred"], windows, root)
