"""Compare training-derived and supplied word menus for saved Nieuwland EEG predictions."""

import csv
import json
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..language.window_tables import window_table_path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "settings/configs/nieuwland/candidate_lists.json"


def read(path):
    """Read a recipe or saved calibration from JSON.

    Parameters
    ----------
    path
        UTF-8 JSON file.

    Returns
    -------
    dict
        Decoded JSON object.
    """
    return json.loads(Path(path).read_text())


def save(path, value):
    """Write a JSON artifact after serializing it completely.

    Parameters
    ----------
    path
        Destination path.
    value
        JSON-compatible summary or calibration.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def candidate_tie_order(c):
    """Read each word's published position for resolving ties and ordering columns."""
    path = c.get("candidate_tie_order")
    if path is None:
        path = ROOT / read(DEFAULT_CONFIG)["candidate_tie_order"]
    words = Path(path).read_text(encoding="utf-8").splitlines()
    if not words or len(set(words)) != len(words):
        raise ValueError("The candidate tie order must contain each word once")
    return {word: position for position, word in enumerate(words)}


def menu(candidates, train_counts, count, tie_order=None):
    """Select words by training occurrence count and the published tie order.

    Parameters
    ----------
    candidates : sequence of str
        Available exact word forms in the training or supplied vocabulary.
    train_counts : dict
        Counts of training windows per word.
    count : int
        Number of distinct candidate words to retain.
    tie_order : dict, optional
        Position of each word in the configured order.

    Returns
    -------
    list of str
        Frozen column order, including the deterministic first-maximum tie break.
    """
    candidates = list(candidates)
    if len(set(candidates)) != len(candidates) or len(candidates) < count or count < 1:
        raise ValueError("Invalid unique menu support/size")
    if tie_order is None:
        tie_order = candidate_tie_order({})
    missing = set(candidates).difference(tie_order)
    if missing:
        raise ValueError(f"Missing words in candidate_tie_order: {sorted(missing)}")
    selected = sorted(
        candidates, key=lambda text: (-train_counts.get(text, 0), tie_order[text])
    )[:count]
    return sorted(selected, key=tie_order.__getitem__)


def threshold(maximum, present, people, quantile=None):
    """Calibrate the strict cutoff on target-absent validation events.

    Parameters
    ----------
    maximum, present, people : array-like, shape (n_events,)
        Maximum candidate score, target-in-menu flag and participant ID.
    quantile : float, optional
        Cumulative probability of target-absent validation scores at the cutoff.

    Returns
    -------
    dict
        Weighted upper-quantile score, sample support and false acceptance
        rate, assigning equal total probability to each represented participant.
    """
    maximum = np.asarray(maximum)
    present = np.asarray(present, dtype=bool)
    people = np.asarray(people)
    if (
        maximum.shape != present.shape
        or people.shape != present.shape
        or not np.isfinite(maximum).all()
    ):
        raise ValueError("Invalid validation inputs")
    absent = ~present
    if not absent.any():
        raise ValueError("No absent validation examples; do not invent a threshold")
    weights = np.zeros(len(people), dtype=float)
    represented = sorted(set(people[absent]))
    for person in represented:
        mask = absent & (people == person)
        weights[mask] = 1 / (len(represented) * int(mask.sum()))
    order = np.argsort(maximum[absent], kind="stable")
    values = maximum[absent][order]
    mass = np.cumsum(weights[absent][order])
    if quantile is None:
        quantile = read(DEFAULT_CONFIG)["calibration_quantile"]
    if not 0 < quantile < 1:
        raise ValueError("calibration_quantile must be between zero and one")
    index = min(int(np.searchsorted(mass, quantile, side="left")), len(values) - 1)
    result = float(values[index])
    return dict(
        value=result,
        absent_rows=int(absent.sum()),
        absent_people=len(represented),
        weighted_validation_far=float(weights[maximum > result].sum()),
        quantile=quantile,
        rule="Strictly above the equal-person weighted target-absent validation quantile",
    )


def decisions(scores, candidates, truth, cutoff, tie_order=None):
    """Score forced and thresholded retrieval with target-absent queries.

    Parameters
    ----------
    scores
        Query-by-candidate compatibility matrix.
    candidates
        Ordered word gallery.
    truth
        One exact target word per query.
    cutoff
        Strict lower acceptance threshold.
    tie_order : dict, optional
        Configured word positions used to resolve equal scores.

    Returns
    -------
    dict
        Per-query target membership, winning word, native rank and decision flags.
    """
    scores = np.asarray(scores)
    truth = np.asarray(truth, dtype=str)
    if scores.shape != (len(truth), len(candidates)) or not np.isfinite(scores).all():
        raise ValueError("Invalid score shape/values")
    if tie_order is None:
        tie_order = candidate_tie_order({})
    if not set(candidates).issubset(tie_order) or candidates != sorted(
        candidates, key=tie_order.__getitem__
    ):
        raise ValueError("Use the original candidate order to resolve tied scores")
    lookup = {s: i for i, s in enumerate(candidates)}
    column = np.asarray([lookup.get(t, -1) for t in truth])
    present = column >= 0
    choice = scores.argmax(1)
    maximum = scores.max(1)
    accepted = maximum > cutoff
    correct = present & (choice == column)
    rank = np.full(len(truth), -1.0, dtype=float)
    loc = np.flatnonzero(present)
    s = scores[loc]
    target = s[np.arange(len(loc)), column[loc]]
    rank[loc] = (s > target[:, None]).sum(1) + ((s == target[:, None]).sum(1) - 1) / 2
    return dict(
        present=present,
        choice=choice,
        maximum=maximum,
        accepted=accepted,
        correct=correct,
        correct_accepted=correct & accepted,
        wrong_accepted=~correct & accepted,
        rank=rank,
    )


def person_metrics(values, people, common):
    """Aggregate accepted, rejected and forced predictions by participant.

    Parameters
    ----------
    values
        Per-query decisions from decisions.
    people
        Participant ID for each query.
    common
        Boolean mask for targets present in both candidate menus.

    Returns
    -------
    tuple
        Per-participant summaries and equal-participant scores with support counts.
    """
    people = np.asarray(people)
    rows = []
    for person in sorted(set(people)):
        at = people == person
        p = values["present"] & at
        a = (~values["present"]) & at
        both = common & at

        def mean(name, mask):
            return float(values[name][mask].mean()) if mask.any() else None

        rows.append(
            dict(
                subject=str(person),
                queries=int(at.sum()),
                present=int(p.sum()),
                absent=int(a.sum()),
                common_present=int(both.sum()),
                coverage=mean("present", at),
                acceptance=mean("accepted", at),
                correct_accepted=mean("correct_accepted", at),
                wrong_accepted=mean("wrong_accepted", at),
                absent_far=mean("accepted", a),
                present_forced_accuracy=mean("correct", p),
                common_present_forced_accuracy=mean("correct", both),
                common_present_native_midrank_top1=float(
                    (values["rank"][both] < 1).mean()
                )
                if both.any()
                else None,
            )
        )
    keys = [
        "coverage",
        "acceptance",
        "correct_accepted",
        "wrong_accepted",
        "absent_far",
        "present_forced_accuracy",
        "common_present_forced_accuracy",
        "common_present_native_midrank_top1",
    ]
    aggregate = {
        k: dict(
            mean=float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows)
            else None,
            eligible_people=sum(r[k] is not None for r in rows),
        )
        for k in keys
    }
    return rows, aggregate


def read_word_windows(c, split):
    """Read and check the fixed evaluation support of a word split.

    Parameters
    ----------
    c
        Recipe containing paths to each split’s EEG windows and reference support counts.
    split
        One of train, val and test.

    Returns
    -------
    list of dict
        Ordered query metadata with unique event IDs.
    """
    key = f"{split}_windows"
    path = c[key] if key in c else c[f"{split}_manifest"]
    with window_table_path(path, split).open(newline="") as f:
        rows = [
            {k: r[k] for k in ("event_id", "subject", "text", "split")}
            for r in csv.DictReader(f)
        ]
    if len(rows) != c["expected"][f"{split}_rows"] or any(
        r["split"] != split for r in rows
    ):
        raise RuntimeError("Unexpected split or row count in the EEG window table")
    if (
        len({r["event_id"] for r in rows}) != len(rows)
        or len({r["subject"] for r in rows}) != c["expected"]["people"]
    ):
        raise RuntimeError(
            "The EEG window table has duplicate event IDs or unexpected participant coverage"
        )
    if len({r["text"] for r in rows}) != c["expected"][f"{split}_labels"]:
        raise RuntimeError("Exact-text vocabulary changed")
    return rows


# Name used by callers of earlier releases.
manifest = read_word_windows


def build_menus(c, validation_rows):
    """Construct frequency-ranked word menus from the allowed vocabulary.

    Parameters
    ----------
    c
        Recipe containing ordered supplied galleries and the training windows.
    validation_rows
        Validation EEG windows in prediction order.

    Returns
    -------
    dict
        Frozen menus with training counts and per-person support for both splits.
    """
    train = read_word_windows(c, "train")
    counts = dict(Counter(r["text"] for r in train))
    del train
    tie_order = candidate_tie_order(c)
    selected = menu(list(counts), counts, c["candidate_count"], tie_order)
    result = dict(train_counts=counts, train_only=selected, splits={})
    for split in ("val", "test"):
        rows = validation_rows if split == "val" else read_word_windows(c, split)
        labels = read(c[f"{split}_supplied_menu"])["candidate_texts"]
        if set(labels) != {r["text"] for r in rows}:
            raise RuntimeError(
                "Declared supplied menu differs from native metadata repertoire"
            )
        supplied = menu(labels, counts, c["candidate_count"], tie_order)
        support = {
            name: set(v)
            for name, v in [("train_only", selected), ("evaluation_supplied", supplied)]
        }
        shared = support["train_only"] & support["evaluation_supplied"]
        by_person = []
        for person in sorted({r["subject"] for r in rows}):
            values = [r["text"] for r in rows if r["subject"] == person]
            by_person.append(
                dict(
                    subject=person,
                    queries=len(values),
                    **{
                        name: sum(t in pool for t in values)
                        for name, pool in support.items()
                    },
                    common_present=sum(t in shared for t in values),
                )
            )
        result["splits"][split] = dict(
            evaluation_supplied=supplied,
            metadata_support=by_person,
            difficulty={
                name: dict(
                    candidate_count=len(v),
                    mean_character_length=float(np.mean([len(t) for t in v])),
                    train_frequency_range=[
                        min(counts.get(t, 0) for t in v),
                        max(counts.get(t, 0) for t in v),
                    ],
                    train_unseen_candidate_count=sum(t not in counts for t in v),
                )
                for name, v in [
                    ("train_only", selected),
                    ("evaluation_supplied", supplied),
                ]
            },
        )
    return result


def vectors(c):
    """Read static lexical vectors from the original cache or fitted spaCy model.

    Parameters
    ----------
    c
        Recipe specifying a local spaCy model or its indexed 300-dimensional cache.

    Returns
    -------
    callable
        Maps an ordered word list to its float32 target matrix.
    """
    if c.get("target_index"):
        index_path = Path(c["target_index"])
        entries = {}
        with index_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["#key"]
                if key in entries or row["shape"] != [300] or row["dtype"] != "float32":
                    raise ValueError(f"Invalid static vector entry: {key}")
                entries[key] = (index_path.parent / row["filename"], row["offset"])

        @cache
        def data_file(path):
            return np.memmap(path, mode="r", dtype=np.uint8)

        def vector(word):
            path, offset = entries["english:" + word]
            return np.frombuffer(
                data_file(path), dtype=np.float32, count=300, offset=offset
            )
    else:
        from neuralset.extractors.text import SpacyEmbedding

        model = SpacyEmbedding(model_name=c["spacy_model"])

        @cache
        def vector(word):
            return model.get_embedding(word)

    def lookup(words):
        values = np.stack([vector(word) for word in words]).astype(np.float32, copy=False)
        if values.shape != (len(words), 300) or not np.isfinite(values).all():
            raise ValueError("Expected finite 300-dimensional static word vectors")
        return values

    return lookup


def predictions(c, split, rows):
    # Trusted immutable native artifact; object fields are original saved metadata.
    """Align fitted EEG predictions and target vectors with a query schedule.

    Parameters
    ----------
    c
        Recipe pointing to the saved prediction arrays.
    split
        Validation or test split.
    rows
        EEG windows in their saved split order.

    Returns
    -------
    dict
        Aligned query IDs, words, participants, predictions and targets.
    """
    with np.load(
        c[f"{split}_predictions"], allow_pickle=c.get("trusted_legacy_predictions", False)
    ) as z:
        data = {
            k: np.asarray(
                z[k], dtype=str if k in ("event_id", "subject", "text") else np.float32
            )
            for k in ("event_id", "subject", "text", "y_pred", "y_true")
        }
    if len(set(data["event_id"])) != len(data["event_id"]):
        raise RuntimeError("Duplicate saved prediction IDs")
    pos = {str(k): i for i, k in enumerate(data["event_id"])}
    if set(pos) != {r["event_id"] for r in rows}:
        raise RuntimeError("Saved prediction and metadata identity coverage differ")
    order = np.asarray([pos[r["event_id"]] for r in rows])
    data = {k: v[order] for k, v in data.items()}
    for k in ("subject", "text"):
        if data[k].tolist() != [r[k] for r in rows]:
            raise RuntimeError("Prediction metadata join differs")
    if data["y_pred"].shape != (len(rows), 300) or data["y_true"].shape != (
        len(rows),
        300,
    ):
        raise RuntimeError("Native static300 shape differs")
    if not np.isfinite(data["y_pred"]).all() or not np.isfinite(data["y_true"]).all():
        raise RuntimeError("Nonfinite native prediction/target")
    return data


def scores(pred, gallery):
    """Compute the native asymmetric CLIP score against target-normalized prototypes.

    Parameters
    ----------
    pred
        EEG predictions with shape (queries, 300).
    gallery
        Ordered static word vectors with shape (candidates, 300).

    Returns
    -------
    numpy.ndarray
        Raw compatibility scores with shape (queries, candidates).
    """
    import torch

    from neuraltrain.losses.losses import ClipLoss

    criterion = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    with torch.inference_mode():
        return np.concatenate(
            [
                criterion.get_scores(
                    torch.from_numpy(pred[i : i + 256]), torch.from_numpy(gallery)
                ).numpy()
                for i in range(0, len(pred), 256)
            ]
        )


def ranks(values, columns):
    """Compute zero-based retrieval ranks with midpoint ties.

    Parameters
    ----------
    values
        Query-by-candidate scores.
    columns
        Correct candidate column for each row.

    Returns
    -------
    numpy.ndarray
        Average zero-based rank within tied scores for each query.
    """
    target = values[np.arange(len(values)), columns]
    return (values > target[:, None]).sum(1) + (
        (values == target[:, None]).sum(1) - 1
    ) / 2


def parity(c, split, data, get):
    """Check word targets, score matrices and ranks against the source readout.

    Parameters
    ----------
    c
        Recipe with the native score archive for each split.
    split
        Validation or test split.
    data
        Predictions aligned with the native query schedule.
    get
        Static vector lookup for exact words.

    Returns
    -------
    dict
        Maximum vector and score errors and native rank parity.
    """
    import torch

    from neuraltrain.metrics.utils import agg_per_group

    labels = sorted(set(data["text"]))
    cached = get(labels)
    lookup = {t: i for i, t in enumerate(labels)}
    columns = np.asarray([lookup[t] for t in data["text"]])
    expected = cached[columns]
    static_error = float(np.max(np.abs(expected - data["y_true"])))
    if not np.allclose(
        expected,
        data["y_true"],
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(
            "Frozen text-only cache differs from native static row targets"
        )
    # Separate original-aggregation bridge; these prototypes never enter new menus.
    gallery, native_labels = agg_per_group(
        torch.from_numpy(data["y_true"]), data["text"].tolist(), agg_func="mean"
    )
    order = {str(t): i for i, t in enumerate(native_labels)}
    native = scores(data["y_pred"], gallery[[order[t] for t in labels]].numpy())
    with np.load(c[f"{split}_native_scores"], allow_pickle=False) as z:
        ids = z["event_id"].astype(str)
        people = z["subject"].astype(str)
        reference_labels = z["candidate_texts"].astype(str).tolist()
        if (
            len(set(ids)) != len(ids)
            or set(ids) != set(data["event_id"])
            or set(reference_labels) != set(labels)
        ):
            raise RuntimeError("Native score reference identities differ")
        ids_lookup = {t: i for i, t in enumerate(ids)}
        rr = [ids_lookup[t] for t in data["event_id"]]
        if not np.array_equal(people[rr], data["subject"]):
            raise RuntimeError("Native reference person mapping differs")
        cc = [reference_labels.index(t) for t in labels]
        reference = z["scores"][rr][:, cc]
    error = float(np.max(np.abs(native - reference)))
    if not np.allclose(native, reference, atol=2e-5, rtol=2e-5):
        raise RuntimeError(f"Original native score parity failed: {error}")
    if not np.array_equal(ranks(native, columns), ranks(reference, columns)):
        raise RuntimeError("Original native all-query midrank parity failed")
    canonical = scores(data["y_pred"], cached)
    return dict(
        status="passed",
        split=split,
        all_query_native_ranks_equal=True,
        rows=len(columns),
        native_gallery=len(labels),
        native_score_max_abs_error=error,
        static_row_target_max_abs_error=static_error,
        canonical_static_vs_native_mean_max_score_difference=float(
            np.max(np.abs(canonical - native))
        ),
        native_aggregation_is_reference_only=True,
    )


def score_menus(c, split, rows, m, calibrations):
    """Apply the neural and frequency arms to both word menus.

    Parameters
    ----------
    c
        Candidate-access recipe.
    split
        Validation or test split.
    rows
        EEG windows in prediction order.
    m
        Frozen word menus and training word counts.
    calibrations
        Validation thresholds, filled on validation and reused on test.

    Returns
    -------
    tuple
        Per-arm summaries, aligned query decisions and the native parity report.
    """
    data = predictions(c, split, rows)
    get = vectors(c)
    native_comparison = parity(c, split, data, get)
    menu_record = dict(
        train_only=m["train_only"],
        evaluation_supplied=m["splits"][split]["evaluation_supplied"],
    )
    values = {
        (name, "neural"): scores(data["y_pred"], get(texts))
        for name, texts in menu_record.items()
    }
    for name, texts in menu_record.items():
        prior = np.asarray([m["train_counts"].get(t, 0) for t in texts], dtype=float)
        values[name, "train_frequency_prior"] = np.broadcast_to(
            prior, (len(rows), len(texts))
        )
    shared = set(menu_record["train_only"]) & set(menu_record["evaluation_supplied"])
    common = np.asarray([t in shared for t in data["text"]])
    summaries = {}
    arrays = dict(
        event_id=data["event_id"], subject=data["subject"], common_present=common
    )
    tie_order = candidate_tie_order(c)
    for (name, arm), matrix in values.items():
        key = name + "__" + arm
        texts = menu_record[name]
        candidates = set(texts)
        present = np.asarray([t in candidates for t in data["text"]])
        if split == "val":
            calibrations[key] = threshold(
                matrix.max(1), present, data["subject"], c.get("calibration_quantile")
            )
        result = decisions(
            matrix, texts, data["text"], calibrations[key]["value"], tie_order
        )
        person, mean = person_metrics(result, data["subject"], common)
        summaries[key] = dict(
            per_person=person,
            equal_person=mean,
            counts=dict(
                queries=len(rows),
                present=int(present.sum()),
                absent=int((~present).sum()),
                accepted=int(result["accepted"].sum()),
                correct_accepted=int(result["correct_accepted"].sum()),
            ),
        )
        arrays.update({key + "__" + k: v for k, v in result.items()})
    return summaries, arrays, native_comparison


def calibrate(config):
    """Freeze candidate vocabularies and four acceptance cutoffs using validation.

    Parameters
    ----------
    config : str or pathlib.Path
        Recipe JSON with split CSVs, fitted EEG-to-word predictions, ordered
        evaluation menus and a static English spaCy target model or Exca index.
        Each predicted vector and target vector has 300 components.

    Notes
    -----
    Writes the train-only and supplied split menus, per-condition thresholds
    and validation summaries to calibration.json in the output directory.
    Training window counts determine word selection. Evaluation menu support
    is available at calibration time. Test predictions are opened by evaluate.
    """
    c = read(config)
    out = Path(c["output"])
    rows = read_word_windows(c, "val")
    menus = build_menus(c, rows)
    cutoffs = {}
    summaries, _, comparison = score_menus(c, "val", rows, menus, cutoffs)
    save(
        out / "calibration.json",
        {
            "menus": menus,
            "thresholds": cutoffs,
            "validation_summary": summaries,
            "native_parity": comparison,
        },
    )


def evaluate(config):
    """Evaluate held-out events using the menus and cutoffs saved by calibrate.

    Parameters
    ----------
    config : str or pathlib.Path
        Same JSON recipe used by calibrate. The test predictions contain event
        identity, subject, exact text, y_pred and y_true, with one row per event.
        Set trusted_legacy_predictions only for trusted historic object arrays.

    Notes
    -----
    Writes per-query decisions to query_results.npz and the per-person,
    equal-person and paired menu statistics to summary.json. Queries whose word
    falls outside a menu remain in the denominator for acceptance and yield.
    """
    c = read(config)
    out = Path(c["output"])
    frozen = read(out / "calibration.json")
    rows = read_word_windows(c, "test")
    summaries, arrays, comparison = score_menus(
        c, "test", rows, frozen["menus"], frozen["thresholds"]
    )
    paired = []
    primary = {}
    for arm in ("neural", "train_frequency_prior"):
        left = summaries["train_only__" + arm]["per_person"]
        right = summaries["evaluation_supplied__" + arm]["per_person"]
        differences = []
        for a, b in zip(left, right, strict=True):
            if (a["subject"], a["queries"]) != (b["subject"], b["queries"]):
                raise ValueError("Participant or query support differs between menus")
            difference = b["correct_accepted"] - a["correct_accepted"]
            differences.append(difference)
            paired.append(
                dict(
                    subject=a["subject"],
                    arm=arm,
                    queries=a["queries"],
                    evaluation_supplied_minus_train_only_correct_accepted=difference,
                )
            )
        primary[arm] = float(np.mean(differences))
    np.savez_compressed(out / "query_results.npz", **arrays)
    save(
        out / "summary.json",
        dict(
            participants=len(set(arrays["subject"])),
            queries=len(rows),
            common_present_queries=int(arrays["common_present"].sum()),
            arms=summaries,
            native_parity=comparison,
            paired_participants=paired,
            paired_primary_equal_person=primary,
        ),
    )
