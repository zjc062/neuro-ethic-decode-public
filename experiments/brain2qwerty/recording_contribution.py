"""Farmako released MEG character-score ensemble, length-matched prior and pairing controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from typing import IO


import ast
import csv
import json
import math
import os
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

CONDITIONS = ("published", "aligned", "prior", "permuted")


class _ReleasePrediction(NamedTuple):
    fields: dict[str, str]
    logits: list[list[float]]


class _SentenceMetadata(TypedDict):
    id: str
    subject: str
    release_subject: str
    source_record: str
    n_steps: int
    target: str
    typed: str


@contextmanager
def output_file(path: Path) -> Iterator[IO[str]]:
    """Publish a file after its contents have been written.

    Parameters
    ----------
    path : Path
        Destination. Concurrent writers use independent temporary files.

    Yields
    ------
    IO[str]
        Writable text stream.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: object) -> None:
    """Write a JSON document to a completed output file.

    Parameters
    ----------
    path : Path
        Destination.
    value : object
        JSON-serializable values, with finite floating-point numbers.
    """
    with output_file(path) as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def load_config(path: str | Path) -> dict:
    """Read release inputs, analysis settings and paths relative to the invocation directory."""
    settings = json.loads(Path(path).read_text())
    locations = ("release_dir", "scratch_dir", "output_dir")
    legacy_locations_only = set(settings) == set(locations)
    if legacy_locations_only:
        # Older run configurations only specified working directories.
        default = (
            Path(__file__).resolve().parents[2]
            / "settings/configs/brain2qwerty/recording_contribution.json"
        )
        settings = {**json.loads(default.read_text()), **settings}
    settings["legacy_locations_only"] = legacy_locations_only
    for key in locations:
        settings[key] = Path(settings[key])
    tables = settings["release"]["prediction_tables"]
    paths = [entry["path"] for entry in tables]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError(
            "Provide at least one prediction table, with a distinct path for each"
        )
    weights = [entry["weight"] for entry in tables]
    if (
        any(
            type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
            for weight in weights
        )
        or not math.isfinite(sum(weights))
        or sum(weights) <= 0
    ):
        raise ValueError(
            "Ensemble weights must be finite and nonnegative, with a positive sum"
        )
    alphabet = settings["alphabet"]
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("The alphabet must contain distinct characters in release order")
    return settings


def analysis_protocol(settings: dict) -> dict:
    """Settings that determine the prepared ensemble, its donor map and decoded rows."""
    return {
        key: settings[key]
        for key in (
            "release",
            "alphabet",
            "participant_aliases",
            "pairing_seed",
            "decoder",
            "reference",
        )
    }


def ensure_protocol(
    directory: Path,
    protocol: dict,
    *,
    legacy: dict | None,
    existing: bool,
    write: bool = False,
    filename: str = "recording_settings.json",
) -> None:
    """Check settings before reading results and claim a fresh directory before writing."""
    record = directory / filename
    if not record.exists():
        if existing:
            if protocol == legacy:
                return
            raise ValueError(
                f"{directory} contains results without recorded settings. Use a fresh directory, "
                "or open a known paper archive with its original three-directory config."
            )
        if not write:
            return
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=directory) as pending:
            json.dump(protocol, pending, allow_nan=False, indent=2)
            pending.write("\n")
            pending.flush()
            # Competing shards can see only a complete record, and none can overwrite it.
            try:
                os.link(pending.name, record)
            except FileExistsError:
                pass
    if json.loads(record.read_text()) != protocol:
        raise ValueError(
            f"{directory} was produced with different settings. Use a fresh directory."
        )


def _check_study_directories(settings: dict, *, write: bool = False) -> None:
    protocol = analysis_protocol(settings)
    scratch = settings["scratch_dir"]
    output = settings["output_dir"]
    scratch_exists = (
        (scratch / "ensemble.jsonl").exists()
        or (scratch / "permutation.json").exists()
        or any((scratch / "decode").glob("*/shard-*.jsonl"))
    )
    output_exists = any(
        (output / name).exists()
        for name in ("raw_validation.json", "published_validation.json", "summary.json")
    )
    for directory, saved_settings, existing, filename in (
        (scratch, protocol, scratch_exists, "recording_settings.json"),
        (
            output,
            {**protocol, "bootstrap": settings["bootstrap"]},
            output_exists,
            "recording_result_settings.json",
        ),
    ):
        ensure_protocol(
            directory,
            saved_settings,
            existing=existing,
            write=write,
            filename=filename,
            legacy=saved_settings if settings["legacy_locations_only"] else None,
        )


def _release_source(settings: dict, *, downloading: bool = False) -> None:
    """Bind automatic downloads to their named release; offline data may be pre-staged."""
    release = settings["release"]
    ensure_protocol(
        settings["release_dir"],
        {"repository": release["repository"], "revision": release.get("revision")},
        filename="release_source.json",
        existing=False,
        legacy=None,
        write=downloading,
    )


def acquire(config: str | Path) -> None:
    """Download missing prediction tables and the language model from the configured release."""
    settings = load_config(config)
    release_dir = settings["release_dir"]
    release = settings["release"]
    paths = [entry["path"] for entry in release["prediction_tables"]] + [
        release["language_model"]
    ]
    missing = [name for name in paths if not (release_dir / name).is_file()]
    _release_source(settings, downloading=bool(missing))
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            release["repository"],
            revision=release.get("revision"),
            allow_patterns=missing,
            local_dir=release_dir,
        )
    for name in paths:
        asset = release_dir / name
        if not asset.is_file() or asset.stat().st_size == 0:
            raise ValueError(f"Missing or empty release asset: {asset}")


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Calculate the Levenshtein edit count for two sequences.

    Parameters
    ----------
    a, b : sequence
        Sequences of characters or tokens.

    Returns
    -------
    int
        Minimum insertions, deletions and substitutions.
    """
    left, right = list(a), list(b)
    if len(left) < len(right):
        left, right = right, left
    prev = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        curr = [i]
        for j, other in enumerate(right, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (item != other)))
        prev = curr
    return prev[-1]


def errors(target: str, prediction: str) -> dict[str, float]:
    """Measure sentence-level character and word errors.

    Parameters
    ----------
    target, prediction : str
        Intended release text and decoded text. Words are whitespace-delimited.

    Returns
    -------
    dict of str to float
        CER and WER as edit counts divided by target lengths in the respective
        units (minimum denominator one).
    """
    return {
        "CER": edit_distance(target, prediction) / max(len(target), 1),
        "WER": edit_distance(target.split(), prediction.split())
        / max(len(target.split()), 1),
    }


def record_key(uid: str) -> str:
    """Extract the source recording from a released sentence identifier.

    Parameters
    ----------
    uid : str
        Sentence_UID with recording suffix after the first underscore.

    Returns
    -------
    str
        Source recording label.
    """
    parts = uid.split("_", 1)
    if len(parts) != 2 or not parts[1]:
        raise ValueError(f"Cannot derive source record from Sentence_UID {uid!r}")
    return parts[1]


def permutation_map(metadata: Sequence[Mapping], seed: int) -> tuple[dict, list]:
    """Pair sentences within participant, source recording and exact sequence length.

    Parameters
    ----------
    metadata : sequence of dict
        Each sentence supplies id, subject, source_record and emission-step count
        n_steps.
    seed : int
        Seed for within-stratum shuffle before cyclic reassignment.

    Returns
    -------
    tuple of dict and list
        Nonself donor identifier per sentence (None for singleton strata), and
        stratum sizes.
    """
    strata = defaultdict(list)
    for row in metadata:
        key = (row["subject"], row["source_record"], row["n_steps"])
        strata[key].append(row["id"])
    rng = random.Random(seed)
    donors: dict[str, str | None] = {}
    counts = []
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        if len(ids) == 1:
            donors[ids[0]] = None
        else:
            for i, uid in enumerate(ids):
                donors[uid] = ids[(i + 1) % len(ids)]
        counts.append(
            {
                "subject": key[0],
                "source_record": key[1],
                "n_steps": key[2],
                "size": len(ids),
            }
        )
    return donors, counts


def subject_summary(rows: Iterable[dict], metric: str = "CER") -> dict:
    """Average a sentence-level metric within and then across participants.

    Parameters
    ----------
    rows : iterable of dict
        Rows from one condition and support, each containing a canonical subject.
    metric : str
        CER or WER, expressed as fractions.

    Returns
    -------
    dict
        Equal-participant mean, per-subject means, and sentence and participant
        counts.
    """
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(float(row[metric]))
    per = {
        subject: sum(values) / len(values) for subject, values in sorted(grouped.items())
    }
    return {
        "mean": sum(per.values()) / len(per) if per else None,
        "subjects": len(per),
        "rows": sum(map(len, grouped.values())),
        "per_subject": per,
    }


def condition_emissions(condition: str, row: dict, indexed: dict) -> list[list[float]]:
    """Select the character emissions for one decoder condition.

    Parameters
    ----------
    condition : str
        published and aligned use the sentence scores; prior uses zeros; permuted
        uses a matched donor.
    row : dict
        Recipient sentence metadata and logits.
    indexed : dict
        Original ensemble rows keyed by unique sentence ID.

    Returns
    -------
    list of list of float
        Logits with shape (n_steps, alphabet_size), preserving the recipient's output
        length.
    """
    if condition == "prior":
        return [[0.0] * len(step) for step in row["logits"]]
    if condition == "permuted":
        if row["donor_id"] is None:
            raise ValueError("Singleton cannot enter the permutation condition")
        donor = indexed[row["donor_id"]]
        if (
            donor["id"] == row["id"]
            or donor["subject"] != row["subject"]
            or donor["source_record"] != row["source_record"]
            or donor["n_steps"] != row["n_steps"]
        ):
            raise ValueError("Invalid frozen same-record derangement")
        return donor["logits"]
    return row["logits"]


def validate_result_row(row: dict, source: dict, condition: str) -> None:
    """Check that a saved prediction refers to the expected sentence.

    Parameters
    ----------
    row : dict
        Decoded prediction with stored metrics.
    source : dict
        Corresponding ensemble row.
    condition : str
        Requested decoding condition, which determines expected donor identity.
    """
    expected = {
        "target": source["target"],
        "subject": source["subject"],
        "source_record": source["source_record"],
        "n_steps": source["n_steps"],
        "matched": source["donor_id"] is not None,
        "donor_id": source["donor_id"] if condition == "permuted" else None,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"Stored decode row {source['id']} inconsistent in {key}")
    for key, value in errors(row["target"], row["prediction"]).items():
        if not math.isclose(row[key], value, rel_tol=0, abs_tol=1e-15):
            raise ValueError("Stored metric inconsistent with prediction")


def prepare_ensemble(config: str) -> None:
    """Combine the configured release prediction tables and assign matched donors.

    Parameters
    ----------
    config : str or Path
        Experiment JSON containing the release predictions, participant aliases,
        expected cohort and reported error rates.
    """
    settings = load_config(config)
    _check_study_directories(settings)
    _release_source(settings)
    release, scratch, output = (
        settings[k] for k in ("release_dir", "scratch_dir", "output_dir")
    )
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    loaded = {}
    metadata: list[_SentenceMetadata] = []
    csv.field_size_limit(10_000_000)
    tables = settings["release"]["prediction_tables"]
    alphabet = settings["alphabet"]
    reference = settings["reference"]
    aliases = settings["participant_aliases"]
    for table in tables:
        label = table["path"]
        with (release / label).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != reference["sentences"]:
            raise ValueError(
                f"{label}: expected {reference['sentences']} rows, got {len(rows)}"
            )
        keyed = {}
        for row in rows:
            uid = row["Sentence_UID"]
            if uid in keyed:
                raise ValueError(f"{label}: duplicate Sentence_UID {uid}")
            values = ast.literal_eval(row["Logits"])
            if not isinstance(values, list) or not values:
                raise ValueError(f"{label}/{uid}: empty or malformed logits")
            for step in values:
                if (
                    not isinstance(step, list)
                    or len(step) != len(alphabet)
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (float, int))
                        or not math.isfinite(v)
                        for v in step
                    )
                ):
                    raise ValueError(
                        f"{label}/{uid}: malformed or nonfinite logits for the configured alphabet"
                    )
            keyed[uid] = _ReleasePrediction(row, values)
        loaded[label] = keyed
    labels = [table["path"] for table in tables]
    anchor = loaded[labels[0]]
    ids = sorted(anchor)
    for label, keyed in loaded.items():
        if sorted(keyed) != ids:
            raise ValueError(f"{label}: row identity set mismatch")
        subjects = {r.fields["Subject"] for r in keyed.values()}
        if (
            len({aliases.get(subject, subject) for subject in subjects})
            != reference["participants"]
        ):
            raise ValueError(
                f"{label}: expected {reference['participants']} canonical subjects"
            )
        for uid in ids:
            base, entry = anchor[uid], keyed[uid]
            for field in ("Subject", "True Sentences", "Typed Sentences"):
                if entry.fields[field] != base.fields[field]:
                    raise ValueError(f"{label}/{uid}: mismatch in {field}")
            if len(entry.logits) != len(base.logits):
                raise ValueError(f"{label}/{uid}: step-count mismatch")
    for uid in ids:
        entry = anchor[uid]
        metadata.append(
            {
                "id": uid,
                "subject": aliases.get(entry.fields["Subject"], entry.fields["Subject"]),
                "release_subject": entry.fields["Subject"],
                "source_record": record_key(uid),
                "n_steps": len(entry.logits),
                "target": entry.fields["True Sentences"],
                "typed": entry.fields["Typed Sentences"],
            }
        )

    donors, strata = permutation_map(metadata, settings["pairing_seed"])
    total = sum(table["weight"] for table in tables)
    weights = [table["weight"] / total for table in tables]
    ensemble = []
    for sentence in metadata:
        uid = sentence["id"]
        tensors = [loaded[label][uid].logits for label in labels]
        logits = [
            [
                sum(w * tensor[t][c] for w, tensor in zip(weights, tensors))
                for c in range(len(alphabet))
            ]
            for t in range(sentence["n_steps"])
        ]
        prediction = "".join(
            alphabet[max(range(len(alphabet)), key=step.__getitem__)] for step in logits
        )
        ensemble.append(
            {
                **sentence,
                "logits": logits,
                "donor_id": donors[uid],
                "raw_prediction": prediction,
                **errors(sentence["target"], prediction),
            }
        )
    metric = subject_summary(ensemble)
    if not math.isclose(metric["mean"], reference["raw_cer"], abs_tol=1e-12, rel_tol=0):
        raise ValueError(
            f"Frozen raw CER mismatch: {metric['mean']} vs {reference['raw_cer']}"
        )
    matched = [r for r in ensemble if r["donor_id"] is not None]
    if (
        len(matched) != reference["matched_sentences"]
        or len({r["subject"] for r in matched}) != reference["matched_participants"]
    ):
        raise ValueError(
            "Matched sentence or participant count differs from the study reference"
        )
    _check_study_directories(settings, write=True)
    atomic_json(scratch / "permutation.json", {"donors": donors, "strata": strata})
    path = scratch / "ensemble.jsonl"
    with output_file(path) as stream:
        for row in ensemble:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    atomic_json(
        output / "raw_validation.json",
        {
            "raw_CER": metric,
            "raw_WER": subject_summary(ensemble, "WER"),
            "matched_rows": len(matched),
            "unmatched_rows": len(ensemble) - len(matched),
            "matched_raw_CER": subject_summary(matched),
        },
    )


def load_ensemble(settings: dict) -> list[dict]:
    """Read the prepared sentence ensemble.

    Parameters
    ----------
    settings : dict
        Directory paths returned by load_config.

    Returns
    -------
    list of dict
        Sentence-ordered records including logits shaped (n_steps, alphabet_size), intended
        text and optional matched donor ID.
    """
    _check_study_directories(settings)
    with (settings["scratch_dir"] / "ensemble.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def build_decoder(settings: dict, condition: str, lm_weight: float | None = None):
    """Build the released beam search using the configured model, alphabet and weights."""
    from .ensemble_decoder import BeamDecoder

    _release_source(settings)
    options = settings["decoder"]
    alphabet = settings["alphabet"]
    max_labels = (
        options["published_max_labels"] if condition == "published" else len(alphabet)
    )
    return BeamDecoder(
        settings["release_dir"] / settings["release"]["language_model"],
        alphabet=alphabet,
        excluded_characters=options["excluded_characters"],
        lm_space_token=options["lm_space_token"],
        beam_size=options["beam_size"],
        max_labels=max_labels,
        lm_weight=options["lm_weight"] if lm_weight is None else lm_weight,
        space_bias=options["space_bias"],
        repeat_penalty=options["repeat_penalty"],
        acoustic_weight=options["acoustic_weight"],
        logit_temperature=options["logit_temperature"],
    )


def read_predictions(settings: dict, arm: str, indexed: dict) -> dict:
    """Read completed condition shards and join them to original sentences.

    Parameters
    ----------
    settings : dict
        Directory paths returned by load_config.
    arm : str
        Decoded condition directory name.
    indexed : dict
        Original ensemble rows keyed by sentence ID.

    Returns
    -------
    dict
        Decoded rows with sentence IDs as keys; duplicates are rejected.
    """
    records = {}
    for path in sorted((settings["scratch_dir"] / "decode" / arm).glob("shard-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                uid = row["id"]
                if uid in records or uid not in indexed or row["condition"] != arm:
                    raise ValueError(f"Inconsistent or duplicate {arm} row {uid}")
                validate_result_row(row, indexed[uid], arm)
                records[uid] = row
    return records


def decode_sentences(
    config: str | Path,
    condition: str,
    shard_index: int = 0,
    num_shards: int = 1,
) -> None:
    """Decode one deterministic shard of the released sentences.

    Parameters
    ----------
    config : str or Path
        Experiment JSON. Output shards are written in decode/<condition>/.
    condition : str
        One of published, aligned, prior or permuted. The permuted condition
        includes sentences with a donor; the other conditions use the full release.
    shard_index, num_shards : int
        Zero-based shard and total shard count. Sentence positions are selected
        by stride.
    """
    shard_index, num_shards = int(shard_index), int(num_shards)
    if condition not in CONDITIONS or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid condition or shard index")
    settings = load_config(config)
    rows = load_ensemble(settings)
    indexed = {row["id"]: row for row in rows}
    directory = settings["scratch_dir"] / "decode" / condition
    suffix = f"-of-{num_shards:03d}.jsonl"
    if any(not path.name.endswith(suffix) for path in directory.glob("shard-*.jsonl")):
        raise ValueError("Use the same shard count for all shards of this condition")
    gate = settings["output_dir"] / "published_validation.json"
    if (
        condition != "published"
        and not json.loads(gate.read_text())["published_reproduction_passed"]
    ):
        raise ValueError("The released CER and WER were not reproduced")
    prior_by_length: dict[int, str] = {}
    aligned = (
        read_predictions(settings, "aligned", indexed) if condition == "permuted" else {}
    )
    decoder = None
    path = directory / f"shard-{shard_index:03d}{suffix}"
    _check_study_directories(settings, write=True)
    with output_file(path) as stream:
        for row in rows[shard_index::num_shards]:
            donor = row["donor_id"]
            if condition == "permuted" and donor is None:
                continue
            emissions = condition_emissions(condition, row, indexed)
            if condition == "prior" and row["n_steps"] in prior_by_length:
                prediction = prior_by_length[row["n_steps"]]
            elif condition == "permuted" and donor in aligned:
                prediction = aligned[donor]["prediction"]
            else:
                if decoder is None:
                    decoder = build_decoder(settings, condition)
                prediction = decoder.decode(emissions)
            if condition == "prior":
                prior_by_length[row["n_steps"]] = prediction
            result = {
                key: row[key]
                for key in ("id", "subject", "source_record", "n_steps", "target")
            }
            result.update(
                condition=condition,
                matched=donor is not None,
                donor_id=donor if condition == "permuted" else None,
                prediction=prediction,
                **errors(row["target"], prediction),
            )
            stream.write(json.dumps(result, allow_nan=False) + "\n")


def paired_effect(
    left: dict, right: dict, ids: set[str], metric: str, bootstrap: dict
) -> dict:
    """Estimate an equal-participant paired difference and its bootstrap interval.

    Parameters
    ----------
    left, right : dict
        Condition results indexed by original sentence ID.
    ids : set of str
        Matched primary sentence IDs in both conditions.
    metric : str
        CER or WER as a fraction.
    bootstrap : dict
        Random seed and number of participant resamples.

    Returns
    -------
    dict
        Left minus right in error-rate units. The 95% percentile interval
        uses the configured participant resamples, conditional on the donor map.
    """
    if not ids:
        return {"rows": 0, "subjects": 0, "mean_difference": None, "ci95": None}
    differences = defaultdict(list)
    for uid in sorted(ids):
        if left[uid]["subject"] != right[uid]["subject"]:
            raise ValueError("Paired subject mismatch")
        differences[left[uid]["subject"]].append(left[uid][metric] - right[uid][metric])
    means = {k: sum(v) / len(v) for k, v in sorted(differences.items())}
    values = list(means.values())
    rng = random.Random(bootstrap["seed"])
    samples = sorted(
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(bootstrap["replicates"])
    )
    return {
        "rows": len(ids),
        "subjects": len(values),
        "per_subject": means,
        "mean_difference": sum(values) / len(values),
        "ci95": [
            samples[int(0.025 * (len(samples) - 1))],
            samples[int(0.975 * (len(samples) - 1))],
        ],
        "uncertainty": "paired canonical-subject percentile bootstrap; excludes donor-map uncertainty",
    }


def aggregate_scores(config: str | Path, condition: str | None = None) -> None:
    """Calculate published and matched participant-level error metrics.

    Parameters
    ----------
    config : str or Path
        Experiment JSON naming the complete decode journals.
    condition : str, optional
        Use published to check the release reference. The default aggregates all
        four conditions, with primary contrasts on the matched sentences.
    """
    if condition not in ("published", None):
        raise ValueError("Choose published or aggregate all conditions")
    settings = load_config(config)
    rows = load_ensemble(settings)
    indexed = {row["id"]: row for row in rows}
    matched = {r["id"] for r in rows if r["donor_id"] is not None}
    arms = ("published",) if condition == "published" else CONDITIONS
    results = {}
    coverage = {}
    for arm in arms:
        found = read_predictions(settings, arm, indexed)
        expected = matched if arm == "permuted" else set(indexed)
        if set(found) != expected:
            raise ValueError(
                f"{arm} has {len(found)} rows, expected {len(expected)} with matching IDs"
            )
        results[arm] = found
        coverage[arm] = {
            "completed": len(found),
            "expected": len(expected),
            "complete": True,
            "missing_ids": [],
        }
    published = {
        m: subject_summary(results["published"].values(), m) for m in ("CER", "WER")
    }
    if not all(
        math.isclose(published[m]["mean"], expected, rel_tol=0, abs_tol=1e-12)
        for m, expected in (
            ("CER", settings["reference"]["published_cer"]),
            ("WER", settings["reference"]["published_wer"]),
        )
    ):
        raise ValueError("Decoding differs from the published Farmako reference")
    _check_study_directories(settings, write=True)
    if condition == "published":
        atomic_json(
            settings["output_dir"] / "published_validation.json",
            {
                "published_reproduction_passed": True,
                "metrics": published,
                "coverage": coverage["published"],
            },
        )
        return
    primary = {
        arm: {
            metric: subject_summary(
                [results[arm][uid] for uid in sorted(matched)], metric
            )
            for metric in ("CER", "WER")
        }
        for arm in ("aligned", "prior", "permuted")
    }
    effects = {
        f"{left}_minus_{right}": {
            m: paired_effect(
                results[left], results[right], matched, m, settings["bootstrap"]
            )
            for m in ("CER", "WER")
        }
        for left, right in (
            ("aligned", "prior"),
            ("aligned", "permuted"),
            ("permuted", "prior"),
        )
    }
    secondary = {
        a: {m: subject_summary(results[a].values(), m) for m in ("CER", "WER")}
        for a in ("aligned", "prior")
    }
    summary = {
        "status": "complete",
        "coverage": coverage,
        "published_reproduction_passed": True,
        "published_metrics": published,
        "primary_matched": primary,
        "primary_expected_rows": len(matched),
        "primary_observed_rows": len(matched),
        "unmatched_rows_excluded_from_primary": len(rows) - len(matched),
        "unmatched_ids": sorted(set(indexed) - matched),
        "paired_effects": effects,
        "full_support_secondary": secondary,
    }
    atomic_json(settings["output_dir"] / "summary.json", summary)
