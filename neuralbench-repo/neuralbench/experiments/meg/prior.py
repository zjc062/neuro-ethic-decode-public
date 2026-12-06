"""Farmako released MEG character-score ensemble, length-matched prior and pairing controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from typing import IO


import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

RELEASE_REPO = "farmakohealth/brain2qwerty-v1-beta"
REVISION = "9828e623fcefe438aa853577984a8370a9b6b630"
INPUTS = {
    "gate005": ("gate005_full_test.csv", 0.675),
    "late": ("late_soup_test.csv", 0.10),
    "seed101": ("seed101_e10_test.csv", 0.10),
    "seed202": ("seed202_e26_test.csv", 0.10),
    "l2e6": ("l2reg_seed404_e6_test.csv", 0.025),
}
CHARS = [
    "s",
    "o",
    "t",
    "e",
    "n",
    "c",
    "i",
    "a",
    " ",
    "d",
    "l",
    "r",
    "b",
    "@",
    "z",
    "v",
    "f",
    "m",
    "u",
    "h",
    "p",
    "g",
    "q",
    "w",
    "x",
    "y",
    "j",
    "k",
    "9",
]
ALIASES = {"S18": "S1", "S14": "S4", "S10": "S5", "S21": "S5"}
EXPECTED_RAW_CER = 0.3433872549613909
EXPECTED_PUBLISHED_CER = 0.29096357106460957
EXPECTED_PUBLISHED_WER = 0.560563820633256
LM_PATH = "lm/eswiki_9gram_chars.rescue.bin"
DECODER_PATH = "scripts/ensemble_decode_grid.py"
RELEASE_SHA256 = {
    "scripts/ensemble_decode_grid.py": "fe390eb87f815b89b7ce181a74fe669b8d34a5918f984a02de9f7e6ca0acd4df",
    "inputs/verified-main-gate/gate005_full_test.csv": "55bda6e7964d13dc3464c2808cb1f6e792d20c8667a6e430cbab6942d9fdd68f",
    "inputs/verified-main-gate/late_soup_test.csv": "6a989e047840f26f4f3b99790b3f3eeef389bc2c8d5fe1e48a56b4c125363e77",
    "inputs/verified-main-gate/seed101_e10_test.csv": "b3670278d7e41f31eac827efd09214a77083701ab7cceff4bdaf5e1098dc7794",
    "inputs/verified-main-gate/seed202_e26_test.csv": "d2fda6fffb8f533fcc6ea60e75afa9a468b0fc290cd67eebf37153fced6c5b3a",
    "inputs/verified-main-gate/l2reg_seed404_e6_test.csv": "9a9a8ee9f93fe2e9888d6fa3603fbfbd0544e2e85e180d9772a7a02eae230108",
    "lm/eswiki_9gram_chars.rescue.bin": "bdfd2bdb25da63d7b2b762cc3773c7582771cdb232045c39a24051b260a4950a",
}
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


def load_config(path: str | Path) -> dict[str, Path]:
    """Read the locations of data, working arrays and analysis outputs.

    Parameters
    ----------
    path : str or Path
        Path to the experiment JSON, relative to the invocation directory.

    Returns
    -------
    dict of str to Path
        Release, working and output directories; paths are interpreted relative
        to the invocation directory.
    """
    config = json.loads(Path(path).read_text())
    return {
        key: Path(config[key]) for key in ("release_dir", "scratch_dir", "output_dir")
    }


@lru_cache(maxsize=16)
def _file_sha256(path: Path, identity: tuple[int, ...]) -> str:
    # Include file identity in the cache key so consecutive shards share one scan
    # of the unchanged 6.18 GB language model.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_asset(release: Path, name: str) -> None:
    path = (release / name).resolve()
    stat = path.stat()
    identity = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    if _file_sha256(path, identity) != RELEASE_SHA256[name]:
        raise ValueError(f"{name} differs from Farmako revision {REVISION}")


def acquire(config: str | Path) -> None:
    """Acquire the released prediction tables, beam decoder and Spanish language model.

    Parameters
    ----------
    config : str or Path
        Experiment JSON. Existing release files are reused; missing assets are
        obtained from the pinned Farmako release.
    """
    release = load_config(config)["release_dir"]
    paths = [f"inputs/verified-main-gate/{filename}" for filename, _ in INPUTS.values()]
    paths += [DECODER_PATH, LM_PATH]
    missing = [name for name in paths if not (release / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            RELEASE_REPO, revision=REVISION, allow_patterns=missing, local_dir=release
        )
    for name in paths:
        _verify_asset(release, name)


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


def canonical_subject(subject: str) -> str:
    """Apply the release's participant aliases.

    Parameters
    ----------
    subject : str
        Participant identifier in the prediction tables.

    Returns
    -------
    str
        Canonical participant identifier used for matching and equal-participant
        averaging.
    """
    return ALIASES.get(subject, subject)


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


def permutation_map(metadata: Sequence[Mapping], seed: int = 33) -> tuple[dict, list]:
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
        Logits with shape (n_steps, 29), preserving the recipient's output
        length.
    """
    if condition == "prior":
        return [[0.0] * 29 for _ in range(row["n_steps"])]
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
    """Combine the five release prediction tables and assign matched donors.

    Parameters
    ----------
    config : str or Path
        Experiment JSON. The released test split has 521 sentences from 19
        canonical participants. Writes work/ensemble.jsonl with logits shaped
        (sentence steps, 29).
    """
    settings = load_config(config)
    release, scratch, output = (
        settings[k] for k in ("release_dir", "scratch_dir", "output_dir")
    )
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    loaded = {}
    metadata: list[_SentenceMetadata] = []
    csv.field_size_limit(10_000_000)
    for label, (filename, _) in INPUTS.items():
        relative = f"inputs/verified-main-gate/{filename}"
        _verify_asset(release, relative)
        with (release / relative).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 521:
            raise ValueError(f"{label}: expected 521 rows, got {len(rows)}")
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
                    or len(step) != 29
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (float, int))
                        or not math.isfinite(v)
                        for v in step
                    )
                ):
                    raise ValueError(
                        f"{label}/{uid}: malformed/nonfinite 29-class logits"
                    )
            keyed[uid] = _ReleasePrediction(row, values)
        loaded[label] = keyed
    labels = list(INPUTS)
    anchor = loaded[labels[0]]
    ids = sorted(anchor)
    for label, keyed in loaded.items():
        if sorted(keyed) != ids:
            raise ValueError(f"{label}: row identity set mismatch")
        if len({canonical_subject(r.fields["Subject"]) for r in keyed.values()}) != 19:
            raise ValueError(f"{label}: expected 19 canonical subjects")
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
                "subject": canonical_subject(entry.fields["Subject"]),
                "release_subject": entry.fields["Subject"],
                "source_record": record_key(uid),
                "n_steps": len(entry.logits),
                "target": entry.fields["True Sentences"],
                "typed": entry.fields["Typed Sentences"],
            }
        )

    donors, strata = permutation_map(metadata)
    atomic_json(scratch / "permutation.json", {"donors": donors, "strata": strata})
    total = sum(v[1] for v in INPUTS.values())
    weights = [INPUTS[label][1] / total for label in labels]
    ensemble = []
    for sentence in metadata:
        uid = sentence["id"]
        tensors = [loaded[label][uid].logits for label in labels]
        logits = [
            [
                sum(w * tensor[t][c] for w, tensor in zip(weights, tensors))
                for c in range(29)
            ]
            for t in range(sentence["n_steps"])
        ]
        prediction = "".join(
            CHARS[max(range(29), key=step.__getitem__)] for step in logits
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
    if not math.isclose(metric["mean"], EXPECTED_RAW_CER, abs_tol=1e-12, rel_tol=0):
        raise ValueError(
            f"Frozen raw CER mismatch: {metric['mean']} vs {EXPECTED_RAW_CER}"
        )
    path = scratch / "ensemble.jsonl"
    with output_file(path) as stream:
        for row in ensemble:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    matched = [r for r in ensemble if r["donor_id"] is not None]
    if len(matched) != 190 or len({r["subject"] for r in matched}) != 19:
        raise ValueError(
            "Metadata audit mismatch: expected 190 matched rows from all 19 subjects"
        )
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
        Sentence-ordered records including logits shaped (n_steps, 29), intended
        text and optional matched donor ID.
    """
    with (settings["scratch_dir"] / "ensemble.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def build_decoder(release: Path, condition: str, lm_weight: float = 2.05):
    """Construct the pinned Farmako beam decoder and nine-gram KenLM model.

    Parameters
    ----------
    release : Path
        Directory containing the upstream decoder script and language model;
        KenLM 0.3.0 must support order 9 (original build MAX_ORDER=10).
    condition : str
        published proposes ten labels; controlled conditions propose all 29
        before the upstream digit exclusion.
    lm_weight : float
        Language-model score weight. The original audit uses 2.05.

    Returns
    -------
    BeamDecoder
        Upstream decoder with fixed beam size 200 and repeat penalty -0.05.
    """
    _verify_asset(release, DECODER_PATH)
    _verify_asset(release, LM_PATH)
    spec = importlib.util.spec_from_file_location(
        "farmako_decoder", release / DECODER_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load release decoder from {release / DECODER_PATH}")
    decoder_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder_module)
    if decoder_module.CHAR_INDEX != dict(enumerate(CHARS)):
        raise ValueError("Decoder vocabulary differs from the released ensemble")
    model = decoder_module.kenlm.Model(str(release / LM_PATH))
    return decoder_module.BeamDecoder(
        model,
        beam_size=200,
        max_labels=10 if condition == "published" else 29,
        lm_weight=lm_weight,
        space_bias=0.0,
        repeat_penalty=-0.05,
        acoustic_weight=1.0,
        logit_temperature=1.0,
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
        published, aligned, prior or permuted. Permuted includes only the 190
        sentences with a donor; the other arms retain all 521.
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
                    decoder = build_decoder(settings["release_dir"], condition)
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


def paired_effect(left: dict, right: dict, ids: set[str], metric: str) -> dict:
    """Estimate an equal-participant paired difference and its bootstrap interval.

    Parameters
    ----------
    left, right : dict
        Condition results indexed by original sentence ID.
    ids : set of str
        Matched primary sentence IDs in both conditions.
    metric : str
        CER or WER as a fraction.

    Returns
    -------
    dict
        Left minus right in error-rate units. The 95% percentile interval
        resamples participants 10,000 times, conditional on the donor map.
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
    rng = random.Random(33001)
    samples = sorted(
        sum(rng.choice(values) for _ in values) / len(values) for _ in range(10000)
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
        Use published to check the 521-sentence release reference. The default
        aggregates all four conditions, with primary contrasts on the 190 matched
        sentences.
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
            ("CER", EXPECTED_PUBLISHED_CER),
            ("WER", EXPECTED_PUBLISHED_WER),
        )
    ):
        raise ValueError("Decoding differs from the published Farmako reference")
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
            m: paired_effect(results[left], results[right], matched, m)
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
