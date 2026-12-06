"""Match two presentations of one image to two exemplars of the same concept."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from ...artifact_paths import existing_path
from ...image_core import trials_path

ARMS = ("repeat_a", "unique_ab")
FIELDS = (
    "query_id",
    "epoch_row",
    "subject",
    "session",
    "stimulus_id",
    "concept",
    "image_key",
    "image_row",
    "onset_sample",
    "source",
    "repeat_index",
    "partition",
    "split",
    "fit_eligible",
)


def _order(kind, *ids):
    # The original salt and serialization fix the published assignment among legal ties.
    payload = json.dumps(["repeat_unique_training_v1", kind, *ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).digest()


def matched_trials_path(directory):
    """Locate the matched training rows for each participant and condition."""
    return existing_path(directory / "matched_trials.json", "metadata_manifest.json")


def _matched_trials(a_rows, b_rows):
    choices = []
    for a1 in a_rows:
        for a2 in a_rows:
            if a1["query_id"] == a2["query_id"]:
                continue
            for b in b_rows:
                if a2["session"] == b["session"]:
                    ids = (a1["query_id"], a2["query_id"], b["query_id"])
                    choices.append((_order("triplet", *ids), ids, (a1, a2, b)))
    return min(choices, key=lambda item: item[:2])[2] if choices else None


def _pool(path, person):
    images = defaultdict(list)
    seen_trials = set()
    seen_onsets = set()
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["subject"] != str(person) or record["query_id"] in seen_trials:
                raise ValueError(f"Inconsistent participant or trial identity in {path}")
            seen_trials.add(record["query_id"])
            if record["fit_eligible"] != "True":
                continue
            if (record["split"], record["partition"]) != ("train", "fit"):
                raise ValueError("Only purged FIT trials can enter training")
            onset = (record["source"], record["onset_sample"])
            if onset in seen_onsets:
                raise ValueError(f"Duplicate eligible EEG onset in {path}")
            seen_onsets.add(onset)
            images[record["stimulus_id"]].append({k: record[k] for k in FIELDS})
    return images


def prepare(config):
    """Match shared image pairs and personal trial triplets from purged FIT metadata.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON specifying participants, the prepared trial CSV directory and output root.

    Returns
    -------
    dict
        Number of participants and concepts with a feasible ordered A/B pair.
        ``matched_trials.json`` lists each participant's selected trials for each
        training condition. ``pair_feasibility.json`` records which image pairs
        satisfied the matching rules.
    """
    settings = json.loads(Path(config).read_text())
    people = settings["people"]
    if not people or len(set(people)) != len(people):
        raise ValueError("Expected distinct participants")
    root = Path(settings["prepared"])
    pools = {p: _pool(trials_path(root / f"sub-{p:02d}"), p) for p in people}
    common = set.intersection(
        *[{k for k, rows in pool.items() if len(rows) >= 2} for pool in pools.values()]
    )
    concepts = defaultdict(list)
    for image in sorted(common):
        names = {r["concept"] for p in people for r in pools[p][image]}
        if len(names) != 1:
            raise ValueError(f"Conflicting concept for {image}")
        concepts[names.pop()].append(image)

    arms = {str(p): {arm: {"rows": []} for arm in ARMS} for p in people}
    audit = {}
    for concept, images in sorted(concepts.items()):
        if len(images) < 2:
            continue
        feasible = []
        failures = []
        for a in images:
            for b in images:
                if a == b:
                    continue
                trials = {p: _matched_trials(pools[p][a], pools[p][b]) for p in people}
                missing = [p for p in people if trials[p] is None]
                failures.append(
                    {"image_a": a, "image_b": b, "infeasible_people": missing}
                )
                if not missing:
                    feasible.append((_order("image_pair", concept, a, b), a, b, trials))
        audit[concept] = failures
        if feasible:
            _, _, _, selected = min(feasible, key=lambda item: item[:3])
            for p, (a1, a2, b) in selected.items():
                arms[str(p)]["repeat_a"]["rows"].extend([a1, a2])
                arms[str(p)]["unique_ab"]["rows"].extend([a1, b])
    if not arms[str(people[0])]["repeat_a"]["rows"]:
        raise ValueError(
            "No image pair satisfied the required matching across participants"
        )

    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    report = {"person_arms": arms, "frozen_people": people}
    for path, value in (
        (output / "pair_feasibility.json", audit),
        (matched_trials_path(output), report),
    ):
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"The existing match in {path} is for different inputs")
        else:
            with path.open("x") as stream:
                json.dump(value, stream, separators=(",", ":"))
    return {
        "people": len(people),
        "matched_concepts": len(arms[str(people[0])]["repeat_a"]["rows"]) // 2,
    }
