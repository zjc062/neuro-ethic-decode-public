"""Match two presentations of one image to two exemplars of the same concept."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from ...artifact_paths import existing_path
from .. import published_selection_key, trials_path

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


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "settings/configs/things_eeg2/repeated_or_distinct_images.json"
)


def study_settings(config):
    """Fill settings introduced after the original paired fits were saved."""
    defaults = json.loads(DEFAULT_CONFIG.read_text())
    settings = json.loads(Path(config).read_text())
    for key in ("trial_order_seed", "optimizer"):
        settings.setdefault(key, defaults[key])
    return settings


def fit_settings_match(path, settings):
    """Accept the published trial table when reading an older paired fit."""
    saved = study_settings(path)
    published = json.loads(DEFAULT_CONFIG.read_text())["training_trials"]
    if "training_trials" not in saved and settings.get("training_trials") == published:
        saved["training_trials"] = published
    return saved == settings


def matched_trials_path(directory):
    """Locate the matched training rows for each participant and condition."""
    return existing_path(directory / "matched_trials.json", "metadata_manifest.json")


def _published_trials(path, people):
    selected = defaultdict(dict)
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            person = int(row["participant"])
            if person not in people:
                continue
            concept = row["concept"]
            if person in selected[concept]:
                raise ValueError(
                    f"Duplicate trial triplet for {concept}, participant {person}"
                )
            selected[concept][person] = (
                row["image_a_first_trial"],
                row["image_a_second_trial"],
                row["image_b_trial"],
            )
    return selected


def _select_triplets(pools, feasible, concept, seed):
    """Apply the published tie-breaking rule to a custom pool of eligible trials."""

    def order(kind, *ids):
        value = json.dumps([seed, kind, *ids], separators=(",", ":"))
        return published_selection_key(value)

    a, b = min(feasible, key=lambda pair: (order("image_pair", concept, *pair), pair))
    assignments = {}
    for p in pools:
        triplets = (
            (first["query_id"], second["query_id"], other["query_id"])
            for first in pools[p][a]
            for second in pools[p][a]
            for other in pools[p][b]
            if first is not second and second["session"] == other["session"]
        )
        assignments[p] = min(triplets, key=lambda ids: (order("triplet", *ids), ids))
    return assignments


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
    settings = study_settings(config)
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

    selected = (
        _published_trials(settings["training_trials"], people)
        if settings.get("training_trials")
        else None
    )
    arms = {str(p): {arm: {"rows": []} for arm in ARMS} for p in people}
    audit = {}
    for concept, images in sorted(concepts.items()):
        if len(images) < 2:
            continue
        # Valid A/B pairs need two different presentations of A and a
        # presentation of B from the same session as the second A.
        sessions = {
            p: {i: {r["session"] for r in pools[p][i]} for i in images} for p in people
        }
        failures = []
        feasible = set()
        for a in images:
            for b in images:
                if a == b:
                    continue
                missing = [p for p in people if sessions[p][a].isdisjoint(sessions[p][b])]
                failures.append(
                    {"image_a": a, "image_b": b, "infeasible_people": missing}
                )
                if not missing:
                    feasible.add((a, b))
        audit[concept] = failures
        if not feasible:
            continue
        if selected is None:
            assignments = _select_triplets(
                pools, feasible, concept, settings["trial_order_seed"]
            )
        else:
            assignments = selected.pop(concept, {})
        if set(assignments) != set(people):
            raise ValueError(f"Missing participant trial triplets for {concept}")
        pairs = set()
        for p in people:
            rows = {r["query_id"]: r for image in images for r in pools[p][image]}
            ids = assignments[p]
            if len(set(ids)) != 3 or not all(q in rows for q in ids):
                raise ValueError(
                    f"Invalid FIT trial selection for {concept}, participant {p}"
                )
            a1, a2, b = (rows[q] for q in ids)
            pair = (a1["stimulus_id"], b["stimulus_id"])
            if (
                a2["stimulus_id"] != pair[0]
                or pair not in feasible
                or a2["session"] != b["session"]
            ):
                raise ValueError(
                    f"Trial triplet violates matching rules for {concept}, participant {p}"
                )
            pairs.add(pair)
            arms[str(p)]["repeat_a"]["rows"].extend([a1, a2])
            arms[str(p)]["unique_ab"]["rows"].extend([a1, b])
        if len(pairs) != 1:
            raise ValueError(f"Image pair differs across participants for {concept}")
    if selected:
        raise ValueError(
            "Trial selections include concepts outside the shared training pool"
        )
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
            saved = json.loads(path.read_text())
            if path.name == "metadata_manifest.json" and "person_arms" in saved:
                # Older reports also include summary statistics and provenance.
                # Check their complete cohort, arm membership and ordered trial records.
                saved = {
                    "frozen_people": saved.get("frozen_people"),
                    "person_arms": {
                        person: {
                            arm: {"rows": data.get("rows")}
                            for arm, data in choices.items()
                        }
                        for person, choices in saved["person_arms"].items()
                    },
                }
            if saved != value:
                raise ValueError(f"The existing match in {path} is for different inputs")
        else:
            with path.open("x") as stream:
                json.dump(value, stream, separators=(",", ":"))
    return {
        "people": len(people),
        "matched_concepts": len(arms[str(people[0])]["repeat_a"]["rows"]) // 2,
    }
