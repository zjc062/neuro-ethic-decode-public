"""SpanishBCBL donor assignments, character beam search and paired reporting.

No target content is used to select donors or output support.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import kenlm
    from numpy.typing import ArrayLike


import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import read_settings

# The released checkpoints and archived logits use these labels in model order.
_labels = read_settings()["checkpoint_labels"]
ALPHABET = tuple(_labels["tokens_in_model_order"])
BUTTON_MAPPING = {
    _labels["event_names"].get(char, char): index for index, char in enumerate(ALPHABET)
}
BUTTON_MAPPING.update(
    dict.fromkeys(_labels["extra_special_keys"], BUTTON_MAPPING["<special>"])
)


class _TrainingSentence(TypedDict):
    participant: str
    session: str
    timeline: str
    declared_subject: str
    key_ids: list[str]
    key_count: int


def text_from_ids(ids: Sequence[int]) -> str:
    """Convert retained key classes to text.

    Parameters
    ----------
    ids : sequence of int
        Native key classes in the released 29-character order.

    Returns
    -------
    str
        Concatenated text with the space class restored.
    """
    if any(not isinstance(i, int) or not 0 <= i < 29 for i in ids):
        raise ValueError("Invalid native class ID")
    return "".join(ALPHABET[i] for i in ids).replace("&", " ")


def identities(
    sentence_uid: str, timeline: str, participant_aliases: dict[str, str]
) -> tuple[str, str]:
    """Read participant and original recording session from a native sentence identity.

    Parameters
    ----------
    sentence_uid : str
        Native trial, subject, session and task identifier.
    timeline : str
        Recording identity, including the original subject and session.

    Returns
    -------
    tuple of str
        Canonical participant and original recording session.
    """
    if not isinstance(sentence_uid, str) or not isinstance(timeline, str):
        raise ValueError("Native sentence UID and timeline must be strings")
    study, separator, payload = timeline.partition(":")
    if separator != ":" or study != "Pinet2024Meg":
        raise ValueError(f"Unrecognized native recording identity: {timeline}")
    fields = {}
    for part in payload.split(","):
        key, equal, value = part.partition("=")
        if equal != "=" or key in fields or key not in ("subject", "session", "task"):
            raise ValueError("Malformed or duplicated native timeline field")
        fields[key] = value
    if set(fields) != {"subject", "session", "task"}:
        raise ValueError("Native timeline fields are incomplete")
    # The native loader preserves opaque task labels, including d2_block1 and
    # s2_block2. Do not infer task identity from a block-number naming grammar.
    patterns = {
        "subject": r"S[1-9][0-9]*",
        "session": r"[1-9][0-9]*",
        "task": r"[A-Za-z0-9_]+",
    }
    if any(
        re.fullmatch(pattern, fields[key]) is None for key, pattern in patterns.items()
    ):
        raise ValueError("Malformed native subject/session/task value")
    suffix = f"_{fields['subject']}_{fields['session']}_{fields['task']}"
    if not sentence_uid.endswith(suffix):
        raise ValueError("Sentence UID and source timeline disagree")
    trial = sentence_uid[: -len(suffix)]
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", trial) is None:
        raise ValueError("Malformed native sentence trial ID")
    person = participant_aliases.get(fields["subject"], fields["subject"])
    # Match original recording subject + session, across task blocks. Never
    # replace the original subject here with its merged participant identity.
    session = f"{study}:session={fields['session']},subject={fields['subject']}"
    return person, session


def train_identity_inventory(
    records: Iterable[dict],
    *,
    expected_keys: int,
    expected_people: int,
    participant_aliases: dict[str, str],
) -> dict:
    """Index the TRAIN split by presentation and verify unique keys.

    Parameters
    ----------
    records : iterable of dict
        TRAIN key identities from the cohort keystroke split table.
    expected_keys : int
        Number of retained training keys.
    expected_people : int
        Number of canonical participants.

    Returns
    -------
    dict
        Per-presentation identities and cohort key counts.
    """
    allowed = {"split", "subject", "timeline", "sentence_UID", "button_UID"}
    sentences: dict[str, _TrainingSentence] = {}
    seen_keys: set[str] = set()
    person_codes: dict[str, str] = {}
    code_people: dict[str, str] = {}
    tasks: Counter[str] = Counter()
    for row in records:
        if set(row) != allowed or row["split"] != "train":
            raise ValueError(
                "TRAIN identity inventory requires only declared metadata columns"
            )
        uid, key, timeline, code = (
            row[k] for k in ("sentence_UID", "button_UID", "timeline", "subject")
        )
        if not isinstance(code, str) or re.fullmatch(r"[0-9]+", code) is None:
            raise ValueError("Malformed declared factorized participant code")
        person, session = identities(uid, timeline, participant_aliases)
        if not isinstance(key, str) or not key.startswith(uid + "_button_"):
            raise ValueError("Key UID and sentence UID disagree")
        if re.fullmatch(r"[1-9][0-9]*", key[len(uid + "_button_") :]) is None:
            raise ValueError("Malformed native key UID suffix")
        if key in seen_keys:
            raise ValueError("Duplicate TRAIN key identity")
        seen_keys.add(key)
        if (
            person_codes.setdefault(person, code) != code
            or code_people.setdefault(code, person) != person
        ):
            raise ValueError(
                "Canonical people and declared factorized IDs are not one-to-one"
            )
        sentence = sentences.setdefault(
            uid,
            {
                "participant": person,
                "session": session,
                "timeline": timeline,
                "declared_subject": code,
                "key_ids": [],
                "key_count": 0,
            },
        )
        if (
            sentence["participant"] != person
            or sentence["session"] != session
            or sentence["timeline"] != timeline
            or sentence["declared_subject"] != code
        ):
            raise ValueError(
                "Within-sentence identity changed in the training keystroke split table"
            )
        sentence["key_ids"].append(key)
        task = next(
            field[len("task=") :]
            for field in timeline.partition(":")[2].split(",")
            if field.startswith("task=")
        )
        tasks[task] += 1
    if len(seen_keys) != expected_keys or len(person_codes) != expected_people:
        raise ValueError(
            "TRAIN identity inventory has incomplete fixed key/person coverage"
        )
    for sentence in sentences.values():
        sentence["key_count"] = len(sentence["key_ids"])
    return {
        "status": "passed",
        "split": "train",
        "keystrokes": len(seen_keys),
        "participants": len(person_codes),
        "sentence_count": len(sentences),
        "canonical_to_declared_subject": dict(sorted(person_codes.items())),
        "task_key_counts": dict(sorted(tasks.items())),
        "sentences": sentences,
    }


def donor_map(
    rows: list[dict], assignments: str | Path
) -> tuple[dict[str, str], list[str]]:
    """Read the published mismatched controls, checking held-out coverage and eligibility.

    The CSV lists every test presentation once. Singleton strata have no donor.
    All other presentations use a different sentence from the same person and
    recording session with exactly the same number of keystrokes.
    """
    strata = {
        row["sentence_uid"]: (row["participant"], row["session"], row["key_count"])
        for row in rows
    }
    if len(strata) != len(rows):
        raise ValueError("Duplicate sentence UID")
    with Path(assignments).open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    donors = {pair["sentence_uid"]: pair["donor_uid"] for pair in pairs}
    if len(donors) != len(pairs) or donors.keys() != strata.keys():
        raise ValueError("Donor table must list every held-out presentation exactly once")
    sizes = Counter(strata.values())
    for uid, donor in donors.items():
        if sizes[strata[uid]] == 1:
            if donor:
                raise ValueError(f"Singleton presentation {uid} cannot have a donor")
        elif donor == uid or strata.get(donor) != strata[uid]:
            raise ValueError(
                f"Donor for {uid} must be a different sentence in its stratum"
            )
    matched = {uid: donor for uid, donor in donors.items() if donor}
    if set(matched.values()) != matched.keys():
        raise ValueError("Each matched presentation must be used exactly once as a donor")
    return matched, sorted(uid for uid, donor in donors.items() if not donor)


def full_alphabet_decode(
    logits: ArrayLike,
    lm: kenlm.Model,
    *,
    beam_size: int = 30,
    lm_weight: float = 5.0,
) -> str:
    """Decode all 29 classes with the native log-score convention.

    Parameters
    ----------
    logits : array-like
        Retained-key scores of shape (n_keys, 29).
    lm : kenlm.Model
        Character model fitted to TRAIN presentations.
    beam_size : int
        Number of prefixes retained after each key.
    lm_weight : float
        Multiplier on each incremental KenLM score.

    Returns
    -------
    str
        Highest-scoring retained beam after the final key.
    """
    from .ngram import CharacterBeamSearch

    return CharacterBeamSearch(lm, beam_size=beam_size, lm_weight=lm_weight).decode(
        logits
    )


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Compute Levenshtein distance.

    Parameters
    ----------
    a, b : sequence
        Reference and predicted characters or word tokens.

    Returns
    -------
    int
        Minimum insertions, deletions and substitutions.
    """
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def error_metrics(target: str, prediction: str) -> dict:
    """Score decoded text against its presentation target.

    Parameters
    ----------
    target : str
        Reference text for this presentation.
    prediction : str
        Decoded text for the same presentation.

    Returns
    -------
    dict
        Character and word error rates, edit count and exact-match indicator.
    """
    if not target:
        raise ValueError("Empty target cannot be silently excluded")
    words = target.split()
    if not words:
        raise ValueError("Target has no words")
    distance = edit_distance(target, prediction)
    return {
        "cer": distance / len(target),
        "wer": edit_distance(words, prediction.split()) / len(words),
        "char_edits": distance,
        "exact": int(target == prediction),
    }


def paired_metrics(
    target: str, arm: str, comparator: str, *, positional: bool = False
) -> dict:
    """Compare two decodes of the same target.

    Parameters
    ----------
    target : str
        Reference text for this presentation.
    arm, comparator : str
        Predicted texts under the two paired conditions.
    positional : bool
        Include fixed-position character repairs and damage for equal-length keys.

    Returns
    -------
    dict
        Error-rate gains, exact repairs and changes in edit distance.
    """
    a, b = error_metrics(target, arm), error_metrics(target, comparator)
    out = {
        "cer_gain": b["cer"] - a["cer"],
        "wer_gain": b["wer"] - a["wer"],
        "exact_repair": int(not b["exact"] and a["exact"]),
        "exact_damage": int(b["exact"] and not a["exact"]),
        "edit_improved": int(a["char_edits"] < b["char_edits"]),
        "edit_worsened": int(a["char_edits"] > b["char_edits"]),
    }
    if positional:
        if len(target) != len(arm) or len(target) != len(comparator):
            raise ValueError(
                "Positional transition requires identical retained-key count"
            )
        out.update(
            position_repair=sum(
                c != t and x == t for t, x, c in zip(target, arm, comparator)
            )
            / len(target),
            position_damage=sum(
                c == t and x != t for t, x, c in zip(target, arm, comparator)
            )
            / len(target),
        )
    return out


def summarize(rows: list[dict], config: dict) -> dict:
    """Compare decoding arms on shared presentations within each participant.

    Parameters
    ----------
    rows : list of dict
        Scored presentations with targets, predictions, participants and donor IDs.
    config : dict
        Pooled cohort, contrasts, decoding arms and target definitions.

    Returns
    -------
    dict
        Participant-level contrasts and equal-person mean effects for both targets.
    """
    expected = set(config["arms"])
    if not rows or len({r["sentence_uid"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicated score rows")
    by_person = defaultdict(list)
    for row in rows:
        arms = set(row["predictions"])
        required = (
            expected
            if row["donor_uid"] is not None
            else expected - {"mismatched_full29_adapted_lm"}
        )
        if arms != required:
            raise ValueError("Unexpected arm coverage")
        if any(len(p) != row["key_count"] for p in row["predictions"].values()):
            raise ValueError("Prediction key count changed")
        by_person[row["participant"]].append(row)
    result = {
        "status": "complete",
        "participants": len(by_person),
        "sentences": len(rows),
        "keystrokes": sum(r["key_count"] for r in rows),
        "mismatch_supported_sentences": sum(r["donor_uid"] is not None for r in rows),
        "mismatch_excluded_uids": [
            r["sentence_uid"] for r in rows if r["donor_uid"] is None
        ],
        "targets": {},
        "uncertainty": config["analysis"]["uncertainty"],
        "target_limit": config["corpus"]["target_limit"],
    }
    if len(by_person) != config["participants"]:
        raise ValueError("Scored participants differ from the configured cohort")
    for target_name in ("typed", "cue"):
        contrasts = []
        for arm, comparator in config["analysis"]["contrasts"]:
            participant_rows = []
            for person, items in sorted(by_person.items()):
                common = [
                    r
                    for r in items
                    if arm in r["predictions"] and comparator in r["predictions"]
                ]
                if not common:
                    participant_rows.append(
                        {"participant": person, "n": 0, "estimable": False}
                    )
                    continue
                effects = [
                    paired_metrics(
                        r[target_name],
                        r["predictions"][arm],
                        r["predictions"][comparator],
                        positional=target_name == "typed",
                    )
                    for r in common
                ]
                participant_rows.append(
                    {
                        "participant": person,
                        "n": len(common),
                        "estimable": True,
                        "keystrokes": sum(r["key_count"] for r in common),
                        "arm_cer": sum(
                            error_metrics(r[target_name], r["predictions"][arm])["cer"]
                            for r in common
                        )
                        / len(common),
                        "comparator_cer": sum(
                            error_metrics(r[target_name], r["predictions"][comparator])[
                                "cer"
                            ]
                            for r in common
                        )
                        / len(common),
                        **{
                            key: sum(e[key] for e in effects) / len(effects)
                            for key in effects[0]
                        },
                    }
                )
            estimable = [r for r in participant_rows if r["estimable"]]
            keys = [
                "arm_cer",
                "comparator_cer",
                "cer_gain",
                "wer_gain",
                "exact_repair",
                "exact_damage",
                "edit_improved",
                "edit_worsened",
            ]
            if target_name == "typed":
                keys += ["position_repair", "position_damage"]
            contrasts.append(
                {
                    "arm": arm,
                    "comparator": comparator,
                    "paired_participants": participant_rows,
                    "n_people": len(estimable),
                    "n_sentences": sum(r["n"] for r in estimable),
                    "equal_person_mean": {
                        k: sum(r[k] for r in estimable) / len(estimable) for k in keys
                    }
                    if estimable
                    else None,
                }
            )
        result["targets"][target_name] = contrasts
    return result
