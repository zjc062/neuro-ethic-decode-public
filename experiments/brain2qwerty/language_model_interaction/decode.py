"""Decode matched Farmako predictions with the language-model score fixed at zero."""

from __future__ import annotations

import json
from pathlib import Path

from .. import recording_contribution as prior


def load_settings(config: str | Path) -> dict:
    """Read the LM interaction study settings.

    Parameters
    ----------
    config : str or Path
        Path to the JSON configuration. Relative paths in its values resolve
        from the working directory shared with the prior-and-pairing study.

    Returns
    -------
    dict
        Input, scratch and results locations and the fixed analysis design.
    """
    with Path(config).open() as stream:
        return json.load(stream)


def select_matched(rows: list[dict]) -> tuple[list[dict], dict[str, dict]]:
    """Select the fixed donor-matched MEG sentences.

    Parameters
    ----------
    rows : list of dict
        Ensemble rows containing a sentence ID, participant, source record,
        emission count and prespecified donor ID.

    Returns
    -------
    matched : list of dict
        The 190 sentences from 19 participants with a distinct, same-length
        donor from the same participant and source record, ordered by ID.
    indexed : dict
        All source rows, including singleton strata, keyed by sentence ID.
    """
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate original ensemble row IDs")
    matched = sorted(
        (r for r in rows if r["donor_id"] is not None), key=lambda r: r["id"]
    )
    if len(matched) != 190 or len({r["subject"] for r in matched}) != 19:
        raise ValueError(
            "Follow-up requires the original 190 matched rows and 19 subjects"
        )
    donors = []
    for row in matched:
        donor = indexed.get(row["donor_id"])
        if donor is None or donor["id"] == row["id"]:
            raise ValueError("Invalid original donor mapping")
        for key in ("subject", "source_record", "n_steps"):
            if donor[key] != row[key]:
                raise ValueError(f"Original matched donor disagrees in {key}")
        if donor["donor_id"] is None:
            raise ValueError("Original donor is outside matched support")
        donors.append(donor["id"])
    if set(donors) != {r["id"] for r in matched} or len(set(donors)) != 190:
        raise ValueError(
            "Original donor mapping is not a bijection on the matched support"
        )
    return matched, indexed


def decode(config: str, shard_index: int = 0, num_shards: int = 4) -> None:
    """Decode aligned emission scores with zero LM score weight.

    Parameters
    ----------
    config : str
        Interaction study config referencing the prior-and-pairing ensemble.
        Each input sentence has released character scores of shape
        (known_output_length, 29).
    shard_index : int
        Zero-based index into the ordered matched sentences, assigned round-robin.
    num_shards : int
        Number of shards for the fixed held-out sentences. The released analysis
        uses four. Each shard writes a JSON Lines journal under
        scratch_dir/decode/aligned_lm_off.
    """
    shard_index, num_shards = int(shard_index), int(num_shards)
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must lie between zero and num_shards - 1")
    settings = load_settings(config)
    base = prior.load_config(settings["base_config"])
    if settings["design"]["lm_off_weight"] != 0.0:
        raise ValueError("The LM-off condition requires weight zero")
    matched, _ = select_matched(prior.load_ensemble(base))
    selected = matched[shard_index::num_shards]
    decoder = prior.build_decoder(base["release_dir"], "aligned", lm_weight=0.0)
    directory = Path(settings["scratch_dir"]) / "decode" / "aligned_lm_off"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"shard-{shard_index:03d}-of-{num_shards:03d}.jsonl"

    with prior.output_file(final) as stream:
        for row in selected:
            prediction = decoder.decode(row["logits"])
            if len(prediction) != row["n_steps"]:
                raise ValueError(f"Output length changed for {row['id']}")
            result = {
                "id": row["id"],
                "condition": "aligned_lm_off",
                "subject": row["subject"],
                "source_record": row["source_record"],
                "n_steps": row["n_steps"],
                "frozen_donor_id": row["donor_id"],
                "matched": True,
                "donor_id": None,
                "target": row["target"],
                "prediction": prediction,
                **prior.errors(row["target"], prediction),
            }
            stream.write(json.dumps(result, allow_nan=False) + "\n")
