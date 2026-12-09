"""Decode matched Farmako predictions with the language-model score fixed at zero."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .. import recording_contribution as prior

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "settings/configs/brain2qwerty/language_model_interaction.json"
)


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
        settings = json.load(stream)
    # Earlier settings described the published contrasts as a list of labels.
    design = settings["design"]
    if not isinstance(design.get("contrasts"), dict):
        published = json.loads(DEFAULT_CONFIG.read_text())["design"]
        design["contrasts"] = published["contrasts"]
        design.setdefault("figure_contrasts", published["figure_contrasts"])
    for name in design.get("figure_contrasts", {}):
        if name not in design["contrasts"]:
            raise ValueError(
                f"Figure contrast {name!r} is absent from the analysis contrasts"
            )
    return settings


def lm_off_directory(settings: dict, base: dict, *, write: bool = False) -> Path:
    """Check that LM-off journals belong to the selected ensemble and decoder."""
    directory = Path(settings["scratch_dir"]) / "decode" / "aligned_lm_off"
    ensemble = os.path.relpath(
        (base["scratch_dir"] / "ensemble.jsonl").resolve(), directory.resolve()
    )
    weight = settings["design"]["lm_off_weight"]
    if weight != 0.0:
        raise ValueError("The LM-off condition requires weight zero")
    protocol = prior.analysis_protocol(base) | {
        "ensemble_file": ensemble,
        "lm_off_weight": weight,
    }

    # Only the original locations-only recording configuration can open unmarked journals.
    legacy = protocol if base["legacy_locations_only"] else None
    prior.ensure_protocol(
        directory,
        protocol,
        legacy=legacy,
        existing=any(directory.glob("shard-*.jsonl")),
        write=write,
    )
    return directory


def select_matched(
    rows: list[dict], reference: dict | None = None
) -> tuple[list[dict], dict[str, dict]]:
    """Select the fixed donor-matched MEG sentences.

    Parameters
    ----------
    rows : list of dict
        Ensemble rows containing a sentence ID, participant, source record,
        emission count and prespecified donor ID.
    reference : dict, optional
        Expected sentence and participant counts from the recording study.

    Returns
    -------
    matched : list of dict
        The sentences with a distinct, same-length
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
    if reference is None:
        base_config = load_settings(DEFAULT_CONFIG)["base_config"]
        reference = prior.load_config(DEFAULT_CONFIG.parents[3] / base_config)[
            "reference"
        ]
    if len(indexed) != reference["sentences"]:
        raise ValueError("The ensemble does not cover the configured sentence count")
    if (
        len(matched) != reference["matched_sentences"]
        or len({r["subject"] for r in matched}) != reference["matched_participants"]
    ):
        raise ValueError(
            "Matched sentences or participants differ from the configured study"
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
    if set(donors) != {r["id"] for r in matched}:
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
    matched, _ = select_matched(prior.load_ensemble(base), base["reference"])
    selected = matched[shard_index::num_shards]
    directory = lm_off_directory(settings, base, write=True)
    decoder = prior.build_decoder(
        base, "aligned", lm_weight=settings["design"]["lm_off_weight"]
    )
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
