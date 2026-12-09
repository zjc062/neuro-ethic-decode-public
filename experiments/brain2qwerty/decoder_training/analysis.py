"""Held-out comparison of neural, language-only and mismatched character emissions."""

from __future__ import annotations

from pathlib import Path

from ...artifact_paths import existing_path
from . import decoding, read_settings
from .native import _read, _write
from .ngram import CharacterBeamSearch


def score(config: str | Path) -> None:
    """Decode held-out sentences under five original emission/LM conditions.

    Parameters
    ----------
    config : path-like
        Experiment settings. Reads native TEST logits of shape (keys, 29)
        per sentence, corresponding metadata, and the TRAIN-only 5-gram LM.
        Writes per-presentation predictions and errors plus paired,
        equal-participant summaries for typed targets and displayed cues.
    """
    import kenlm
    import torch

    cfg = read_settings(config)
    out = Path(cfg["output"])
    metadata = _read(out / "test/metadata.json")
    predictions = _read(out / "test/callbacks/test_all_sentences.json")
    if set(metadata) != set(predictions):
        raise ValueError("Held-out metadata and predictions cover different sentence IDs")
    language = cfg["language_model"]
    lm = kenlm.Model(str(out / language["filename"]))
    absent = {i for i, char in enumerate(decoding.ALPHABET) if char not in lm}
    if lm.order != language["order"] or absent != set(
        _read(out / "training_vocabulary.json")["unsupported_class_ids"]
    ):
        raise ValueError(
            "Model vocabulary or order differs from the fitted TRAIN language model"
        )
    decoder = CharacterBeamSearch(
        lm, beam_size=language["beam_size"], lm_weight=language["lm_weight"]
    )
    donors, _ = decoding.donor_map(list(metadata.values()), cfg["mismatched_donors"])
    completed, priors = [], {}
    for uid in sorted(metadata):
        row = metadata[uid]
        n = row["key_count"]
        if row["donor_uid"] != donors.get(uid):
            raise ValueError("Mismatched donor differs from the original assignment")
        item = predictions[uid]
        emissions = torch.tensor(item["logits"], dtype=torch.float32)
        if emissions.shape != (n, len(decoding.ALPHABET)):
            raise ValueError("Incomplete held-out character emissions")
        raw = decoding.text_from_ids(emissions.argmax(dim=1).tolist())
        if (
            raw != decoding.text_from_ids(item["pred"])
            or item["typed"] != row["typed_ids"]
            or item["true"] != row["cue"]
        ):
            raise ValueError(
                "Saved native callback labels or argmax differ from recipient metadata"
            )
        if n not in priors:
            priors[n] = decoder.decode(torch.zeros_like(emissions))
        outputs = {
            "neural_no_external_lm": raw,
            "native_top5_adapted_lm": decoder.decode(emissions, native_top5=True),
            "aligned_full29_adapted_lm": decoder.decode(emissions),
            "prior_full29_adapted_lm": priors[n],
        }
        donor = row["donor_uid"]
        if donor is not None:
            outputs["mismatched_full29_adapted_lm"] = decoder.decode(
                predictions[donor]["logits"]
            )
        completed.append(
            {
                **row,
                "predictions": outputs,
                "typed_unsupported_token_count": sum(
                    i in absent for i in row["typed_ids"]
                ),
                "donor_same_typed": None
                if donor is None
                else row["typed"] == metadata[donor]["typed"],
                "donor_same_cue": None
                if donor is None
                else row["cue"] == metadata[donor]["cue"],
                "output_unsupported_counts": {
                    name: sum(
                        decoding.ALPHABET.index("&" if ch == " " else ch) in absent
                        for ch in text
                    )
                    for name, text in outputs.items()
                },
                "errors": {
                    target: {
                        name: decoding.error_metrics(row[target], text)
                        for name, text in outputs.items()
                    }
                    for target in ("typed", "cue")
                },
            }
        )
    summary = decoding.summarize(completed, cfg)
    if summary["keystrokes"] != cfg["expected_loader_counts"]["test"]:
        raise ValueError("Final score report has incomplete held-out key coverage")
    summary.update(
        unsupported_lm_classes=sorted(absent),
        typed_unsupported_token_count=sum(
            r["typed_unsupported_token_count"] for r in completed
        ),
        donor_same_typed=sum(r["donor_same_typed"] is True for r in completed),
        donor_same_cue=sum(r["donor_same_cue"] is True for r in completed),
    )
    _write(out / "scored_sentences.json", {r["sentence_uid"]: r for r in completed})
    _write(out / "summary.json", summary)


def validate(config: str | Path) -> None:
    """Recompute held-out identities, row errors and paired participant effects.

    Parameters
    ----------
    config : str or Path
        Cohort settings locating the keystroke split table, exported TEST metadata,
        scored sentences and summary written by the preceding stages.
    """
    import pandas as pd

    cfg = read_settings(config)
    out = Path(cfg["output"])
    metadata = _read(out / "test/metadata.json")
    rows = _read(out / "scored_sentences.json")
    if rows.keys() != metadata.keys():
        raise ValueError("Scored sentences differ from the exported TEST identities")
    donors, _ = decoding.donor_map(list(metadata.values()), cfg["mismatched_donors"])
    split_table = existing_path(
        out / "keystroke_splits.parquet", "full_cohort_split_manifest.parquet"
    )
    split = pd.read_parquet(
        split_table,
        columns=["sentence_UID", "button_UID"],
        filters=[("split", "=", "test")],
    )
    expected = split.groupby("sentence_UID").button_UID.agg(set).to_dict()
    if expected.keys() != rows.keys() or not split.button_UID.is_unique:
        raise ValueError("Scored sentences differ from the native TEST split")
    for uid, row in rows.items():
        if row["donor_uid"] != donors.get(uid) or set(row["key_ids"]) != expected[uid]:
            raise ValueError(f"TEST key or donor assignment changed for {uid}")
        if any(row[field] != value for field, value in metadata[uid].items()):
            raise ValueError(f"Native TEST metadata changed for {uid}")
        errors = {
            target: {
                arm: decoding.error_metrics(row[target], prediction)
                for arm, prediction in row["predictions"].items()
            }
            for target in ("typed", "cue")
        }
        if row["errors"] != errors:
            raise ValueError(f"Saved row metrics differ for {uid}")
    recomputed = decoding.summarize(list(rows.values()), cfg)
    saved = _read(out / "summary.json")
    if (
        any(saved[k] != v for k, v in recomputed.items())
        or saved["keystrokes"] != cfg["expected_loader_counts"]["test"]
    ):
        raise ValueError("Paired participant summaries or held-out coverage differ")
    _write(
        out / "validation.json",
        {k: saved[k] for k in ("participants", "sentences", "keystrokes")},
    )
