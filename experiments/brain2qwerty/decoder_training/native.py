"""Prepare SpanishBCBL keystroke windows, fit the pooled decoder and export predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from . import decoding, read_settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from neuralset.dataloader import Batch

    from .experiment import KeystrokeExperiment
    from .model import KeystrokeDecoder


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temporary.replace(path)


def _open(config):
    cfg = read_settings(config)
    dataset = Path(cfg["dataset"])
    if not (dataset / "MEG/FIF").is_dir():
        raise FileNotFoundError(f"SpanishBCBL needs MEG/FIF under {dataset}")

    import lightning.pytorch as pl

    from .experiment import KeystrokeExperiment

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    xp = KeystrokeExperiment(
        **KeystrokeExperiment.recipe(
            dataset, cache, out, cfg["training"], cfg["participant_aliases"]
        )
    )
    pl.seed_everything(xp.seed, workers=True)
    return cfg, out, xp


def _trigger(segment):
    item = segment.trigger.to_dict()
    return {**item, **segment.trigger.extra}


def _rows(segments, split, participant_aliases):
    rows = {}
    keys = set()
    for seg in segments:
        item = _trigger(seg)
        uid, key = str(item["sentence_UID"]), str(item["button_UID"])
        if item["split"] != split or key in keys:
            raise ValueError("Duplicate key or unexpected split in native segments")
        keys.add(key)
        timeline = str(item["timeline"])
        if uid not in rows:
            person, session = decoding.identities(uid, timeline, participant_aliases)
            rows[uid] = dict(
                sentence_uid=uid,
                participant=person,
                session=session,
                timeline=timeline,
                key_ids=[],
                starts=[],
                typed_ids=[],
            )
            if split != "train":
                rows[uid]["cue"] = item["sentence"]
        row = rows[uid]
        if row["timeline"] != timeline or (
            split != "train" and row["cue"] != item["sentence"]
        ):
            raise ValueError(f"Metadata changed within sentence {uid}")
        row["key_ids"].append(key)
        row["starts"].append(float(item["start"]))
        row["typed_ids"].append(int(decoding.BUTTON_MAPPING[item["button"]]))
    for row in rows.values():
        if row["starts"] != sorted(row["starts"]):
            raise ValueError("Unexpected keystroke order")
        row["key_count"] = len(row["key_ids"])
        row["typed"] = decoding.text_from_ids(row["typed_ids"])
    return rows


def prepare(config: str | Path) -> None:
    """Prepare native recording caches, split IDs and the TRAIN-only character LM.

    Parameters
    ----------
    config : path-like
        JSON configuration locating SpanishBCBL, output, cache and KenLM lmplz.
        The input has 19 participants and 81 recordings. The LM uses one line
        per training presentation, including repeated typed strings.
    """
    import subprocess
    import tempfile

    import kenlm

    cfg, out, xp = _open(config)
    events = xp.data.build_events()
    loaders = xp.data.build(events=events, expected_counts=cfg["expected_loader_counts"])
    columns = [
        "subject",
        "timeline",
        "sentence_UID",
        "button_UID",
        "start",
        "duration",
        "split",
    ]
    table = events.loc[events.type == "Keystroke", columns]
    split_counts = table.groupby("split").size().to_dict()
    if split_counts != cfg["expected_loader_counts"]:
        raise ValueError(
            f"Raw split metadata and retained loader counts differ: {split_counts}"
        )
    if (
        table.button_UID.duplicated().any()
        or table.subject.nunique() != cfg["participants"]
        or table.timeline.nunique() != cfg["recordings"]
    ):
        raise ValueError(
            "Keystroke IDs, participant count or recording count differ from the configured cohort"
        )
    table.to_parquet(out / "keystroke_splits.parquet", index=False)
    _write(
        out / "frozen_config.json",
        xp.recipe(
            cfg["dataset"], cfg["cache"], out, cfg["training"], cfg["participant_aliases"]
        ),
    )
    rows = _rows(loaders["train"].dataset.segments, "train", cfg["participant_aliases"])
    identity_columns = ["split", "subject", "timeline", "sentence_UID", "button_UID"]
    inventory = decoding.train_identity_inventory(
        table.loc[table.split == "train", identity_columns].to_dict("records"),
        expected_keys=cfg["expected_loader_counts"]["train"],
        expected_people=cfg["participants"],
        participant_aliases=cfg["participant_aliases"],
    )
    if rows.keys() != inventory["sentences"].keys():
        raise ValueError(
            "Training presentation IDs differ from the keystroke split table"
        )
    for uid, row in rows.items():
        identity = inventory["sentences"][uid]
        if set(row["key_ids"]) != set(identity["key_ids"]) or any(
            row[k] != identity[k]
            for k in ("participant", "session", "timeline", "key_count")
        ):
            raise ValueError(
                f"Training corpus identity differs from the keystroke split table for {uid}"
            )
    observed = {i for row in rows.values() for i in row["typed_ids"]}
    # Build privately in a temporary directory so a failed lmplz command cannot
    # replace an existing complete language model.
    language = cfg["language_model"]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        corpus, arpa = folder / "training.txt", folder / "training.arpa"
        corpus.write_text(
            "".join(
                " ".join(decoding.ALPHABET[i] for i in rows[uid]["typed_ids"]) + "\n"
                for uid in sorted(rows)
            )
        )
        subprocess.run(
            [
                cfg["lmplz"],
                "-o",
                str(language["order"]),
                "--text",
                str(corpus),
                "--arpa",
                str(arpa),
                "-S",
                language["memory"],
                "-T",
                str(folder),
                "--prune",
                *map(str, language["prune"]),
                "--interpolate_unigrams",
                str(int(language["interpolate_unigrams"])),
                "--vocab_pad",
                str(language["vocabulary_padding"]),
                "--discount_fallback",
                *map(str, language["discount_fallback"]),
                "--verbose_header",
            ],
            check=True,
        )
        lm = kenlm.Model(str(arpa))
        absent = [i for i, token in enumerate(decoding.ALPHABET) if token not in lm]
        if (
            lm.order != language["order"]
            or set(absent) != set(range(len(decoding.ALPHABET))) - observed
        ):
            raise ValueError("Language model order or training vocabulary mismatch")
        arpa.replace(out / language["filename"])
    _write(
        out / "training_vocabulary.json",
        {
            "unsupported_class_ids": absent,
            "sentences": len(rows),
            "profile_train_ids": rows[min(rows)]["typed_ids"],
        },
    )


def load_model(
    checkpoint: str | Path, xp: KeystrokeExperiment, train_loader: Iterable[Batch]
) -> KeystrokeDecoder:
    """Restore a fitted keystroke decoder from its Lightning checkpoint.

    Parameters
    ----------
    checkpoint : path-like
        Full Lightning Brain2Qwerty checkpoint selected by minimum validation CER.
    xp : KeystrokeExperiment
        Experiment supplying the sensor encoder, sentence Transformer and training settings.
    train_loader : torch.utils.data.DataLoader
        Training windows used to determine input channels, independent of TEST.

    Returns
    -------
    KeystrokeDecoder
        Model producing 29 character logits per retained keystroke.
    """
    from .checkpoint import KeystrokeCheckpointIO

    module = xp.build_model(train_loader)
    training_state = KeystrokeCheckpointIO(xp.optimizer).load_checkpoint(checkpoint)
    module.load_state_dict(training_state["state_dict"], strict=True)
    return module


def fit(config: str | Path) -> None:
    """Fit the pooled keystroke decoder and select the minimum-validation-CER epoch.

    Parameters
    ----------
    config : path-like
        Pooled experiment configuration. Training uses native 64-key batches,
        AdamW/OneCycleLR, up to 300 epochs and patience 30. An optional
        resume_checkpoint can reference an epoch checkpoint from this fit.
    """
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    from .checkpoint import KeystrokeCheckpointIO
    from .continuation import ResumableLoader, TrainingState

    cfg, out, xp = _open(config)
    loaders = xp.data.build(expected_counts=cfg["expected_loader_counts"])
    selected, last = out / "best.ckpt", out / "last.ckpt"
    resume = cfg.get("resume_checkpoint")
    if (selected.exists() or last.exists()) and not resume:
        raise FileExistsError(
            "Output contains a prior fit. Select resume_checkpoint or a new output directory."
        )
    train_loader = loaders["train"]
    module = xp.build_model(train_loader)
    module.initialize_encoder(train_loader)
    loader = ResumableLoader(train_loader)
    checkpoint = ModelCheckpoint(
        dirpath=str(out),
        filename="best",
        monitor="val_CER",
        mode="min",
        save_top_k=1,
        save_last=True,
        enable_version_counter=False,
    )
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=xp.n_epochs,
        gradient_clip_val=xp.grad_max_norm,
        log_every_n_steps=xp.log_every_n_steps,
        use_distributed_sampler=False,
        plugins=[KeystrokeCheckpointIO(xp.optimizer)],
        callbacks=[
            TrainingState(loader),
            EarlyStopping(monitor="val_CER", mode="min", patience=xp.patience),
            checkpoint,
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(out),
    )
    trainer.fit(
        module, train_dataloaders=loader, val_dataloaders=loaders["val"], ckpt_path=resume
    )
    if checkpoint.best_model_score is None:
        raise RuntimeError("Training produced no validation CER for checkpoint selection")
    _write(
        out / "fit.json",
        {
            "best_model": Path(checkpoint.best_model_path).name,
            "best_validation_CER": float(checkpoint.best_model_score),
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
        },
    )


def _predict(config, split):
    from .predictions import SentencePredictions

    cfg, out, xp = _open(config)
    loaders = xp.data.build(expected_counts=cfg["expected_loader_counts"])
    model = load_model(out / _read(out / "fit.json")["best_model"], xp, loaders["train"])
    destination = out / split
    recorder = SentencePredictions(destination, check_forward=split == "val")
    trainer = xp.prediction_trainer(
        destination, recorder, first_batch_only=split == "val"
    )
    trainer.test(model, dataloaders=loaders[split])
    native, captured = recorder.sentences, recorder.key_targets
    if split == "val":
        if len(captured) != min(xp.data.val_batch_size, len(loaders["val"].dataset)):
            raise ValueError("Incomplete validation batch")
        _write(
            destination / "profile.json",
            {"keys": len(captured), "sentences": len(native)},
        )
        return
    rows = _rows(loaders["test"].dataset.segments, "test", cfg["participant_aliases"])
    by_key = dict(captured)
    if (
        len(by_key) != len(captured)
        or set(native) != set(rows)
        or len(by_key) != cfg["expected_loader_counts"]["test"]
    ):
        raise ValueError("Incomplete or duplicated held-out predictions")
    donors, _ = decoding.donor_map(list(rows.values()), cfg["mismatched_donors"])
    for uid, row in rows.items():
        pred = native[uid]
        if (
            row["typed_ids"] != pred["typed"]
            or row["cue"] != pred["true"]
            or row["typed_ids"] != [by_key[k] for k in row["key_ids"]]
        ):
            raise ValueError(f"Callback labels and target metadata differ for {uid}")
        row["donor_uid"] = donors.get(uid)
    _write(destination / "metadata.json", rows)


def profile(config: str | Path) -> None:
    """Compare direct and native callback logits on the first validation batch.

    Parameters
    ----------
    config : path-like
        Cohort configuration with a completed validation-selected checkpoint.
    """
    import time

    import kenlm
    import torch

    from .ngram import CharacterBeamSearch

    _predict(config, "val")
    cfg = read_settings(config)
    out = Path(cfg["output"])
    language = cfg["language_model"]
    ids = _read(out / "training_vocabulary.json")["profile_train_ids"]
    emissions = torch.full((len(ids), 29), -4.0, dtype=torch.float32)
    emissions[torch.arange(len(ids)), torch.tensor(ids)] = 4.0
    lm = kenlm.Model(str(out / language["filename"]))
    decoder = CharacterBeamSearch(
        lm, beam_size=language["beam_size"], lm_weight=language["lm_weight"]
    )
    timings = {}
    for name, decode in (
        ("native_seconds", lambda: decoder.decode(emissions, native_top5=True)),
        ("full_seconds", lambda: decoder.decode(emissions)),
        ("prior_seconds", lambda: decoder.decode(torch.zeros_like(emissions))),
    ):
        started = time.monotonic()
        decode()
        timings[name] = time.monotonic() - started
    result = _read(out / "val/profile.json")
    _write(
        out / "val/profile.json",
        {**result, **timings, "decoder_train_key_count": len(ids)},
    )


def infer(config: str | Path) -> None:
    """Save held-out key logits, sentence metadata and same-stratum donor IDs.

    Parameters
    ----------
    config : path-like
        Cohort configuration. The saved logits have one row per retained TEST
        key and 29 columns in native class order.
    """
    _predict(config, "test")
