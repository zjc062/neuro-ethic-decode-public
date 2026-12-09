"""Prepare London BDF annotations and apply the six-site EEGNet without refitting."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ..artifact_paths import existing_path
from ..language.fusion_context import _source_identity
from ..language.prediction_export import window_table
from ..language.window_tables import window_table_path
from .held_out_sentences import attach_family_identity
from .word_history import _read, _save
from .word_history_policy import schedule
from .word_retrieval import build_word_experiment


def _transfer_settings(config=None):
    if config is None or "london_transfer" not in config:
        default = (
            Path(__file__).resolve().parents[2]
            / "settings/configs/nieuwland/history_calibration_and_transfer.json"
        )
        config = _read(default)
    return config["london_transfer"]


def source_timeline(native, record, dataset_root):
    """Construct the native study identity for one London recording.

    Parameters
    ----------
    native
        Nieuwland study module.
    record
        Participant number and main or control task.
    dataset_root
        Prepared study directory.

    Returns
    -------
    dict
        Native timeline descriptor for the recording.
    """
    site = native._Lond(dataset_root)
    value = native._Recording(
        site=site, subject=record["participant_number"], task=record["task"]
    ).export()
    return dict(path=str(dataset_root), **value)


def annotate_status_raw(raw, record, native, transforms, catalog, dataset_root):
    """Recover ordered word identities and timings from the London trigger channel.

    Parameters
    ----------
    raw
        MNE recording containing only the Status channel.
    record
        Participant and recording identity.
    native
        Nieuwland study module.
    transforms
        NeuralBench text-preprocessing module.
    catalog
        Source-family lookup from the original word-family fit.
    dataset_root
        Prepared Nieuwland dataset directory.

    Returns
    -------
    tuple
        Labeled native event table, coverage counts and decoded status markers.
    """
    if raw.ch_names != ["Status"] or raw.get_channel_types() != ["stim"]:
        raise ValueError("Annotation adapter only accepts the Status channel")
    source = native.Nieuwland2018Large(path=dataset_root, query="site == 'LOND'")
    timeline = source_timeline(native, record, dataset_root)
    original_load_raw = type(source)._load_raw
    original_loader_json = native.study.SpecialLoader(
        method=source._load_raw, timeline=timeline
    ).to_json()
    annotations = native._read_bdf_events(raw)
    captured = {}
    original_parse = native._parse_annots

    def parse(path, annots):
        frame = original_parse(path, annots)
        captured["parsed_rows"] = len(frame)
        captured["assigned_words"] = int(frame["is_word"].sum())
        captured["parsed_sequence_count"] = int(
            frame.loc[frame.is_word, "sequence_id"].nunique()
        )
        return frame

    # Keep the exact bound method name so the saved native SpecialLoader points
    # to the actual source _load_raw method after this local patch is restored.
    expected_timeline = timeline

    def _load_raw(self, timeline):
        if timeline != expected_timeline:
            raise ValueError("Unexpected record requested by native annotation loader")
        return raw

    def existing_annotations(requested_raw):
        if requested_raw is not raw:
            raise ValueError("Native reader requested a different Raw object")
        return annotations

    with (
        patch.object(type(source), "_load_raw", _load_raw),
        patch.object(native, "_read_bdf_events", existing_annotations),
        patch.object(native, "_parse_annots", parse),
    ):
        events = source._load_one(timeline)
    eeg = events.loc[events.type.eq("Eeg")]
    if len(eeg) != 1 or eeg.iloc[0].filepath != original_loader_json:
        raise ValueError(
            "Saved EEG metadata no longer points to the original full native loader"
        )
    restored = native.study.SpecialLoader.from_json(str(eeg.iloc[0].filepath))
    if restored.method.__func__ is not original_load_raw or restored.timeline != timeline:
        raise ValueError(
            "Serialized EEG loader did not resolve to the restored full native method"
        )
    expected_duration = (raw.n_times - 1) / float(raw.info["sfreq"])
    if not math.isclose(
        float(eeg.iloc[0].duration), expected_duration, rel_tol=0, abs_tol=1e-8
    ):
        raise ValueError("Native EEG duration changed from last sample time")
    before = int(events.type.eq("Word").sum())
    events = transforms.TextPreprocessor(neuro_event_type="Eeg")._run(events)
    after = int(events.type.eq("Word").sum())
    events["split"] = "unassigned_annotation_metadata"
    events = attach_family_identity(events, catalog)
    word_events = events.loc[events.type.eq("Word")]
    if word_events.empty:
        raise ValueError(
            "Native parser produced no valid words; record requires technical adjudication"
        )
    if (
        word_events[
            ["source_experiment", "source_item", "source_variant", "family_id", "split"]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(
            "Unresolved native event/family identity; no rows may be silently dropped"
        )
    codes = [int(str(x["description"]).split("/S")[1]) for x in annotations]
    possible = sum(
        code in [210, 211]
        or 201 <= code <= 208
        or (code >= 212 and code not in [250, 251])
        for code in codes
    )
    details = dict(
        status_events=len(annotations),
        possible_word_markers=possible,
        original_full_eeg_loader_restored=True,
        native_recording_duration_seconds=expected_duration,
        words_assigned_by_native_parser=captured["assigned_words"],
        potential_markers_without_native_word=possible - captured["assigned_words"],
        native_word_events_before_text_cleanup=before,
        native_word_events_after_text_cleanup=after,
        text_cleanup_removed_words=before - after,
        parsed_sequence_count=captured["parsed_sequence_count"],
        all_family_partition_counts={
            str(k): int(v) for k, v in word_events.split.value_counts().items()
        },
    )
    raw_markers = [
        {
            "status_ordinal": i,
            "onset": float(a["onset"]),
            "description": str(a["description"]),
        }
        for i, a in enumerate(annotations)
    ]
    return events, details, raw_markers


def build_word_event_tables(events, record, menu, expected_families, *, window=None):
    """Separate test-family timing metadata from its evaluation targets.

    Parameters
    ----------
    events
        Native EEG and text events with family assignments.
    record
        Original London recording identity.
    menu
        Frozen words in source test-gallery order.
    expected_families
        Recognized source test-family identifiers.

    Returns
    -------
    tuple
        Timing-only schedule, target labels, source-family joins and coverage.
    """
    if window is None:
        window = _transfer_settings()["event_window"]
    offset, duration = float(window["start_seconds"]), float(window["duration_seconds"])
    if not math.isfinite(offset) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid configured EEG window")
    lookup = {text: i for i, text in enumerate(menu)}
    selected = events.loc[events.type.eq("Word") & events.split.eq("test")]
    if not set(selected.family_id).issubset(expected_families):
        raise ValueError("Event escaped the fixed TEST-family selection")
    public = []
    targets = []
    joins = []
    for native_index, row in selected.iterrows():
        start = float(row.start)
        stop = float(row.stop)
        window_start = start + offset
        if not all(math.isfinite(v) for v in (start, stop, window_start)) or stop < start:
            raise ValueError("Invalid native event timing")
        index = str(int(native_index))
        timeline = str(row.timeline)
        event_id = f"{timeline}:{index}:{window_start.hex()}:{duration.hex()}"
        item = dict(
            Index=index,
            event_id=event_id,
            subject=str(row.subject),
            timeline=timeline,
            task=str(row.task),
            split="test",
            type="Word",
            sequence_id=str(row.sequence_id),
            start=start,
            stop=stop,
            duration=float(row.duration),
            window_start=window_start,
            window_duration=duration,
            record_id=record["record_id"],
            raw_file=Path(record["file"]).name,
            source_native_row=int(native_index),
        )
        item["source_event_id"] = _source_identity(item)
        public.append(item)
        target = str(row.text)
        targets.append(
            dict(
                event_id=event_id,
                target_text=target,
                target_in_menu=target in lookup,
                target_index=lookup.get(target),
            )
        )
        joins.append(
            dict(
                event_id=event_id,
                family_id=str(row.family_id),
                source_experiment=str(row.source_experiment),
                source_item=int(row.source_item),
                source_variant=str(row.source_variant),
                word_index=int(row.word_index),
                original_sentence=str(row.sentence),
            )
        )
    if len({r["event_id"] for r in public}) != len(public):
        raise ValueError("Duplicate consumer event identity")
    if any(
        set(r)
        & {
            "text",
            "target_text",
            "target_index",
            "sentence",
            "family_id",
            "source_variant",
        }
        for r in public
    ):
        raise ValueError("Target information entered public schedule")
    groups = schedule(public) if public else []
    coverage = dict(
        queries=len(public),
        groups=len(groups),
        families_present=len(set(selected.family_id)),
        absent_fixed_families=sorted(set(expected_families) - set(selected.family_id)),
        target_in_menu=sum(r["target_in_menu"] for r in targets),
        target_out_of_menu=sum(not r["target_in_menu"] for r in targets),
        missing_outputs=None,
        model_outputs_generated=0,
        evaluation_performed=False,
    )
    return public, targets, joins, coverage


manifests = build_word_event_tables  # Former public name.


def raw_header(path):
    """Read BDF channel names, sampling rates and recording duration.

    Parameters
    ----------
    path
        Path to one London BioSemi BDF recording.

    Returns
    -------
    dict
        Acquisition metadata with ordered scalp channels and sampling rates.
    """
    with path.open("rb") as f:
        head = f.read(256)
        n = int(head[252:256].decode("ascii").strip())
        assert 1 <= n <= 256
        labels = f.read(16 * n)
        f.seek(256 + 216 * n)
        sample_bytes = f.read(8 * n)
    channels = [labels[16 * i : 16 * (i + 1)].decode("ascii").strip() for i in range(n)]
    samples = [
        int(sample_bytes[8 * i : 8 * (i + 1)].decode("ascii").strip()) for i in range(n)
    ]
    seconds = float(head[244:252].decode("ascii").strip())
    records = int(head[236:244].decode("ascii").strip())
    misc = {f"EXG{i}" for i in range(1, 10)} | {
        "VEOG",
        "HEOG",
        "GSR1",
        "GSR2",
        "Erg1",
        "Erg2",
        "Resp",
        "Plet",
        "Temp",
        "Status",
    }
    eeg = [c for c in channels if c not in misc]
    if not eeg or len(set(eeg)) != len(eeg):
        raise ValueError("Expected distinct EEG channel labels")
    rates = sorted({samples[i] / seconds for i, c in enumerate(channels) if c in eeg})
    return {
        "all_channel_names": channels,
        "eeg_channel_names": eeg,
        "native_eeg_rates_hz": rates,
        "duration_seconds": records * seconds if records >= 0 else None,
        "bytes_read": 256 + 24 * n,
    }


def check_channels(extractor, order):
    """Verify the native EEG extractor retained its source channel mapping.

    Parameters
    ----------
    extractor
        Initialized native EEG extractor.
    order
        Dictionary containing the fitted channel name-to-index mapping.
    """
    if extractor._channels != order["name_to_index"]:
        raise ValueError("Frozen channel order changed or a new channel was introduced")


def dataset(exp, frame, expected, order, *, neuro=None, include_target=True):
    """Construct aligned three-second EEG windows in frozen channel order.

    Parameters
    ----------
    exp
        Source-site word experiment.
    frame
        Recording and word events for the selected queries.
    expected
        Ordered word events with event and participant IDs.
    order
        Source channel names and indices.
    neuro
        Optional instance of the source EEG extractor.
    include_target
        Include word targets for source parity fixtures.

    Returns
    -------
    SegmentDataset
        Prepared, ordered windows ready for the frozen EEGNet.
    """
    import neuralset as ns

    neuro = exp.data.neuro if neuro is None else neuro
    neuro._channels = dict(order["name_to_index"])
    extractors = {"neuro": neuro}
    if include_target:
        exp.data.target.infra.mode = "read-only"
        extractors["target"] = exp.data.target
    segmenter = ns.dataloader.Segmenter(
        start=exp.data.start,
        duration=exp.data.duration,
        trigger_query="type == 'Word'",
        stride=exp.data.stride,
        stride_drop_incomplete=exp.data.stride_drop_incomplete,
        extractors=extractors,
    )
    ds = segmenter.apply(frame)
    actual = window_table(ds)
    ids = actual.event_id.astype(str).tolist()
    if ids != [r["event_id"] for r in expected]:
        raise ValueError(
            "Native Segmenter event identity/order differs from the supplied word events"
        )
    if actual.subject.astype(str).tolist() != [r["subject"] for r in expected]:
        raise ValueError("Native subject binding differs")
    ds.prepare()
    check_channels(neuro, order)
    return ds


def forward(model, ds, gallery, order, batch_size, *, window_samples=None):
    """Predict word embeddings and score the fixed source vocabulary on CPU.

    Parameters
    ----------
    model
        Frozen source EEGNet.
    ds
        Prepared windows with 74 channels and 360 time samples.
    gallery
        Static 197-by-300 source test-gallery target vectors.
    order
        Original channel mapping.
    batch_size
        Number of windows per inference batch.

    Returns
    -------
    tuple of numpy.ndarray
        Word embeddings and query-by-candidate compatibility scores in word-event order.
    """
    import numpy as np
    import torch

    from neuraltrain.losses.losses import ClipLoss

    if window_samples is None:
        window_samples = _transfer_settings()["event_window"]["samples"]
    input_shape = (len(order["name_to_index"]), window_samples)
    criterion = ClipLoss(norm_kind="y", temperature=False, symmetric=False)
    predictions = []
    scores = []
    with torch.inference_mode():
        for begin in range(0, len(ds), batch_size):
            x = ds[begin : min(begin + batch_size, len(ds))].data["neuro"]
            if tuple(x.shape[1:]) != input_shape or not torch.isfinite(x).all():
                raise ValueError(
                    "Native input dimensions/nonfinite values invalid; no imputation"
                )
            check_channels(ds.extractors["neuro"], order)
            zero_indices = getattr(ds, "_expected_zero_indices", [])
            if zero_indices and torch.count_nonzero(x[:, zero_indices, :]).item() != 0:
                raise ValueError("Native absent-channel zero filling changed")
            pred = model(x.cpu())
            values = criterion.get_scores(pred, gallery)
            if (
                pred.shape[-1] != gallery.shape[-1]
                or not torch.isfinite(pred).all()
                or not torch.isfinite(values).all()
            ):
                raise ValueError("Nonfinite/invalid frozen neural output")
            predictions.append(pred.numpy())
            scores.append(values.numpy())
    return np.concatenate(predictions), np.concatenate(scores)


def _inputs(c):
    return Path(c["family"]), Path(c["dataset"]).resolve(), Path(c["output"]) / "london"


def _channel_order(family, expected_channels):
    names = _read(family / "channel_order.json")["ordered_channels"]
    if len(names) != expected_channels or len(set(names)) != expected_channels:
        raise ValueError("Channel order does not match the fitted source decoder")
    return {"name_to_index": {name: i for i, name in enumerate(names)}}


def prepare_london(config):
    """Map London BDF channels and parse status-triggered word annotations.

    Parameters
    ----------
    config : path-like
        Transfer JSON containing the complete Nieuwland dataset directory and
        the fitted family run with its ordered EEG channel names and item catalog.

    Returns
    -------
    dict
        Per-record channel mapping, fixed-family coverage and annotation counts
        for 38 participants and 40 sessions. Timing and labels are saved separately.
    """
    import mne

    from neuralbench import transforms
    from neuralfetch.studies import nieuwland2018large as native

    c = _read(config)
    family, root, out = _inputs(c)
    protocol = _transfer_settings(c)
    mapping = _channel_order(family, protocol["expected_source_channels"])[
        "name_to_index"
    ]
    menu = _read(c["menu"])["candidate_texts"]
    catalog = _read(family / "family_catalog.json")
    families = {
        f for f, split in catalog["family_split_mapping"].items() if split == "test"
    }
    if (
        len(families) != protocol["expected_test_families"]
        or len(menu) != protocol["expected_gallery_words"]
    ):
        raise ValueError(
            "Source test families or gallery size differ from the transfer protocol"
        )
    site = native._Lond(root)
    site.path_preprocessed.mkdir(parents=True, exist_ok=True)
    schedules, targets, records = [], [], []
    for recording in site.iter():
        participant = int(recording.subject)
        suffix = (
            "_control"
            if recording.task == "control"
            else protocol["main_recording_suffixes"].get(str(participant), "")
        )
        path = site.path_download / f"lond{participant:03d}{suffix}.bdf"
        header = raw_header(path)
        channels = header["eeg_channel_names"]
        present = [mapping[ch] for ch in channels]
        missing = sorted(set(mapping.values()) - set(present))
        if len(present) != protocol["expected_recorded_channels"]:
            raise ValueError(f"Unexpected channel coverage for {path.name}")
        record = dict(
            participant_number=participant,
            task=recording.task,
            record_id=f"LOND_{participant}:{recording.task}",
            file=str(path),
            eeg_channel_names=channels,
            zero_fill_channel_indices=missing,
        )
        with mne.io.read_raw_bdf(
            path,
            include=["Status"],
            stim_channel="Status",
            preload=False,
            verbose="ERROR",
        ) as raw:
            events, details, _ = annotate_status_raw(
                raw, record, native, transforms, catalog, root
            )
        rows, labels, _, coverage = build_word_event_tables(
            events, record, menu, families, window=protocol["event_window"]
        )
        if not rows or coverage["target_out_of_menu"]:
            raise ValueError(
                f"Unexpected fixed gallery support for {record['record_id']}"
            )
        directory = out / f"record_{len(records):02d}"
        directory.mkdir(parents=True, exist_ok=True)
        events.loc[events.type.eq("Eeg")].to_pickle(directory / "eeg.pkl")
        schedules.extend(rows)
        targets.extend(labels)
        records.append(
            dict(
                record_id=record["record_id"],
                queries=len(rows),
                directory=directory.name,
                channels=channels,
                zero_indices=missing,
                coverage=coverage,
                annotation=details,
            )
        )
    counts = {
        "records": len(records),
        "participants": len({row["subject"] for row in schedules}),
        "queries": len(schedules),
        "groups": len(schedule(schedules)),
    }
    if counts != protocol["expected_cohort"]:
        raise ValueError(f"London cohort differs from the transfer protocol: {counts}")
    pd.DataFrame(schedules).to_csv(out / "word_events.csv", index=False)
    pd.DataFrame(targets).to_csv(out / "targets.csv", index=False)
    report = {
        "records": records,
        "queries": counts["queries"],
        "participants": counts["participants"],
    }
    _save(out / "cohort.json", report)
    return report


def _source_model(exp, ds, family, batch_size):
    import torch
    from torch.utils.data import DataLoader

    sample = ds.select(list(range(min(batch_size, len(ds)))))
    loader = DataLoader(
        sample, batch_size=batch_size, shuffle=False, collate_fn=ds.collate_fn
    )
    if (
        exp.target_scaler is not None
        or exp.compute_class_weights
        or exp.augmentation is not None
    ):
        raise ValueError("Transfer requires the unscaled, unaugmented word EEGNet")
    exp.prepare_pl_module(loader, loader)
    saved = torch.load(family / "best.ckpt", map_location="cpu", weights_only=True)
    exp._brain_module.load_state_dict(saved["state_dict"], strict=True)
    return exp._brain_module.model.cpu().eval().requires_grad_(False)


def _source_parity(c):
    import torch

    from neuraltrain.metrics.utils import agg_per_group

    family, root, out = _inputs(c)
    out.mkdir(parents=True, exist_ok=True)
    exp = build_word_experiment(root, c["cache"], out)
    protocol = _transfer_settings(c)
    order = _channel_order(family, protocol["expected_source_channels"])
    menu = _read(c["menu"])["candidate_texts"]
    frame = pd.read_csv(
        window_table_path(family / "test_windows.csv", "test"),
        index_col=0,
        keep_default_na=False,
    )
    selections = []
    sites = protocol["source_parity"]["sites"]
    queries_per_site = protocol["source_parity"]["queries_per_site"]
    for site in sites:
        matches = frame[frame.subject.str.startswith(f"Nieuwland2018Large/{site}_")]
        if matches.empty:
            raise ValueError(f"No source parity events for {site}")
        part = matches.loc[matches.timeline.eq(matches.iloc[0].timeline)].iloc[
            :queries_per_site
        ]
        if len(part) != queries_per_site:
            raise ValueError(f"Parity subset incomplete for {site}")
        selections.append(part)
    selected = pd.concat(selections)
    old = pd.read_pickle(family / "events.pkl")
    old = old[
        (old.type.eq("Eeg") & old.timeline.isin(selected.timeline))
        | old.index.isin(selected.index)
    ]
    if old.type.eq("Word").sum() != len(selected) or old.type.eq("Eeg").sum() != len(
        sites
    ):
        raise ValueError("The source parity fixture has unexpected support")
    ds = dataset(exp, old, selected.to_dict("records"), order)
    model = _source_model(exp, ds, family, c["batch_size"])
    with np.load(
        family / "test_predictions.npz",
        allow_pickle=c.get("trusted_legacy_predictions", False),
    ) as z:
        texts = z["text"].astype(str).tolist()
        gallery, labels = agg_per_group(
            torch.from_numpy(z["y_true"]), texts, agg_func="mean"
        )
        lookup = {str(w): i for i, w in enumerate(labels)}
        gallery = gallery[[lookup[w] for w in menu]].contiguous()
        indices = {str(e): i for i, e in enumerate(z["event_id"])}
        expected = z["y_pred"][[indices[e] for e in selected.event_id]]
    with np.load(c["splits"]["test"]["neural"]) as z:
        if z["candidate_texts"].tolist() != menu:
            raise ValueError("Different reference galleries")
        indices = {str(e): i for i, e in enumerate(z["event_id"])}
        expected_scores = z["scores"][[indices[e] for e in selected.event_id]]
    predicted, scores = forward(
        model,
        ds,
        gallery,
        order,
        c["batch_size"],
        window_samples=protocol["event_window"]["samples"],
    )
    if (
        not np.allclose(predicted, expected, atol=1e-5, rtol=1e-5)
        or not np.allclose(scores, expected_scores, atol=1e-5, rtol=1e-5)
        or not np.array_equal(scores.argmax(1), expected_scores.argmax(1))
    ):
        raise ValueError(
            "Frozen source checkpoint failed six-site embedding or score parity"
        )
    _save(
        out / "parity.json",
        {
            "queries": len(selected),
            "max_embedding_error": float(abs(predicted - expected).max()),
            "max_score_error": float(abs(scores - expected_scores).max()),
        },
    )
    return exp, model, gallery, menu, order


def infer_london(config):
    """Apply the source checkpoint to all mapped London EEG windows.

    Parameters
    ----------
    config : path-like
        Transfer recipe with the source EEGNet checkpoint, fitted channel order
        and the timing-only London event schedule from prepare_london.

    Returns
    -------
    dict
        Counts of scored London records and queries. The neural archive contains
        finite EEG compatibility scores over the fixed 197-word source gallery.
    """
    c = _read(config)
    family, _, out = _inputs(c)
    _read(Path(c["output"]) / "calibration.json")
    cohort = _read(out / "cohort.json")
    window_samples = _transfer_settings(c)["event_window"]["samples"]
    exp, model, gallery, menu, order = _source_parity(c)
    # Window IDs contain the hexadecimal start time. Preserve the IEEE-754
    # value when reading decimal-onset strings emitted by the annotation step.
    word_events = pd.read_csv(
        existing_path(out / "word_events.csv", "manifest.csv"),
        keep_default_na=False,
        float_precision="round_trip",
        dtype={"Index": str},
    )
    blocks, ids, people = [], [], []
    for record in cohort["records"]:
        rows = word_events[word_events.record_id == record["record_id"]]
        eeg = pd.read_pickle(out / record["directory"] / "eeg.pkl")
        words = rows.set_index(rows["Index"].astype(int)).drop(
            columns=["Index", "event_id"]
        )
        words["text"], words["language"] = "timing", "english"
        frame = pd.concat([eeg, words], sort=False)
        ds = dataset(exp, frame, rows.to_dict("records"), order, include_target=False)
        ds._expected_zero_indices = record["zero_indices"]
        for cached in ds.extractors["neuro"]._get_data(
            ds.extractors["neuro"]._event_types_helper.extract(frame)
        ):
            if cached.ch_names != record["channels"]:
                raise ValueError(
                    f"Recorded channel order changed for {record['record_id']}"
                )
        _, scores = forward(
            model, ds, gallery, order, c["batch_size"], window_samples=window_samples
        )
        blocks.append(scores)
        ids.extend(rows.event_id)
        people.extend(rows.subject)
    if ids != word_events.event_id.tolist() or len(set(ids)) != len(ids):
        raise ValueError(
            "London score export differs from the complete fixed query order"
        )
    np.savez_compressed(
        out / "neural_scores.npz",
        scores=np.concatenate(blocks),
        event_id=np.array(ids),
        subject=np.array(people),
        candidate_texts=np.array(menu),
    )
    return {"records": len(blocks), "queries": len(ids)}
