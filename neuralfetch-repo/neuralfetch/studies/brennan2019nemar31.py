"""Reader for the 31 retained Brennan–Hale recordings in NEMAR nm000180 v1.1.3.

Join BIDS word onsets to the original annotation by WordOrder. Align each
audio segment using the first observed word's EEG and within-WAV onsets.
"""

from __future__ import annotations

import os
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import utils
from neuralfetch.studies.brennan2019hierarchical import _extract_sentences
from neuralset.events import study

SOURCE_ID = "nm000180"
SOURCE_VERSION = "v1.1.3"
SFREQ = 500.0
TASK = "alicelistening"
SOURCE_URL = "https://data.nemar.org/nm000180/v1.1.3/"
SUBJECTS = (
    "S01",
    "S03",
    "S05",
    "S06",
    "S07",
    "S08",
    "S09",
    "S10",
    "S11",
    "S12",
    "S13",
    "S14",
    "S15",
    "S17",
    "S18",
    "S19",
    "S20",
    "S21",
    "S22",
    "S23",
    "S25",
    "S37",
    "S38",
    "S39",
    "S40",
    "S41",
    "S42",
    "S43",
    "S44",
    "S45",
    "S48",
)
EXPECTED_EEG_NAMES = tuple(str(i) for i in range(1, 62) if i != 29)
ONSET_QUANTIZATION_TOLERANCE_S = 1.0 / SFREQ + 5e-6


def subject_paths(root: Path, subject: str) -> dict[str, Path]:
    """Locate the six BIDS files for one listening session.

    Parameters
    ----------
    root
        Extracted NEMAR nm000180 v1.1.3 BIDS directory.
    subject
        Original Brennan ID such as ``S01``, corresponding to ``sub-001``.

    Returns
    -------
    dict[str, Path]
        BrainVision header, signal and marker files and their BIDS sidecars.
    """
    if subject not in SUBJECTS:
        raise ValueError(f"{subject!r} is not in the 31-person NEMAR subset")
    bids = f"sub-{int(subject[1:]):03d}"
    folder = Path(root) / bids / "eeg"
    stem = f"{bids}_task-{TASK}"
    return {
        "header": folder / f"{stem}_eeg.vhdr",
        "data": folder / f"{stem}_eeg.eeg",
        "markers": folder / f"{stem}_eeg.vmrk",
        "events": folder / f"{stem}_events.tsv",
        "channels": folder / f"{stem}_channels.tsv",
        "eeg_json": folder / f"{stem}_eeg.json",
    }


def _integer_column(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="raise")
    if (
        values.isna().any()
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise ValueError(f"Missing/non-integer source identity column {column}")
    return values.astype(np.int64)


def read_word_mapping(root: Path, subject: str) -> pd.DataFrame:
    """Join converted BIDS events with the source word annotations by identity.

    Parameters
    ----------
    root
        BIDS directory containing the recordings and the ``sourcedata`` table.
    subject
        Original Brennan participant ID, such as ``S01``.

    Returns
    -------
    pandas.DataFrame
        One row per observed word in EEG onset order. The ``onset`` column
        is measured in seconds from the EEG recording start. The
        ``source_onset`` column is measured from that word's audio file start.
    """
    paths = subject_paths(root, subject)
    events = pd.read_csv(paths["events"], sep="\t", encoding="utf-8-sig")
    annotation = pd.read_csv(Path(root) / "sourcedata/AliceChapterOne-EEG.csv")
    required_events = {
        "onset",
        "duration",
        "trial_type",
        "word",
        "stim_file",
        "word_index",
        "sentence_id",
        "position_in_sentence",
        "segment",
    }
    required_annotation = {
        "Order",
        "Word",
        "Position",
        "Sentence",
        "Segment",
        "onset",
        "offset",
        "Length",
    }
    if not required_events.issubset(events) or not required_annotation.issubset(
        annotation
    ):
        raise ValueError("Pinned NEMAR/source annotation fields are missing")
    if events.empty or not events.trial_type.eq("word").all():
        raise ValueError(
            "Expected only observed word events; no unknown rows may be silently discarded"
        )
    events["word_index"] = _integer_column(events, "word_index")
    annotation["Order"] = _integer_column(annotation, "Order")
    for column in ("sentence_id", "position_in_sentence", "segment"):
        events[column] = _integer_column(events, column)
    if events.word_index.duplicated().any() or annotation.Order.duplicated().any():
        raise ValueError(
            "WordOrder/Order must identify one word each; row-number joins are forbidden"
        )
    # Rename source fields before joining so the converted onset is never
    # accidentally shadowed by CSV's within-audio-segment onset.
    annotation = annotation.rename(columns={c: f"source_{c}" for c in annotation})
    mapped = events.merge(
        annotation,
        left_on="word_index",
        right_on="source_Order",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if mapped.source_Word.isna().any():
        raise ValueError(
            "Converted words lack original annotation matches; do not silently drop them"
        )
    if not mapped.word.astype(str).equals(mapped.source_Word.astype(str)):
        raise ValueError("Converted and original word identities disagree")
    for converted, original in (
        ("sentence_id", "Sentence"),
        ("position_in_sentence", "Position"),
        ("segment", "Segment"),
    ):
        if not np.array_equal(
            mapped[converted], _integer_column(mapped, f"source_{original}")
        ):
            raise ValueError(f"Converted {converted} disagrees with original {original}")
    numeric = mapped[
        ["onset", "duration", "source_onset", "source_offset", "source_Length"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (mapped.duration < 0).any():
        raise ValueError("Nonfinite/negative word timing")
    if not np.allclose(
        mapped.source_offset - mapped.source_onset,
        mapped.source_Length,
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Original word length does not agree with offset minus onset")
    if not np.allclose(mapped.duration, mapped.source_Length, atol=1e-6, rtol=0):
        raise ValueError("NEMAR rounded word duration disagrees with source length")
    expected_wavs = mapped.segment.map(
        lambda value: f"DownTheRabbitHoleFinal_SoundFile{int(value)}.wav"
    )
    if not mapped.stim_file.astype(str).equals(expected_wavs):
        raise ValueError(
            "Word-to-WAV segment correspondence differs from the pinned conversion"
        )
    if not mapped.segment.between(1, 12).all():
        raise ValueError("Unknown audio segment identity")
    return mapped.sort_values("onset", kind="stable").reset_index(drop=True)


def audio_origins(words: pd.DataFrame) -> pd.DataFrame:
    """Find each audio file's start in its participant's EEG timebase.

    Parameters
    ----------
    words
        Output of ``read_word_mapping`` for one participant. Both onset columns
        must be in seconds.

    Returns
    -------
    pandas.DataFrame
        One row per audio segment. ``start`` places the first retained word's
        within-WAV onset at its converted BIDS onset. Residuals are in seconds.
    """
    rows = []
    for segment, group in words.groupby("segment", sort=True):
        group = group.sort_values("onset", kind="stable")
        origins = group.onset.to_numpy(dtype=float) - group.source_onset.to_numpy(
            dtype=float
        )
        origin = float(origins[0])
        max_residual = float(np.max(np.abs(origins - origin)))
        if max_residual > ONSET_QUANTIZATION_TOLERANCE_S:
            raise ValueError(
                f"Audio/EEG correspondence unresolved for segment {segment}: residual {max_residual:.6f} s exceeds 500 Hz quantization"
            )
        rows.append(
            {
                "segment": int(tp.cast(np.int64, segment)),
                "start": origin,
                "stim_file": os.fsdecode(group.stim_file.iloc[0]),
                "first_retained_word_order": int(group.word_index.iloc[0]),
                "maximum_origin_residual_s": max_residual,
                "observed_words": len(group),
            }
        )
    return pd.DataFrame(rows)


class Brennan2019Nemar31(study.Study):
    """Read word, sentence, audio and EEG events from the 31-person NEMAR cohort.

    Parameters
    ----------
    path
        Path to the extracted nm000180 v1.1.3 dataset. Each participant has
        a single 500 Hz BrainVision recording with 60 scalp EEG channels.
    """

    url: tp.ClassVar[str] = SOURCE_URL
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Brennan–Hale EEG on NEMAR nm000180 v1.1.3 with converted word onsets."
    )
    version: str = "v1.1.3"
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=31, num_subjects=31, frequency=SFREQ
    )

    def model_post_init(self, context: tp.Any) -> None:
        # The caller supplies the BIDS root itself, not a parent of a study directory.
        requested = Path(self.path)
        if not requested.is_dir():
            raise FileNotFoundError(f"NEMAR acquisition root is absent: {requested}")
        super().model_post_init(context)
        self.path = requested
        study.STUDY_PATHS[type(self).__name__] = requested

    def _download(self, overwrite: bool = False) -> None:
        raise RuntimeError(f"Provide the BIDS release from {SOURCE_URL} via path")

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Yield one listening session for each of the 31 cohort members.

        Yields
        ------
        dict
            A ``subject`` key holding the original Brennan participant ID.
        """
        for subject in SUBJECTS:
            for name, path in subject_paths(self.path, subject).items():
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Incomplete BIDS dataset: {subject}/{name}: {path}"
                    )
            yield {"subject": subject}

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        subject = str(timeline["subject"])
        paths = subject_paths(self.path, subject)
        raw = mne.io.read_raw_brainvision(paths["header"], preload=False)
        channels = pd.read_csv(paths["channels"], sep="\t", encoding="utf-8-sig")
        if channels.name.astype(str).tolist() != raw.ch_names:
            raise ValueError("BrainVision and NEMAR channel names/order differ")
        if float(raw.info["sfreq"]) != SFREQ:
            raise ValueError("Converted raw frequency differs from 500 Hz")
        if not np.allclose(
            pd.to_numeric(channels.sampling_frequency), SFREQ, atol=0, rtol=0
        ):
            raise ValueError("BIDS channel frequencies differ from 500 Hz")
        type_map = {"EEG": "eeg", "EOG": "eog", "MISC": "misc"}
        types = channels.type.astype(str).str.upper()
        if not set(types).issubset(type_map):
            raise ValueError(
                f"Unexpected converted channel types: {set(types) - set(type_map)}"
            )
        scalp = channels.loc[types == "EEG", "name"].astype(str).tolist()
        if scalp != list(EXPECTED_EEG_NAMES):
            raise ValueError("Expected original numeric names 1 through 61 excluding 29")
        # read_raw_brainvision has already converted header units to volts.
        raw.set_channel_types(
            dict(zip(raw.ch_names, types.map(type_map))), on_unit_change="ignore"
        )
        raw.set_montage(mne.channels.make_standard_montage("easycap-M10"))
        raw.info["subject_info"] = {"his_id": subject, "id": int(subject[1:])}
        if len(mne.pick_types(raw.info, eeg=True)) != 60:
            raise ValueError("Native downstream source requires 60 scalp EEG channels")
        # Do not re-reference: published reference metadata is not permission
        # to apply an extra transform absent from the native source loader.
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        subject = str(timeline["subject"])
        mapped = read_word_mapping(self.path, subject)
        origins = audio_origins(mapped)
        words = pd.DataFrame(
            {
                "type": "Word",
                "start": mapped.onset,
                "duration": mapped.duration,
                "text": mapped.word,
                "word_id": mapped.position_in_sentence,
                "sequence_id": mapped.sentence_id,
                "condition": "sentence",
                "word_order": mapped.word_index,
                "audio_segment": mapped.segment,
                "annotation_audio_onset_s": mapped.source_onset,
                "language": "english",
                "modality": "heard",
                "source_event_id": [
                    f"{SOURCE_ID}:{SOURCE_VERSION}:{subject}:word:{int(order)}"
                    for order in mapped.word_index
                ],
                "source_release": f"{SOURCE_ID}/{SOURCE_VERSION}",
                "onset_definition": "NEMAR events.tsv onset; no original trial-start substitution",
            }
        )
        audio = []
        for row in origins.itertuples(index=False):
            path = self.path / "stimuli" / tp.cast(str, row.stim_file)
            if not path.is_file():
                raise FileNotFoundError(path)
            audio.append(
                {
                    "type": "Audio",
                    "start": row.start,
                    "filepath": str(path),
                    "audio_segment": row.segment,
                    "language": "english",
                    "maximum_origin_residual_s": row.maximum_origin_residual_s,
                    "first_retained_word_order": row.first_retained_word_order,
                    "source_release": f"{SOURCE_ID}/{SOURCE_VERSION}",
                }
            )
        events = pd.concat([words, pd.DataFrame(audio)], ignore_index=True)
        events = events.sort_values("start", kind="stable").reset_index(drop=True)
        events = _extract_sentences(events)
        events = utils.add_sentences(events)
        events.loc[events.type.isin(["Word", "Sentence", "Text"]), "modality"] = "heard"
        loader = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        eeg = pd.DataFrame(
            [
                {
                    "type": "Eeg",
                    "start": 0,
                    "filepath": loader,
                    "source_release": f"{SOURCE_ID}/{SOURCE_VERSION}",
                }
            ]
        )
        return pd.concat([eeg, events], ignore_index=True)
