"""Read the Tang response-encoding study from its local release files."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from ...artifact_paths import renamed_keyword, renamed_path
from . import load_settings


@dataclass(frozen=True)
class EncodingStory:
    """Stimulus files, response geometry and timing for one story.

    Attributes
    ----------
    story, session, split : str
        Story identifier, recording session and membership in the train or test split.
    recording_seconds : float
        Original acquisition duration for training, saved temporal coverage for test.
    response_start_seconds : float
        First retained response time relative to the start of the stimulus, in seconds.
    response_rows : int
        Number of retained TRs, shared across participants.
    response_columns : dict of str to int
        Voxel count for each participant.
    responses : dict of str to Path
        HDF5 response files. The dataset named ``data`` has shape (TRs, voxels).
    audio, transcript : Path
        Story waveform in WAV format and its time-aligned Praat TextGrid.
    """

    story: str
    session: str
    split: str
    recording_seconds: float
    response_start_seconds: float
    response_rows: int
    response_columns: dict[str, int]
    responses: dict[str, Path]
    audio: Path
    transcript: Path


@dataclass(frozen=True)
class StoryInputs:
    """Whole-story inputs for participant-specific encoding models.

    Attributes
    ----------
    subjects : tuple of str
        Participant identifiers used by every story.
    training_order, test_stories : tuple of str
        Ordered training pool and disjoint evaluation stories. Training budgets
        use prefixes of this order and validation folds use complete training stories.
    stories : dict of str to EncodingStory
        Response geometry, paths and timing keyed by story identifier.
    tr_seconds : float
        Time between successive response rows, in seconds.
    vocabulary, language_model_directory : Path
        Local word vocabulary and pretrained perceived-speech model directory.
    """

    subjects: tuple[str, ...]
    training_order: tuple[str, ...]
    test_stories: tuple[str, ...]
    stories: dict[str, EncodingStory]
    tr_seconds: float
    vocabulary: Path
    language_model_directory: Path


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _local_path(root, value, openneuro):
    """Relocate an original release tree while preserving the artifact's suffix."""
    path = Path(value)
    if path.is_absolute():
        for i, part in enumerate(path.parts):
            if part in {
                "data_train",
                "data_test",
                "data_lm",
                "stimuli",
                *openneuro.values(),
            }:
                path = Path(*path.parts[i:])
                break
        else:
            raise ValueError(f"Use a release-relative path for {path.name}")
    if ".." in path.parts:
        raise ValueError(f"Artifact path traverses outside the dataset: {value}")
    return root / path


def _artifact(root, record, *candidates, openneuro):
    paths = []
    if record is not None:
        paths.append(_local_path(root, record["path"], openneuro))
    paths.extend(_local_path(root, relative, openneuro) for relative in candidates)
    for path in paths:
        if path.is_file():
            if record and "bytes" in record and path.stat().st_size != record["bytes"]:
                raise ValueError(f"File size differs from the story inputs: {path}")
            return path
    raise FileNotFoundError(f"Missing release file. Expected one of {paths}")


def _story(root, name, subjects, is_train, session, acquired_trs, record, settings):
    import h5py

    openneuro = settings["openneuro_datasets"]
    acquisition = settings["acquisition"]
    split = "train" if is_train else "test"
    dataset = openneuro[split]
    if record and (record["story"] != name or record["split"] != split):
        raise ValueError(
            f"Story identity or split differs in the story inputs for {name!r}"
        )
    if is_train:
        derivatives = Path("derivatives")
        responses = Path("data_train/train_response")
        transcripts = Path("data_train/train_stimulus")
        condition = Path()
    else:
        derivatives = Path("derivative")
        responses = Path("data_test/test_response")
        transcripts = Path("data_test/test_stimulus")
        condition = Path("perceived_speech")
    transcript = _artifact(
        root,
        record.get("transcript"),
        transcripts / condition / f"{name}.TextGrid",
        Path(dataset) / derivatives / "TextGrids" / condition / f"{name}.TextGrid",
        openneuro=openneuro,
    )
    audio = _artifact(
        root,
        record.get("audio"),
        f"stimuli/{name}.wav",
        Path(openneuro["train"]) / "stimuli" / f"{name}.wav",
        openneuro=openneuro,
    )
    files = {}
    shapes = {}
    for subject in subjects:
        native_path = responses / subject / condition / f"{name}.hf5"
        candidates = [native_path]
        if subject.startswith("S") and subject[1:].isdigit():
            uts = f"UTS{int(subject[1:]):02d}"
            candidates.append(
                Path(dataset)
                / derivatives
                / "preprocessed_data"
                / uts
                / condition
                / f"{name}.hf5"
            )
        path = _artifact(
            root,
            record.get("responses", {}).get(subject),
            *candidates,
            openneuro=openneuro,
        )
        with h5py.File(path, "r") as handle:
            if "data" not in handle or handle["data"].ndim != 2:
                raise ValueError(
                    f"Expected a time-by-voxel HDF5 dataset named 'data' in {path}"
                )
            shapes[subject] = handle["data"].shape
        files[subject] = path
    rows = shapes[subjects[0]][0]
    columns = {subject: shape[1] for subject, shape in shapes.items()}
    if rows <= 8 or any(shape[0] != rows or shape[1] < 1 for shape in shapes.values()):
        raise ValueError(f"Incompatible response dimensions for {name!r}: {shapes}")
    if record:
        if rows != record["response_rows"] or any(
            n != record["response_columns"][s] for s, n in columns.items()
        ):
            raise ValueError(
                f"Response dimensions differ from the story inputs for {name!r}"
            )
        seconds, start = (
            float(record["recording_seconds"]),
            float(record["response_start_seconds"]),
        )
    else:
        if is_train and rows != acquired_trs - acquisition["training_trim_trs"]:
            raise ValueError(
                f"Training responses for {name!r} do not match the configured acquisition trim"
            )
        seconds = acquisition["tr_seconds"] * (acquired_trs if is_train else rows)
        # The native training trim and perceived-speech test both start at this midpoint.
        start = acquisition["response_start_seconds"]
    if not (
        math.isfinite(seconds) and seconds > 0 and math.isfinite(start) and start >= 0
    ):
        raise ValueError(f"Invalid response timing for {name!r}")
    return EncodingStory(
        name, session, split, seconds, start, rows, columns, files, audio, transcript
    )


@renamed_keyword("manifest_path", "story_inputs_path")
def load_story_inputs(
    data_root, *, story_inputs_path=None, subjects=None, test_stories=None, settings=None
):
    """Read story membership and inspect HDF5 headers without loading response values.

    Parameters
    ----------
    data_root : path-like
        Directory holding ``data_train``, ``data_test``, ``data_lm`` and ``stimuli``.
        Complete OpenNeuro trees named ``ds003020`` and ``ds004510`` under this root
        can supply the WAV, TextGrid and HDF5 files in their original locations.
    story_inputs_path : path-like, optional
        JSON describing one record per story. Its order, split, sampling times
        and declared dimensions are used, with artifact paths relocated to data_root.
        The release's session index and response counts supply this information by default.
    subjects : sequence of str, optional
        Participant subset. Defaults to the participants in the story input file or
        the released S1, S2 and S3.
    test_stories : sequence of str, optional
        Held-out perceived-speech stories. Defaults to the evaluation stories in the story input file or the shared test story ``wheretheressmoke``.

    Returns
    -------
    StoryInputs
        Disjoint whole-story splits, per-participant response files, unscaled
        stimulus inputs and 2-second TR spacing.
    """
    settings = load_settings() if settings is None else settings
    files = settings["release_files"]
    openneuro = settings["openneuro_datasets"]
    acquisition = settings["acquisition"]
    tr_seconds = acquisition["tr_seconds"]
    root = Path(data_root)
    source = {}
    if story_inputs_path is not None:
        path = renamed_path(story_inputs_path, "story_inputs.json", "input_manifest.json")
        source = _read_json(path)
    if source:
        subjects = tuple(source["subjects"] if subjects is None else subjects)
        tests = tuple(source["test_stories"] if test_stories is None else test_stories)
        train = tuple(source["training_order"])
        records = source["stories"]
        if not set(subjects) <= set(source["subjects"]) or not set(tests) <= set(
            source["test_stories"]
        ):
            raise ValueError(
                "Requested participants or test stories are absent from the story input file"
            )
        if set(records) != set(train) | set(source["test_stories"]):
            raise ValueError("Story records and splits disagree")
        if source.get("tr_seconds", tr_seconds) != tr_seconds:
            raise ValueError(
                "Story input sampling interval differs from the acquisition settings"
            )
        sessions = {name: row["session"] for name, row in records.items()}
        counts = {}
    else:
        subjects = tuple(settings["participants"] if subjects is None else subjects)
        tests = tuple(
            settings["held_out_stories"] if test_stories is None else test_stories
        )
        by_session = _read_json(_local_path(root, files["training_sessions"], openneuro))
        train = tuple(
            name for sess in sorted(by_session, key=int) for name in by_session[sess]
        )
        sessions = {name: sess for sess, names in by_session.items() for name in names}
        counts = _read_json(
            _local_path(root, files["training_response_counts"], openneuro)
        )
        records = {}
    if not subjects or len(subjects) != len(set(subjects)):
        raise ValueError("Specify unique participants")
    if len(train) < 3 or not tests or len(set(train + tests)) != len(train) + len(tests):
        raise ValueError(
            "Specify at least three training stories and a disjoint, nonempty test split"
        )
    for name in subjects + train + tests:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or Path(name).name != name
        ):
            raise ValueError(f"Invalid participant or story identifier {name!r}")
    stories = {
        name: _story(
            root,
            name,
            subjects,
            name in train,
            sessions.get(name, "released_test"),
            counts[name] if not source and name in train else None,
            records.get(name, {}),
            settings,
        )
        for name in train + tests
    }
    for subject in subjects:
        if len({row.response_columns[subject] for row in stories.values()}) != 1:
            raise ValueError(f"Voxel dimension changes between stories for {subject}")
    vocabulary = _local_path(
        root, source.get("vocabulary", {}).get("path", files["vocabulary"]), openneuro
    )
    model = _local_path(
        root,
        source.get("language_model_directory", files["language_model_directory"]),
        openneuro,
    )
    return StoryInputs(subjects, train, tests, stories, tr_seconds, vocabulary, model)


# Keep imports used by earlier experiment scripts and serialized objects working.
EncodingManifest = StoryInputs
load_manifest = load_story_inputs
