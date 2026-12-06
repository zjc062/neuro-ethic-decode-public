"""Read SpanishBCBL MEG recordings and align acquisition triggers with typed sentences.

The recording exclusions and event conventions are adapted from the Brain2Qwerty
v1 SpanishBCBL study by Meta Platforms, Inc. and affiliates. See the accompanying
CC BY-NC 4.0 LICENSE.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Iterator

import mne
import pandas as pd

from neuralset.events import study
from neuralset.utils import match_list

from .keylog import KeyboardLog
from .timeline import SpanishTypingTimeline


@dataclass(frozen=True)
class MegRecording:
    """One typing block with its sensor recording and behavioural log."""

    subject: str
    session: int
    task: str
    fif: Path
    log: Path

    @property
    def timeline(self) -> dict:
        return {"subject": self.subject, "session": self.session, "task": self.task}


class SpanishMegFiles:
    """Resolve the released FIF and MATLAB filenames to the paper's recording IDs.

    Parameters
    ----------
    root : pathlib.Path
        SpanishBCBL release directory containing ``MEG/FIF`` and ``MEG/logs``.
    """

    excluded = frozenset(
        {
            "05_3660/230405/Emptyroom.fif",
            "05_3660/230419/block1.fif",
            "07_10038/230503/testdavid.fif",
            "07_10038/230503/testdavid-1.fif",
            "18_9228/231116/block1.fif",
            "20_11966/231122/block2.fif",
            "20_11966/231122/block2-1.fif",
            "03_11123/230327/03_11123_block1.fif",
            "04_3660/230405/Emptyroom.fif",
            "05_3660/230405/block2.fif",
            "06_10216/230502/block2.fif",
            "06_10216/230502/block3.fif",
            "8_11374/231023/block2_1.fif",
            "8_11374/231023/block2.fif",
            "09_11482/230512/block1.fif",
            "23_9948/240514/block2fail.fif",
            "23_9948/240514/block22.fif",
        }
    )

    def __init__(self, root: Path):
        self.root = Path(root) / "MEG"

    def log_path(self, subject: str, session: int, task: str) -> Path:
        if subject in {"S1", "S2"}:
            if "block1" in task:
                block = 1
            elif "block2" in task or "block3" in task:
                block = 2
            else:
                raise ValueError(f"Unknown typing block {task!r} for {subject}")
            suffix = f"-{3 - block if session == 2 else block}"
        else:
            suffix = f"_{task}"
        filename = f"{subject}-session{session}{suffix}*.mat"
        matches = list((self.root / "logs").rglob(filename))
        if not matches:
            raise FileNotFoundError(
                f"SpanishBCBL log {filename} missing under {self.root / 'logs'}"
            )
        if len(matches) != 1:
            raise ValueError(f"Ambiguous SpanishBCBL log {filename}: {matches}")
        return matches[0]

    def _record(self, path: Path) -> MegRecording | None:
        relative = path.relative_to(self.root / "FIF")
        task = path.stem.lower()
        folder, date = path.parent.parent, path.parent.name
        parts = folder.name.split("_")
        if (
            relative.as_posix() in self.excluded
            or len(parts) != 2
            or any(word in task for word in ("tapping", "-", "typing"))
        ):
            return None
        if folder.name in {"04_3660", "14_9876"}:
            return None
        subject = f"S{int(parts[0])}"
        if subject == "S13" or (subject == "S1" and task == "block2"):
            return None
        if subject == "S21" and task in {"block2", "block2_1"}:
            return None
        dates = sorted(item.name for item in folder.iterdir() if item.is_dir())
        session = dates.index(date) + 1
        if folder.name in {"08_11374", "8_11374"}:
            session = {"230508": 1, "231023": 2}[date]
        if task == "bolck2" or (subject == "S1" and task == "block3"):
            task = "block2"
        if subject == "S3" and session == 2:
            task = task.rsplit("_", 1)[-1]
        if subject in {"S18", "S20", "S21"}:
            task = task.split("_", 1)[0]
        return MegRecording(
            subject, session, task, path, self.log_path(subject, session, task)
        )

    @cached_property
    def recordings(self) -> dict[tuple[str, int, str], MegRecording]:
        index = {}
        for path in sorted((self.root / "FIF").rglob("*.fif")):
            record = self._record(path)
            if record is None:
                continue
            key = record.subject, record.session, record.task
            if key in index:
                raise ValueError(f"Multiple FIF recordings for {key}")
            index[key] = record
        return index

    def recording(self, timeline: dict) -> MegRecording:
        key = timeline["subject"], timeline["session"], timeline["task"]
        return self.recordings[key]


class Pinet2024Meg(study.Study):
    """NeuralSet study of the SpanishBCBL pooled MEG typing cohort.

    The historical study name forms part of every saved timeline identifier.
    Each typing block uses its recorded MEG trigger times and its MATLAB log
    for button identities, sentence labels and press durations.
    """

    aliases: ClassVar[tuple[str, ...]] = ("SpanishBCBL",)
    requirements: ClassVar[tuple[str, ...]] = ("huggingface_hub",)
    url: ClassVar[str] = "https://huggingface.co/datasets/bcbl190626/SpanishBCBL"
    licence: ClassVar[str] = "CC-BY-NC-4.0"
    bibtex: ClassVar[str] = ""
    description: ClassVar[str] = (
        "Noninvasive MEG recordings during Spanish sentence typing."
    )

    @cached_property
    def files(self) -> SpanishMegFiles:
        return SpanishMegFiles(self.path)

    def _download(self, overwrite: bool = False) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="bcbl190626/SpanishBCBL",
            repo_type="dataset",
            local_dir=self.path,
            allow_patterns=["MEG/*", "README.md"],
            force_download=overwrite,
        )
        self.__dict__.pop("files", None)

    def iter_timelines(self) -> Iterator[dict]:
        for record in self.files.recordings.values():
            yield record.timeline

    def _load_raw(self, timeline: dict) -> mne.io.BaseRaw:
        """Open the block lazily, including MaxShield FIF recordings."""
        raw = mne.io.read_raw_fif(
            self.files.recording(timeline).fif,
            preload=False,
            allow_maxshield=True,
            verbose=False,
        )
        meg_channels = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
        if not any(raw.info["chs"][idx]["loc"][:3].any() for idx in meg_channels):
            raw.close()
            raise ValueError(f"No MEG sensor locations for {timeline}")
        return raw

    def keyboard_log(self, timeline: dict) -> KeyboardLog:
        return KeyboardLog(self.files.recording(timeline).log)

    @staticmethod
    def acquisition_events(raw: mne.io.BaseRaw) -> pd.DataFrame:
        """Read acquisition trigger identities and their absolute recording times in seconds."""
        triggers = mne.find_events(raw, shortest_event=1)
        return pd.DataFrame(
            {"start": triggers[:, 0] / raw.info["sfreq"], "trigger": triggers[:, 2]}
        )

    def _load_timeline_events(self, timeline: dict) -> pd.DataFrame:
        log = self.keyboard_log(timeline).words().query("is_percep or pressed")
        with closing(self._load_raw(timeline)) as raw:
            acquisition = self.acquisition_events(raw)
            frequency, first_sample = raw.info["sfreq"], raw.first_samp
        meg_ids, log_ids = match_list(acquisition.trigger.values, log.trigger.values)
        if len(log) - len(log_ids) >= 650:
            raise ValueError(f"At least 650 log triggers unmatched for {timeline}")
        aligned = pd.concat(
            [
                acquisition.iloc[meg_ids].reset_index(drop=True),
                log.iloc[log_ids].drop(columns="trigger").reset_index(drop=True),
            ],
            axis=1,
        )
        filepath = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        return SpanishTypingTimeline(timeline).events(
            aligned, filepath=filepath, frequency=frequency, first_sample=first_sample
        )
