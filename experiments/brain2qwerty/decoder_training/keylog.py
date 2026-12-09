"""Read SpanishBCBL presentation and keyboard records from MATLAB logs.

The typing conventions are adapted from Brain2Qwerty v1, copyright Meta
Platforms, Inc. and affiliates. See the accompanying CC BY-NC 4.0 LICENSE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

_ACCENTS = str.maketrans("áéíóúüñ", "aeiouun")
_PUNCTUATION = str.maketrans("", "", ",.!?;:-_")
_BUTTONS = {
    " ": "<space>",
    "\xa0": "<space>",
    "\r": "<return>",
    "\b": "<backspace>",
    "à": "a",
    "ñ": "n",
}
_SPECIAL = frozenset('º»¼þ¡\x14ü¢ý¤¿."û\t[]')


def clean_button(char: str) -> str:
    """Map a recorded key to its SpanishBCBL decoder label."""
    if char.isnumeric():
        return "<number>"
    if char in _SPECIAL:
        return "<special>"
    return _BUTTONS.get(char, char)


def _sentence(text: str) -> str:
    text = " ".join(text.lower().translate(_ACCENTS).split()).replace("\ufeff", "")
    if "jugador" in text:
        text = text.replace("la pelota", "la pelot")
    if "los ninos mayores acaba la escuela" in text:
        text = "los ninos mayores acaban la escuela"
    return text.translate(_PUNCTUATION)


class KeyboardLog:
    """Behavioural events from one SpanishBCBL recording block.

    Parameters
    ----------
    path : str or pathlib.Path
        MATLAB file containing the block's ``pr_trials`` structure. Log onset
        times are in seconds on the stimulus computer's clock.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _keypresses(transitions):
        """Pair presses with their release, keeping unclosed presses at zero duration."""
        pending = {}
        events = []
        for code, pressed, time, trial_id, sentence in transitions:
            if pd.isna(pressed):
                raise ValueError("Missing press/release flag in keyboard log")
            code_id = int(code) if pd.notna(code) else code
            if code_id == 13 or pressed:
                key = chr(code_id).lower() if pd.notna(code_id) else code_id
                event = {
                    "trial_id": trial_id,
                    "time": time,
                    "duration": 0.0,
                    "pressed": bool(pressed),
                    "key": key,
                    "trigger": code,
                    "is_percep": False,
                    "is_key": True,
                    "stim": np.nan,
                    "true_sequence": sentence,
                }
                if code_id == 13:
                    events.append(event)
                else:
                    if code_id in pending:
                        events.append(pending.pop(code_id))
                    pending[code_id] = event
            elif code_id in pending:
                event = pending.pop(code_id)
                event["duration"] = time - event["time"]
                events.append(event)
        return events + list(pending.values())

    def read(self) -> pd.DataFrame:
        """Return the chronological presentations and keypresses with durations in seconds."""
        payload = loadmat(self.path, variable_names=["pr_trials"], squeeze_me=True)[
            "pr_trials"
        ]
        cues = [_sentence(s) for s in payload["sequence"].item()]
        transitions = (
            (row["Keycode"], row["Pressed"], row["Time"], number, cues[number])
            for number, trial in enumerate(payload["key"].item())
            if np.asarray(trial).dtype.names
            # A single event is a scalar MATLAB struct. Keeping its boxed time
            # preserves the release's ordering of simultaneous keypresses.
            for row in ((trial,) if trial.ndim == 0 else trial)
        )
        events = self._keypresses(transitions)
        for number, trial in enumerate(payload["rsvp"].item()):
            if not np.asarray(trial).dtype.names:
                continue
            for row in np.atleast_1d(trial):
                word = (
                    row["stim"]
                    .lower()
                    .translate(_ACCENTS)
                    .encode("ascii", "ignore")
                    .decode()
                )
                events.append(
                    {
                        "trial_id": number,
                        "time": float(row["t"]),
                        "duration": 0.0,
                        "pressed": True,
                        "key": np.nan,
                        "trigger": 10.0,
                        "is_percep": True,
                        "is_key": False,
                        "stim": word,
                        "true_sequence": cues[number],
                    }
                )
        frame = pd.DataFrame(events).sort_values("time", ignore_index=True)
        times = frame.time.to_numpy(dtype=float)
        intervals = np.diff(times, append=times[-1])
        frame.loc[frame.is_percep, "duration"] = intervals[frame.is_percep]
        return frame

    def words(self) -> pd.DataFrame:
        """Align the displayed words and typed characters within each trial.

        Returns
        -------
        pandas.DataFrame
            The log in recording order with the assigned word, word and character
            indices, left-hand flag and fraction of unmatched characters per trial.
            Spaces belong to the following word and have no character index.
        """
        from neuralset.utils import match_list

        frame = self.read()
        images = frame[frame.is_percep]
        first_trial = images[images.trial_id == images.trial_id.iloc[0]]
        if len(first_trial) > 1:
            if len(first_trial) != len(first_trial.true_sequence.iloc[0].split(" ")):
                raise ValueError(
                    "First trial has a different number of words and presentation events"
                )
            frame.loc[images.index, "text"] = images.stim.str.lower()
            frame.loc[images.index, "word_id"] = images.groupby("trial_id").cumcount()
        else:
            frame.loc[images.index, "text"] = images.true_sequence.str.lower()
            frame["word_id"] = np.nan
        frame["dropped_char_per"] = 0.0
        for _, trial in frame.groupby("trial_id"):
            cues = trial.loc[trial.is_percep, "text"].to_numpy()
            if len(cues) == 1:
                cues = np.array(cues[0].split())
            presented = " ".join(cues)
            keys = trial[trial.is_key & trial.pressed & ~trial.key.isin(["\b", "\r"])]
            typed = "".join(keys.key)
            word_at = np.cumsum([char == " " for char in presented])
            ref, typed_idx = match_list(list(map(ord, presented)), list(map(ord, typed)))
            frame.loc[keys.index[typed_idx], "word_id"] = word_at[ref]
            frame.loc[keys.index[typed_idx], "text"] = cues[word_at[ref]]
            unmatched = np.setdiff1d(np.arange(len(typed)), typed_idx)
            frame.loc[trial.index, "dropped_char_per"] = len(unmatched) / (
                len(typed) + 1e-8
            )
            for j in unmatched:
                row = keys.index[j]
                if j == 0:
                    frame.at[row, "text"] = "FAILED"
                else:
                    frame.loc[row, ["text", "word_id"]] = frame.loc[
                        row - 1, ["text", "word_id"]
                    ]
        letters = frame[frame.is_key & (frame.key != " ")]
        grouped = letters.groupby(["trial_id", "word_id"])
        frame["char_id"] = None
        for _, group in grouped:
            frame.loc[group.index, "char_id"] = range(len(group))
        frame["is_left_key"] = frame.key.map(
            lambda k: isinstance(k, str) and k.lower() in "qwertasdfgzxcv"
        )
        frame["trigger"] = frame.trigger.astype(float)
        return frame
