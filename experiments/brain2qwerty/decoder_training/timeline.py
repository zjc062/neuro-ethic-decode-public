"""SpanishBCBL MEG keystroke, word and sentence events.

Adapted from Meta Platforms, Inc. and affiliates' Brain2Qwerty study under
CC BY-NC 4.0. See the LICENSE accompanying this package.
"""

import pandas as pd

from .keylog import clean_button


class SpanishTypingTimeline:
    """Build typed and presented events on one recording's MEG clock.

    Parameters
    ----------
    timeline : dict
        Recording identifiers with the subject, session and task fields used
        in the released trial IDs.
    """

    def __init__(self, timeline):
        self.recording_id = (
            f"{timeline['subject']}_{timeline['session']}_{timeline['task']}"
        )

    @staticmethod
    def _typed_words(keys):
        """Span each word from its first letter through its final key release."""
        words = []
        previous = "<start>"
        for (trial, word_id), group in keys.groupby(["trial_id", "word_id"]):
            if group.text.nunique() != 1:
                raise ValueError(
                    f"Conflicting word labels in trial {trial}, word {word_id}"
                )
            first, last = group.iloc[0], group.iloc[-1]
            start = first.start
            if first.button == "<space>" and len(group) > 1:
                start = group.start.iloc[1]
            previous = first.text or previous
            words.append(
                {
                    "start": start,
                    "duration": last.start + last.duration - start,
                    "type": "Word",
                    "text": previous,
                    "trial_id": trial,
                    "is_percep": False,
                    "true_sequence": first.true_sequence,
                }
            )
        return pd.DataFrame(words)

    @staticmethod
    def _sentences(events):
        """Add separate perceived and typed spans for each prompted sentence."""
        words = events.loc[events.type == "Word"]
        prompts = words.groupby("trial_id").true_sequence.first()
        events["sentence"] = events.trial_id.map(prompts)
        spans = []
        # Within each trial the typed span precedes the presented span.
        for (trial, perceived), group in words.groupby(
            ["trial_id", "is_percep"], sort=True
        ):
            first, last = group.iloc[0], group.iloc[-1]
            spans.append(
                {
                    "type": "Sentence",
                    "start": first.start,
                    "duration": last.start + last.duration - first.start,
                    "text": prompts[trial],
                    "trial_id": trial,
                    "is_percep": perceived,
                    "true_sequence": first.true_sequence,
                }
            )
        return pd.concat([events, pd.DataFrame(spans)], ignore_index=True)

    def events(self, aligned, *, filepath, frequency, first_sample):
        """Convert matched trigger rows to a NeuralSet event frame.

        Parameters
        ----------
        aligned : pandas.DataFrame
            Stimulus and typed-key events aligned to acquisition start times.
        filepath : str
            Serialized NeuralSet recording loader for the MEG signal.
        frequency : float
            Sampling frequency of the recording in Hz.
        first_sample : int
            Index of the recording's first sample in acquisition time.

        Returns
        -------
        pandas.DataFrame
            The MEG signal row and the language events with typed and presented
            labels, ordered as in the released study.
        """
        fields = [
            "start",
            "duration",
            "text",
            "trial_id",
            "is_percep",
            "true_sequence",
            "key",
        ]
        aligned = aligned.assign(text=aligned.text.fillna(" "))
        labels = aligned.is_key & aligned.key.notna() & aligned.text.ne(" ")
        keys = (
            aligned.loc[labels, fields + ["word_id"]]
            .rename(columns={"key": "button"})
            .copy()
        )
        if keys.button.eq("").any():
            raise ValueError("An aligned keystroke has an empty button label")
        keys["button"] = keys.button.map(clean_button)
        keys["type"] = "Keystroke"
        presented = (
            aligned.loc[aligned.is_percep, fields]
            .rename(columns={"key": "button"})
            .copy()
        )
        presented["type"] = "Word"

        parts = [self._typed_words(keys), keys.drop(columns="word_id"), presented]
        language = pd.concat(parts, ignore_index=True)
        keep = ~(
            (language.type.eq("Word") & language.text.eq("")) | language.duration.le(0)
        )
        language = self._sentences(language.loc[keep].copy())
        language["language"] = "spanish"
        signal = {
            "type": "Meg",
            "start": first_sample / frequency,
            "frequency": frequency,
            "filepath": filepath,
        }
        frame = pd.concat([pd.DataFrame([signal]), language], ignore_index=True)
        frame["sentence_UID"] = frame.trial_id.astype(str) + "_" + self.recording_id
        frame.loc[frame.type.ne("Meg"), "modality"] = "typed"
        return frame
