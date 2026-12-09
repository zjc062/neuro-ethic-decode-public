"""Class-balanced movie trials and cross-session splits from Neuroprobe Lite.

The event ordering, binary labels and split policy follow the MIT-licensed
Neuroprobe benchmark. See the accompanying LICENSE.
"""

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, Subset

from .selection import load_selection
from .subject import BrainTreebankSubject

TRANSCRIPT_FIELDS = {
    "speech": (),
    "word_part_speech": ("pos", "text"),
    "gpt2_surprisal": ("gpt2_surprisal",),
}


class MovieTrial(Dataset):
    """One participant's class-balanced epochs during one movie.

    Parameters
    ----------
    subject : BrainTreebankSubject
        Recording with the Lite electrodes selected in benchmark order.
    trial_id : int
        Movie session for this participant.
    task : {"word_part_speech", "gpt2_surprisal", "speech"}
        Binary target determining which words or nonverbal intervals are used.

    Attributes
    ----------
    all_words_df : pandas.DataFrame
        Aligned words, sample indices and transcript fields used by this task.
    nonverbal_df : pandas.DataFrame or None
        Aligned nonspeech events for the speech detection task.
    label_indices : dict of int to numpy.ndarray
        Original table positions sampled for each class, in increasing order.
        Even dataset positions draw from class 1, odd positions from class 0.
    """

    n_classes = 2

    def __init__(self, subject, trial_id, task):
        self.subject = subject
        self.subject_id = subject.subject_id
        self.trial_id = trial_id
        self.eval_name = task
        self.movie_name = subject.selection["movies"][str(self.subject_id)][str(trial_id)]
        sampling = subject.selection["event_sampling"]
        alignment = subject.data_dir / "braintreebank_features_time_alignment"
        prefix = f"subject{self.subject_id}_trial{trial_id}"
        if task not in TRANSCRIPT_FIELDS:
            raise ValueError(f"Unknown Brain Treebank movie task {task!r}")
        columns = {"original_index", "est_idx", "start", "end", *TRANSCRIPT_FIELDS[task]}
        self.all_words_df = pd.read_csv(
            alignment / f"{prefix}_words_df.csv", usecols=lambda column: column in columns
        )
        missing = [
            column
            for column in TRANSCRIPT_FIELDS[task]
            if column not in self.all_words_df
        ]
        if missing:
            transcript = pd.read_csv(
                subject.data_dir / "transcripts" / self.movie_name / "features.csv",
                usecols=["Unnamed: 0", *missing],
            ).set_index("Unnamed: 0")
            for column in missing:
                self.all_words_df[column] = self.all_words_df["original_index"].map(
                    transcript[column]
                )

        self.nonverbal_df = None
        if task == "speech":
            self.nonverbal_df = pd.read_csv(
                alignment / f"{prefix}_nonverbal_df.csv", usecols=["est_idx"]
            )
            positives = np.arange(len(self.all_words_df))
            negatives = np.arange(len(self.nonverbal_df))
        elif task == "word_part_speech":
            pos = self.all_words_df["pos"].to_numpy()
            positives = np.flatnonzero(pos == "VERB")
            negatives = np.flatnonzero(pos == "NOUN")
        else:
            values = self.all_words_df["gpt2_surprisal"].to_numpy()
            # The native percentile is the fraction strictly below each value.
            # A missing value compares false against every element.
            ranks = np.searchsorted(np.sort(values), values, side="left")
            ranks[pd.isna(values)] = 0
            fractions = ranks / len(values)
            low, high = sampling["surprisal_quantiles"]
            if not 0 <= low < high <= 1:
                raise ValueError("Surprisal quantiles must increase between zero and one")
            positives = np.flatnonzero(fractions > high)
            negatives = np.flatnonzero(fractions < low)

        count = min(len(positives), len(negatives), sampling["max_per_class"])
        if count <= 0:
            raise ValueError(
                f"No balanced {task} events for subject {self.subject_id}, trial {trial_id}"
            )
        # Each trial starts the published sampling sequence, drawing positives first.
        rng = np.random.RandomState(sampling["seed"])
        self.label_indices = {
            label: np.sort(rng.choice(indices, size=count, replace=False))
            for label, indices in ((1, positives), (0, negatives))
        }
        self._onsets = {
            1: self.all_words_df["est_idx"].to_numpy()[self.label_indices[1]],
            0: (self.nonverbal_df if task == "speech" else self.all_words_df)[
                "est_idx"
            ].to_numpy()[self.label_indices[0]],
        }
        self._start = min(int(x.min()) for x in self._onsets.values())
        self._stop = max(int(x.max()) for x in self._onsets.values()) + 2048

    def __len__(self):
        return self.n_classes * len(self.label_indices[1])

    def _position(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        label = (index + 1) % self.n_classes
        rank = index // self.n_classes
        return label, int(self.label_indices[label][rank]), int(self._onsets[label][rank])

    def event(self, index):
        """Return the recording and transcript identity for a balanced epoch.

        Parameters
        ----------
        index : int
            Epoch position in the complete, class-balanced movie trial.

        Returns
        -------
        dict
            Sample ID, recording position, binary label and word timing.
            Nonspeech intervals have no word onset or transcript index.
        """
        label, row, onset = self._position(index)
        nonverbal = self.eval_name == "speech" and label == 0
        kind = "nonverbal" if nonverbal else "word"
        return {
            "sample_id": f"s{self.subject_id}:t{self.trial_id}:{kind}:{row}:at{onset}",
            "subject": self.subject_id,
            "trial": self.trial_id,
            "native_index": int(index),
            "row_index": row,
            "label": int(label),
            "start_sample": onset,
            "word_start": None
            if nonverbal
            else float(self.all_words_df["start"].iat[row]),
            "original_index": None
            if nonverbal
            else int(self.all_words_df["original_index"].iat[row]),
        }

    def __getitem__(self, index):
        label, _, onset = self._position(index)
        self.subject.load_neural_data(self.trial_id, self._start, self._stop)
        return self.subject.get_all_electrode_data(
            self.trial_id, onset, onset + 2048
        ), label


class CrossSessionFold:
    """One held-out movie and its training, validation and test epochs.

    Parameters
    ----------
    subject_id : int
        Brain Treebank Lite participant with recordings from two movies.
    trial : int
        Held-out movie to divide into validation and test epochs.
    task : str
        Binary target accepted by :class:`MovieTrial`.
    data_dir : str or pathlib.Path
        Directory containing Brain Treebank recordings and aligned event tables.
    cache : bool
        Load selected contact intervals into memory on first access.
    selection : path-like or dict, optional
        Movie and contact selection file or its parsed contents. The published
        Neuroprobe Lite selection is used by default.

    Attributes
    ----------
    subject : BrainTreebankSubject
        Participant recording shared across the two movies.
    train : MovieTrial
        All balanced epochs from the participant's other Lite movie.
    val, test : torch.utils.data.Subset
        First and second halves of the held-out movie in benchmark order.
    """

    def __init__(self, subject_id, trial, task, data_dir, cache=False, selection=None):
        settings = load_selection(selection)
        movies = settings["movies"].get(str(subject_id), {})
        if str(trial) not in movies:
            raise ValueError(
                f"Subject {subject_id}, trial {trial} is outside Neuroprobe Lite"
            )
        if len(movies) != 2:
            raise ValueError(
                "Cross-session evaluation requires two movies per participant"
            )
        train_trial = next(int(other) for other in movies if int(other) != trial)
        self.subject = BrainTreebankSubject(
            subject_id, data_dir, cache=cache, selection=settings
        )
        self.train = MovieTrial(self.subject, train_trial, task)
        held_out = MovieTrial(self.subject, trial, task)
        midpoint = len(held_out) // 2
        self.val = Subset(held_out, range(midpoint))
        self.test = Subset(held_out, range(midpoint, len(held_out)))
