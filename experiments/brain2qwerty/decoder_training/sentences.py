# Adapted from Brain2Qwerty. Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: CC-BY-NC-4.0. See LICENSE in this directory.
"""Sentence and keystroke events for the pooled SpanishBCBL typing experiment."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
from pydantic import Field
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from neuralset.events.study import EventsTransform

from . import read_settings


class SpanishBCBLPreprocessing(EventsTransform):
    """Build one presentation and an ordered set of key IDs per typed sentence.

    Participant indices follow the order of first appearance after the
    exclusion of controls and merging of repeated participant recordings.
    Sentence and key IDs retain the original recording and trial.
    """

    participant_aliases: dict[str, str] = Field(
        default_factory=lambda: read_settings()["participant_aliases"]
    )

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        excluded = {
            f"Pinet2024Meg/S{sid}"
            for sid in ("11122024", "12122024", "26112024", "27112024", "28112024", "23")
        }
        keep = ~events["trial_id"].isin([0, 1]) & ~events["subject"].isin(excluded)
        frame = events.loc[keep].copy()
        subject_map = {
            f"Pinet2024Meg/{source}": f"Pinet2024Meg/{person}"
            for source, person in self.participant_aliases.items()
        }
        frame["subject"] = pd.factorize(frame["subject"].replace(subject_map))[0]
        frame["type"] = frame["type"].replace(
            {"Button": "Keystroke", "DetectedButton": "Keystroke"}
        )
        if "sentence_UID" not in frame:
            frame["sentence_UID"] = (
                frame["trial_id"].astype(str) + "_" + frame["timeline"]
            )
        excluded_trial = "65.0_Pinet2024Meg_subject-S1_session-1_task-block1"
        frame = frame.loc[frame["sentence_UID"] != excluded_trial].copy()

        is_key = frame["type"] == "Keystroke"
        acquisition_order = is_key.groupby(frame["sentence_UID"]).cumsum()
        frame["button_unique_id"] = (
            frame["sentence_UID"] + "_" + acquisition_order.astype(str)
        ).where(is_key)
        frame.loc[~is_key, "sentence"] = np.nan
        keys = frame.loc[is_key]
        if keys["button_unique_id"].duplicated().any():
            raise ValueError("Repeated keystroke identity in the SpanishBCBL recordings")
        by_sentence = keys.groupby("sentence_UID", sort=False)
        presentations = keys.drop_duplicates("sentence_UID").copy()
        presentations["type"] = "Sentence"
        presentations["start"] = presentations["sentence_UID"].map(
            by_sentence["start"].min()
        )
        presentations["stop"] = presentations["sentence_UID"].map(
            by_sentence["stop"].max()
        )
        presentations["duration"] = presentations["stop"] - presentations["start"]
        cues = keys.drop_duplicates("sentence_UID", keep="last").set_index("sentence_UID")
        presentations["text"] = presentations["sentence_UID"].map(cues["sentence"])
        frame = pd.concat(
            [frame.loc[frame["type"] != "Sentence"], presentations], ignore_index=True
        )

        typed = by_sentence["button"].agg("".join)
        for token, character in (("<special>", "@"), ("<space>", " "), ("<number>", "9")):
            typed = typed.str.replace(token, character, regex=False)
        sentence_events = frame["type"].isin(["Keystroke", "Sentence"])
        frame["sentence_typed"] = frame["sentence_UID"].map(typed).where(sentence_events)
        ordered_keys = frame.loc[frame["type"] == "Keystroke"].sort_values("start")
        ordinal = ordered_keys.groupby("sentence_UID").cumcount().add(1)
        if len(ordered_keys):
            frame.loc[ordered_keys.index, "button_UID"] = (
                ordered_keys["sentence_UID"] + "_button_" + ordinal.astype(str)
            )
        return frame.drop(
            columns=[
                "word_id",
                "word_index",
                "trigger",
                "time",
                "pressed",
                "key",
                "is_key",
                "stim",
                "char_id",
                "is_left_key",
                "dropped_char_per",
                "context",
            ],
            errors="ignore",
        )


class Brain2QwertyV1Splitter(EventsTransform):
    """Keep related cues in one split while allocating the requested keystroke counts.

    Attributes
    ----------
    splitting_ratios : tuple of float
        Fractions allocated to training, validation and held-out testing.
    seed : int
        Random seed for the ordering of sentence groups before allocation.
    threshold : float
        Two cues belong to the same group when connected by a chain of pairs
        whose TF-IDF cosine similarities exceed this value.
    """

    splitting_ratios: tuple = (0.8, 0.1, 0.1)
    seed: int = 1
    threshold: float = 0.5

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        cues = events.loc[events["type"] == "Keystroke", "sentence"]
        unique = cues.unique()
        embeddings = TfidfVectorizer().fit_transform(unique)
        similar = cosine_similarity(embeddings) > self.threshold
        n_groups, membership = connected_components(similar, directed=False)
        groups = [unique[membership == group] for group in range(n_groups)]
        # The original training run also seeds the Python RNG at this point.
        random.seed(self.seed)
        random.shuffle(groups)

        training = int(len(cues) * self.splitting_ratios[0])
        validation = int(len(cues) * self.splitting_ratios[1])
        capacity = {
            "train": training,
            "val": validation,
            "test": len(cues) - training - validation,
        }
        counts = cues.value_counts()
        assignment = {}
        for group in groups:
            size = int(counts.loc[group].sum())
            split = "test"
            for candidate, remaining in capacity.items():
                if size <= remaining:
                    split = candidate
                    capacity[split] -= size
                    break
            assignment.update(dict.fromkeys(group, split))
        return events.assign(split=events["sentence"].map(assignment))
