"""Electrode selection and HDF5 reads for Brain Treebank movie recordings.

Adapted from Neuroprobe, copyright 2025 Andrii Zahorodnii, collaborators and
contributors. Distributed under the accompanying MIT license.
"""

import json
from pathlib import Path

import h5py
import torch

from .selection import load_selection


class BrainTreebankSubject:
    """Read movie recordings in the participant's published Lite contact order.

    Parameters
    ----------
    subject_id : int
        Brain Treebank participant number.
    data_dir : str or Path
        Directory containing subject HDF5 recordings and electrode metadata.
    cache : bool
        Keep selected contact traces in memory between reads.
    dtype : torch.dtype
        Data type for signal tensors.
    selection : path-like or dict, optional
        Movie and contact selection file or its parsed contents. The published
        Neuroprobe Lite selection is used by default.
    """

    def __init__(
        self, subject_id, data_dir, cache=False, dtype=torch.float32, selection=None
    ):
        self.subject_id = subject_id
        self.data_dir = Path(data_dir)
        self.cache = cache
        self.dtype = dtype

        label_file = (
            self.data_dir
            / "electrode_labels"
            / f"sub_{subject_id}"
            / "electrode_labels.json"
        )
        labels = [
            label.replace("*", "").replace("#", "")
            for label in json.loads(label_file.read_text())
        ]
        self._keys = {label: f"electrode_{index}" for index, label in enumerate(labels)}
        self.selection = load_selection(selection)
        self.electrode_labels = list(self.selection["electrodes"][str(subject_id)])
        self._files = {}
        self._cached = {}

    def _read(self, recording, start, stop):
        traces = torch.empty((len(self.electrode_labels), stop - start), dtype=self.dtype)
        data = recording["data"]
        for index, label in enumerate(self.electrode_labels):
            traces[index] = torch.from_numpy(data[self._keys[label]][start:stop])
        return traces

    def load_neural_data(self, trial_id, cache_window_from=None, cache_window_to=None):
        """Open a recording or cache the requested half-open sample interval."""
        path = self.data_dir / f"sub_{self.subject_id}_trial{trial_id:03}.h5"
        if not self.cache:
            if trial_id not in self._files:
                self._files[trial_id] = h5py.File(path, "r")
            return

        start = 0 if cache_window_from is None else cache_window_from
        if trial_id in self._cached:
            first, traces, length = self._cached[trial_id]
            stop = length if cache_window_to is None else cache_window_to
            if first <= start and stop <= first + traces.shape[1]:
                return
        with h5py.File(path, "r") as recording:
            length = len(recording["data"][self._keys[self.electrode_labels[0]]])
            stop = length if cache_window_to is None else cache_window_to
            self._cached[trial_id] = (start, self._read(recording, start, stop), length)

    def get_all_electrode_data(self, trial_id, window_from=None, window_to=None):
        """Return a contact-by-sample tensor for a movie interval."""
        start = 0 if window_from is None else window_from
        if self.cache:
            if trial_id not in self._cached:
                self.load_neural_data(trial_id)
            first, traces, length = self._cached[trial_id]
            stop = length if window_to is None else window_to
            if start < first or stop > first + traces.shape[1]:
                self.load_neural_data(trial_id)
                first, traces, _ = self._cached[trial_id]
            return traces[:, start - first : stop - first]

        self.load_neural_data(trial_id)
        recording = self._files[trial_id]
        if window_to is None:
            window_to = len(recording["data"][self._keys[self.electrode_labels[0]]])
        return self._read(recording, start, window_to)

    def clear_neural_data_cache(self, trial_id=None):
        """Release cached samples and close open recordings for one or all trials."""
        trials = (
            (set(self._files) | set(self._cached)) if trial_id is None else (trial_id,)
        )
        for trial in trials:
            self._cached.pop(trial, None)
            recording = self._files.pop(trial, None)
            if recording is not None:
                recording.close()
