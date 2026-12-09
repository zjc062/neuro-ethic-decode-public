"""Neuroprobe Lite contact referencing and magnitude spectra for movie epochs.

Adapted from Neuroprobe's MIT-licensed examples/eval_utils.py. The contact
neighborhood follows the BrainBERT convention (Wang et al., 2023).
"""

import torch


class MovieSpectrum:
    """Extract spectra in a single movie fold's contact order.

    Parameters
    ----------
    contacts : sequence of str
        Names of voltage channels in recording order. Each ends in a contact
        number identifying its position on the electrode shaft.
    parameters : dict
        Movie STFT settings under the ``stft`` key.

    Attributes
    ----------
    contacts : tuple of str
        Ordered labels on the contact axis of every output.
    """

    def __init__(self, contacts, parameters):
        self.contacts = tuple(contacts)
        positions = {}
        for index, label in enumerate(self.contacts):
            shaft = label.rstrip("0123456789")
            number = int(label[len(shaft) :])
            positions[shaft, number] = index
        if len(positions) != len(self.contacts):
            raise ValueError("Movie spectra require distinct contact positions")

        # Group contacts by neighbor count to apply each mean in one operation.
        groups = {1: [], 2: []}
        for (shaft, number), center in positions.items():
            neighbors = [
                positions[shaft, adjacent]
                for adjacent in (number + 1, number - 1)
                if (shaft, adjacent) in positions
            ]
            if neighbors:
                groups[len(neighbors)].append((center, neighbors))
        self._neighbor_groups = [tuple(zip(*group)) for group in groups.values() if group]
        policy = parameters["stft"]
        self.n_fft = policy["nperseg"]
        if not isinstance(self.n_fft, int) or not 1 <= self.n_fft <= 2048:
            raise ValueError("nperseg must be between 1 and the epoch length of 2048")
        overlap = policy["poverlap"]
        if not 0 <= overlap < 1:
            raise ValueError("STFT overlap must be in [0, 1)")
        self.hop = self.n_fft - round(self.n_fft * overlap)
        if self.hop < 1:
            raise ValueError("STFT overlap must leave at least one sample per hop")
        windows = {"hann": torch.hann_window, "hamming": torch.hamming_window}
        if policy["window"] not in windows:
            raise ValueError(f"Unsupported movie STFT window: {policy['window']!r}")
        self._make_window = windows[policy["window"]]
        self.min_frequency = policy["min_frequency"]
        self.max_frequency = policy["max_frequency"]
        if not 0 <= self.min_frequency <= self.max_frequency <= 1024:
            raise ValueError("STFT frequency range must lie between 0 and 1024 Hz")
        self._windows = {}
        self._neighbors = {}

    def rereference(self, raw):
        """Subtract neighboring contacts' mean voltages, retaining isolated contacts.

        Parameters
        ----------
        raw : torch.Tensor
            Voltage shaped (contacts, samples) or (batch, contacts, samples).

        Returns
        -------
        torch.Tensor
            Referenced voltage with the same shape, dtype and channel order.
        """
        if raw.ndim not in (2, 3) or raw.shape[-2] != len(self.contacts):
            raise ValueError("Movie voltage channels must match the selected contacts")
        if raw.device not in self._neighbors:
            self._neighbors[raw.device] = [
                (
                    torch.tensor(centers, device=raw.device),
                    torch.tensor(neighbors, device=raw.device),
                )
                for centers, neighbors in self._neighbor_groups
            ]
        referenced = raw.clone()
        for centers, neighbors in self._neighbors[raw.device]:
            referenced[..., centers, :] = raw[..., centers, :] - raw[
                ..., neighbors, :
            ].mean(dim=-2)
        return referenced

    def complex(self, voltage):
        """Return complex coefficients in (batch, contacts, time, frequency) order.

        Parameters
        ----------
        voltage : torch.Tensor
            One or more epochs with trailing axes (contacts, 2048 samples at
            2048 Hz). Epochs are converted to float32 before the transform.

        Returns
        -------
        torch.Tensor
            Complex coefficients over the selected time and frequency bins.
        """
        if voltage.ndim == 2:
            voltage = voltage.unsqueeze(0)
        if voltage.ndim != 3 or voltage.shape[1:] != (len(self.contacts), 2048):
            raise ValueError(
                "Expected one-second movie epochs in the selected contact order"
            )
        values = voltage.to(dtype=torch.float32).reshape(-1, 2048)
        key = (values.device, values.dtype)
        if key not in self._windows:
            window = self._make_window(
                self.n_fft, device=values.device, dtype=values.dtype
            )
            frequencies = torch.fft.rfftfreq(
                self.n_fft, d=1.0 / 2048, device=values.device, dtype=values.dtype
            )
            mask = (frequencies >= self.min_frequency) & (
                frequencies <= self.max_frequency
            )
            if not mask.any():
                raise ValueError("No STFT bins fall within the selected frequency range")
            self._windows[key] = window, mask
        window, frequency_mask = self._windows[key]
        coefficients = torch.stft(
            values,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=window,
            return_complex=True,
            normalized=False,
            center=True,
            pad_mode="reflect",
        )
        selected = coefficients[:, frequency_mask]
        return selected.reshape(*voltage.shape[:2], *selected.shape[1:]).transpose(2, 3)

    def magnitude(self, raw, laplacian=False):
        """Compute raw or Laplacian magnitudes in the same layout as `complex`."""
        voltage = self.rereference(raw) if laplacian else raw
        return self.complex(voltage).abs()
