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
        if policy != dict(
            nperseg=512, poverlap=0.75, window="hann", max_frequency=150, min_frequency=0
        ):
            raise ValueError(
                "Expected the Neuroprobe Lite 512-sample Hann movie STFT settings"
            )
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
            Complex coefficients for 17 time bins and 38 frequencies (0–148 Hz).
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
            window = torch.hann_window(512, device=values.device, dtype=values.dtype)
            frequencies = torch.fft.rfftfreq(
                512, d=1.0 / 2048, device=values.device, dtype=values.dtype
            )
            self._windows[key] = window, (frequencies >= 0) & (frequencies <= 150)
        window, frequency_mask = self._windows[key]
        coefficients = torch.stft(
            values,
            n_fft=512,
            hop_length=128,
            win_length=512,
            window=window,
            return_complex=True,
            normalized=False,
            center=True,
            pad_mode="reflect",
        )
        selected = coefficients[:, frequency_mask]
        return selected.reshape(voltage.shape[0], len(self.contacts), 38, 17).transpose(
            2, 3
        )

    def magnitude(self, raw, laplacian=False):
        """Compute raw or Laplacian magnitudes in the same layout as `complex`."""
        voltage = self.rereference(raw) if laplacian else raw
        return self.complex(voltage).abs()
