"""Read pooled keystroke training state, including checkpoints from the released model."""

import zipfile
from os import PathLike
from threading import Lock

import numpy as np
import torch
from lightning.fabric.plugins.io import TorchCheckpointIO
from numpy._core.multiarray import _reconstruct
from torchmetrics.metric import jit_distributed_available
from torchmetrics.utilities.data import dim_zero_sum

from .model import CharacterErrorRate


class KeystrokeCheckpointIO(TorchCheckpointIO):
    """Restore the decoder, optimizer, data-order cursor and random generators.

    Parameters
    ----------
    optimizer : neuraltrain.optimizers.LightningOptimizer
        The configuration used to fit this model. Lightning stored its Python
        type, the optimizer and scheduler types, and a CER metric alongside the
        tensors in the released checkpoints.
    """

    _read_lock = Lock()

    def __init__(self, optimizer):
        super().__init__()
        self.optimizer = optimizer

    def load_checkpoint(self, path, map_location="cpu", weights_only=None):
        """Restore a complete Lightning training state with PyTorch's restricted loader.

        Parameters
        ----------
        path : str, path-like or seekable binary stream
            Selected model or continuation checkpoint.
        map_location : str, torch.device or callable
            Tensor destination, using CPU before Lightning places the model.
        weights_only : bool, optional
            Lightning's deserialization setting. This reader always restricts the
            pickle types to those needed by the keystroke training state.

        Returns
        -------
        dict
            Model parameters, optimizer and scheduler state, and training progress.
        """
        allowed = {
            (CharacterErrorRate, "brain2qwerty_v1.metrics.CER"),
            jit_distributed_available,
            dim_zero_sum,
            type(self.optimizer),
            type(self.optimizer.optimizer),
            np.ndarray,
            np.dtype,
            type(np.dtype("uint32")),
            _reconstruct,
        }
        if self.optimizer.scheduler is not None:
            allowed.add(type(self.optimizer.scheduler))
        # PyTorch's allowlist is process-wide. Leave entries registered by the
        # caller in place and synchronize overlapping keystroke checkpoint reads.
        with self._read_lock:
            added = allowed.difference(torch.serialization.get_safe_globals())
            with torch.serialization.safe_globals(list(added)):
                memory_map = isinstance(path, (str, PathLike)) and zipfile.is_zipfile(
                    path
                )
                return torch.load(
                    path, map_location=map_location, weights_only=True, mmap=memory_map
                )
