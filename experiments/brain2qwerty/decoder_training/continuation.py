"""Resume native sentence-grouped batches at their committed cursor."""

import random

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader


def rng_state() -> dict:
    """Capture Python, NumPy and Torch generator states for exact continuation.

    Returns
    -------
    dict
        Process-local RNG states and one state per active CUDA device.
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    """Restore generator states saved with the native training checkpoint.

    Parameters
    ----------
    state : dict
        Python, NumPy, Torch and CUDA states from the completed training batch.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class CursorBatchSampler:
    """Resume the native sentence sampler at the last committed batch.

    Parameters
    ----------
    original : torch.utils.data.BatchSampler
        Native sampler over the pooled TRAIN split.
    """

    def __init__(self, original):
        self.original = original
        self.committed = 0
        self.resume_pending = False

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        start = self.committed if self.resume_pending else 0
        self.resume_pending = False
        if start >= len(self):
            start = 0
        self.committed = start
        for index, batch in enumerate(self.original):
            if index >= start:
                yield batch


class ResumableLoader(DataLoader):
    """Lightning's native stateful-loader interface, with no worker prefetch.

    Parameters
    ----------
    original : torch.utils.data.DataLoader
        Native TRAIN loader. The cursor advances when an optimizer batch completes.
    """

    def __init__(self, original):
        cursor = CursorBatchSampler(original.batch_sampler)
        super().__init__(
            original.dataset,
            batch_sampler=cursor,
            collate_fn=original.collate_fn,
            num_workers=0,
            pin_memory=original.pin_memory,
        )
        self.cursor = cursor
        self.native_sampler = original.sampler

    def state_dict(self):
        return {
            "completed_batches": self.cursor.committed,
            "native_sampler_epoch": getattr(self.native_sampler, "epoch", 0),
            "full_batch_count": len(self),
        }

    def load_state_dict(self, state):
        if state["full_batch_count"] != len(self):
            raise ValueError("Resume batch count changed")
        self.cursor.committed = state["completed_batches"]
        self.cursor.resume_pending = True
        if hasattr(self.native_sampler, "set_epoch"):
            self.native_sampler.set_epoch(state["native_sampler_epoch"])


class TrainingState(pl.Callback):
    """Restore RNG, epoch and dataloader position alongside Lightning state.

    Parameters
    ----------
    loader : ResumableLoader
        Single-worker TRAIN loader whose cursor counts completed optimizer
        batches. Checkpoints are saved at epoch boundaries by ModelCheckpoint.
    """

    def __init__(self, loader):
        self.loader = loader
        self.pending_rng = None
        self.epoch_boundary = False

    def on_load_checkpoint(self, trainer, module, checkpoint):
        state = checkpoint["m02_continuation"]
        self.loader.load_state_dict(state["data_order"])
        self.pending_rng = state["rng"]
        self.epoch_boundary = self.loader.cursor.committed >= len(self.loader)

    def on_save_checkpoint(self, trainer, module, checkpoint):
        checkpoint["m02_continuation"] = {
            "rng": rng_state(),
            "data_order": self.loader.state_dict(),
            "global_step": trainer.global_step,
            "epoch": trainer.current_epoch,
        }

    def on_train_epoch_start(self, trainer, module):
        self.loader.native_sampler.set_epoch(trainer.current_epoch)

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if self.pending_rng is not None:
            restore_rng(self.pending_rng)
            if self.epoch_boundary:
                iter(self.loader)
            self.pending_rng = None

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.loader.cursor.committed += 1
