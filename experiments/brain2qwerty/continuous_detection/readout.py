"""Frozen native encoder + Transformer +29 head on explicit variable token lists."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuralset.dataloader import Batch

    from ..decoder_training.model import KeystrokeDecoder


from types import SimpleNamespace

import torch

from .schedules import pack_whole_groups


def batch_for(
    neuro: torch.Tensor,
    subject_ids: torch.Tensor,
    channel_positions: torch.Tensor,
    group_id: str,
) -> SimpleNamespace:
    """Build the encoder inputs for one ordered list of grid windows.

    Parameters
    ----------
    neuro : torch.Tensor
        MEG of shape (tokens, channels, time samples).
    subject_ids, channel_positions : torch.Tensor
        Native participant indices and sensor positions, each with one row per token.
    group_id : str
        Context identifier assigned to every token in this group.

    Returns
    -------
    types.SimpleNamespace
        Native forward inputs in the batch's data and segment fields.
    """
    assert len(neuro) == len(subject_ids) == len(channel_positions) > 0
    return SimpleNamespace(
        data=dict(
            neuro=neuro, subject_id=subject_ids, channel_positions=channel_positions
        ),
        segments=[
            SimpleNamespace(trigger=SimpleNamespace(extra={"sentence_UID": group_id}))
            for _ in range(len(neuro))
        ],
    )


@torch.no_grad()
def encode(module: KeystrokeDecoder, batch: Batch | SimpleNamespace) -> torch.Tensor:
    """Extract native encoder features, checking exact agreement with the direct model call.

    Parameters
    ----------
    module : KeystrokeDecoder
        Frozen native module in evaluation mode.
    batch : neuralset.Batch or types.SimpleNamespace
        Batched MEG windows, participant IDs and sensor positions.

    Returns
    -------
    torch.Tensor
        Features of shape (tokens, embedding width) in the original token order.
    """
    assert not module.training
    native = module.forward(batch)
    direct = module.model(
        batch.data["neuro"], batch.data["subject_id"], batch.data["channel_positions"]
    )
    assert native.shape == direct.shape and torch.equal(native, direct), (
        "Native encoder-call parity failed"
    )
    assert native.ndim == 2 and torch.isfinite(native).all()
    return native


@torch.no_grad()
def decode(
    module: KeystrokeDecoder,
    embeddings: torch.Tensor,
    groups: list[dict],
    token_budget: int,
) -> dict[str, torch.Tensor]:
    """Read out each intact token group with its own bidirectional attention context.

    Parameters
    ----------
    module : KeystrokeDecoder
        Native Transformer and character head in evaluation mode.
    embeddings : torch.Tensor
        Encoder features of shape (tokens, embedding width).
    groups : list of dict
        Each group specifies a unique group_id and ordered indices into embeddings.
    token_budget : int
        Maximum number of tokens in one packet; a group must fit in a single packet.

    Returns
    -------
    dict of str to torch.Tensor
        Logits of shape (tokens in group, 29) including (0, 29) for an empty group.
    """
    assert (
        not module.training and embeddings.ndim == 2 and torch.isfinite(embeddings).all()
    )
    assert len({g["group_id"] for g in groups}) == len(groups)
    answer = {}
    for packet in pack_whole_groups(groups, token_budget):
        for group in packet:
            ids = group["indices"]
            assert len(ids) == len(set(ids)) and ids == sorted(ids)
            assert all(type(i) is int and 0 <= i < len(embeddings) for i in ids)
            if not ids:
                answer[group["group_id"]] = embeddings.new_empty((0, 29))
                continue
            value = module.sentence_logits(embeddings[ids])
            assert value.shape == (len(ids), 29) and torch.isfinite(value).all()
            answer[group["group_id"]] = value
    return answer


@torch.no_grad()
def native_sentence_parity(
    module: KeystrokeDecoder,
    batch: Batch,
    group_id: str,
) -> tuple[torch.Tensor, dict]:
    """Compare grouped and native logits for one entire keystroke sentence.

    Parameters
    ----------
    module : KeystrokeDecoder
        Frozen native decoder.
    batch : neuralset.Batch
        Retained events of one sentence in their native order.
    group_id : str
        The native sentence UID shared by the events.

    Returns
    -------
    embeddings : torch.Tensor
        Native features of shape (sentence tokens, embedding width).
    parity : dict
        Sentence length and exact encoder and logit equality results.
    """
    uids = []
    for segment in batch.segments:
        trigger = segment.trigger
        if trigger is None:
            raise ValueError("A retained keystroke segment is missing its trigger")
        uids.append(str(trigger.extra["sentence_UID"]))
    assert uids and set(uids) == {group_id}, (
        "Parity requires one complete native sentence context"
    )
    embedding = encode(module, batch)
    native = module.contextual_logits(batch, embedding)
    actual = decode(
        module,
        embedding,
        [dict(group_id=group_id, indices=list(range(len(embedding))))],
        max(1, len(embedding)),
    )[group_id]
    assert torch.equal(native, actual), (
        "Exact native Transformer/readout logit parity failed"
    )
    return embedding, dict(
        tokens=len(uids), encoder_tensor_equal=True, native_logits_bitwise_equal=True
    )


@torch.no_grad()
def packet_invariance(
    module: KeystrokeDecoder,
    embedding: torch.Tensor,
    groups: list[dict],
    max_tokens: int,
) -> dict:
    """Check that changes to packing and whole-group order preserve every group's logits.

    Parameters
    ----------
    module : KeystrokeDecoder
        Frozen native decoder.
    embedding : torch.Tensor
        Native features of shape (tokens, embedding width).
    groups : list of dict
        Group identifiers and ordered embedding row indices.
    max_tokens : int
        Largest permitted packet size in tokens.

    Returns
    -------
    dict
        Counts of empty groups and tokens, and the parity outcome.
    """
    largest = max([len(g["indices"]) for g in groups] + [1])
    first = decode(module, embedding, groups, largest)
    second = decode(module, embedding, groups, max_tokens)
    assert first.keys() == second.keys() and all(
        torch.equal(first[k], second[k]) for k in first
    )
    reverse = decode(module, embedding, list(reversed(groups)), max_tokens)
    assert all(torch.equal(first[k], reverse[k]) for k in first)
    return dict(
        status="passed",
        whole_group_packet_and_order_bitwise_invariant=True,
        empty_groups=sum(len(g["indices"]) == 0 for g in groups),
        token_counts=[len(g["indices"]) for g in groups],
    )
