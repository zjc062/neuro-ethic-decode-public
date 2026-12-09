"""Fit fixed-budget event heads and the matched perception-timing prior."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def positive_class_weight(negative_count: int, positive_count: int) -> float:
    """Calculate the class weight on retained FIT rows.

    Parameters
    ----------
    negative_count, positive_count : int
        Counts of negative and positive FIT grid rows.

    Returns
    -------
    float
        Ratio of negative to positive FIT examples.
    """
    assert type(negative_count) is int and type(positive_count) is int
    assert negative_count > 0 and positive_count > 0
    return negative_count / positive_count


def fit_heads(
    embeddings: ArrayLike,
    timing: ArrayLike,
    targets: ArrayLike,
    fit_mask: ArrayLike,
    cfg: dict,
) -> dict:
    """Fit neural-plus-timing and timing-only logistic heads on identical FIT support.

    Parameters
    ----------
    embeddings : array-like
        Frozen encoder vectors, shape (n_grid_rows, embedding_width).
    timing : array-like
        Perception-onset features, shape (n_grid_rows, 10).
    targets : array-like
        Binary observed-press labels, shape (n_grid_rows,).
    fit_mask : array-like
        Mask selecting FIT rows after excluding overlapping DEV windows.
    cfg : dict
        Fixed number of updates, learning rate and AdamW settings.

    Returns
    -------
    dict
        Per-head FIT standardization, coefficients, intercept and loss history.
    """
    import numpy as np
    import torch

    assert torch.get_num_threads() == cfg["cpu_threads"]
    x = np.asarray(embeddings, dtype=np.float64)
    t = np.asarray(timing, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    keep = np.asarray(fit_mask, dtype=bool)
    assert (
        x.ndim == t.ndim == 2
        and t.shape[1] >= 2
        and len(x) == len(t) == len(y) == len(keep)
    )
    assert np.isfinite(x).all() and np.isfinite(t).all() and set(y.tolist()) <= {0.0, 1.0}
    assert keep.any() and set(y[keep].tolist()) == {0.0, 1.0}
    frozen = cfg
    assert frozen["steps"] > 0 and frozen["initialization"] == "all_zero"
    target = torch.from_numpy(y[keep])
    positive_weight = positive_class_weight(
        int((target == 0).sum()), int((target == 1).sum())
    )
    answer = {}
    for arm, values in [
        ("neural_plus_timing", np.concatenate([x, t], axis=1)),
        ("timing_only", t),
    ]:
        # Each arm gets its own FIT-only affine fit. Shared timing columns have
        # identical support and hence equal parameters; no DEV/VAL fit access.
        selected = values[keep]
        mean = selected.mean(axis=0)
        scale = selected.std(axis=0)
        scale[scale == 0] = 1.0
        features = torch.from_numpy((selected - mean) / scale)
        weight = torch.nn.Parameter(torch.zeros(features.shape[1], dtype=torch.float64))
        bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        optimizer = torch.optim.AdamW(
            [
                dict(params=[weight], weight_decay=frozen["weight_decay"]),
                dict(params=[bias], weight_decay=0.0),
            ],
            lr=frozen["learning_rate"],
            betas=tuple(frozen["betas"]),
            eps=frozen["epsilon"],
        )
        history = []
        for step in range(frozen["steps"]):
            optimizer.zero_grad(set_to_none=True)
            logits = features @ weight + bias
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                target,
                pos_weight=torch.tensor(positive_weight, dtype=torch.float64),
                reduction="mean",
            )
            assert torch.isfinite(loss)
            loss.backward()
            assert weight.grad is not None and bias.grad is not None
            assert torch.isfinite(weight.grad).all() and torch.isfinite(bias.grad)
            optimizer.step()
            history.append(float(loss.detach()))
        answer[arm] = dict(
            mean=mean,
            scale=scale,
            weight=weight.detach().numpy().copy(),
            bias=float(bias.detach()),
            steps=frozen["steps"],
            fit_rows=int(keep.sum()),
            positive_weight=positive_weight,
            loss_history=history,
            parameter_count=features.shape[1] + 1,
        )
    assert np.array_equal(
        answer["neural_plus_timing"]["mean"][-t.shape[1] :], answer["timing_only"]["mean"]
    )
    assert np.array_equal(
        answer["neural_plus_timing"]["scale"][-t.shape[1] :],
        answer["timing_only"]["scale"],
    )
    return answer


def probabilities(model: dict, values: ArrayLike) -> NDArray:
    """Score a grid feature matrix using FIT standardization and a fitted logistic head.

    Parameters
    ----------
    model : dict
        Mean, scale, weight and bias fitted on the eligible FIT rows.
    values : array-like
        Feature matrix in the column order used by the trained head.

    Returns
    -------
    ndarray
        Probability of a press at each grid row.
    """
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    logit = ((x - model["mean"]) / model["scale"]) @ model["weight"] + model["bias"]
    assert np.isfinite(logit).all()
    # Numerically stable sigmoid without changing the learned logits.
    out = np.empty_like(logit)
    positive = logit >= 0
    out[positive] = 1 / (1 + np.exp(-logit[positive]))
    e = np.exp(logit[~positive])
    out[~positive] = e / (1 + e)
    return out
