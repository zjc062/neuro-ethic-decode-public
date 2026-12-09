"""Prespecified mask-preserving Gaussian mixing; requires a verified caller map.

The caller must bind every beta column to native ijk before using this module.
Units are native voxel steps, because the inspected NIfTI unit fields are unknown.
No signal/target fitting, voxel selection, zero padding or kernel search occurs.
"""

import math

from . import linear


def operator(ijk, volume_shape, device="cpu", *, fwhm_voxels=2.0, truncate_sigma=3.0):
    """Construct the mask-normalized native-grid Gaussian.

    Parameters
    ----------
    ijk : array-like
        Integer native-grid coordinates ordered by released beta column.
    volume_shape : sequence of int
        Three native mask dimensions.
    device : str or torch.device
        Device on which to assemble the sparse operator.
    fwhm_voxels : float
        Full width at half maximum in native voxel steps.
    truncate_sigma : float
        Radius of the support in Gaussian standard deviations.

    Returns
    -------
    tuple
        Sparse weights and normalization diagnostics.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    t = linear._torch()
    coords = np.asarray(ijk)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not len(coords)
        or not np.issubdtype(coords.dtype, np.integer)
        or np.unique(coords, axis=0).shape != coords.shape
        or np.any(coords < 0)
        or np.any(coords >= np.asarray(volume_shape))
    ):
        raise ValueError("Unique ordered in-volume native integer coordinates required")
    if not all(math.isfinite(v) and v > 0 for v in (fwhm_voxels, truncate_sigma)):
        raise ValueError(
            "Gaussian width and truncation radius must be finite and positive"
        )
    sigma = fwhm_voxels / (2 * math.sqrt(2 * math.log(2)))
    radius = truncate_sigma * sigma
    points = coords.astype(np.float64)
    tree = cKDTree(points)
    neighbors = tree.query_ball_point(points, radius, workers=1, return_sorted=True)
    rows, columns, values = [], [], []
    for i, nearby in enumerate(neighbors):
        if i not in nearby:
            raise RuntimeError("Every output voxel must retain itself")
        indices = np.asarray(nearby, dtype=np.int64)
        distances2 = np.sum((points[indices] - points[i]) ** 2, axis=1)
        weights = np.exp(-distances2 / (2 * sigma * sigma))
        weights /= weights.sum()
        rows.extend([i] * len(indices))
        columns.extend(indices.tolist())
        values.extend(weights.tolist())
    result = t.sparse_coo_tensor(
        t.tensor([rows, columns], dtype=t.long, device=device),
        t.tensor(values, dtype=t.float64, device=device),
        (len(coords), len(coords)),
    ).coalesce()
    sums = t.sparse.sum(result, dim=1).to_dense()
    if float((sums - 1).abs().max()) > 1e-12 or bool((result.values() <= 0).any()):
        raise RuntimeError(
            "Mask-normalized spatial operator failed constant preservation"
        )
    return result, dict(
        voxels=len(coords),
        nonzero_weights=result._nnz(),
        FWHM_native_voxels=fwhm_voxels,
        sigma_native_voxels=sigma,
        truncation_radius_native_voxels=radius,
        maximum_row_sum_error=float((sums - 1).abs().max()),
        outside_mask_fill=False,
        signal_or_target_dependent=False,
    )


def mix_rows(standardized_beta, mixing):
    """Apply the spatial operator to each standardized trial.

    Parameters
    ----------
    standardized_beta : torch.Tensor
        Trials by voxels after TRAIN centering and scaling.
    mixing : torch.Tensor
        Sparse output-by-input spatial weights.

    Returns
    -------
    torch.Tensor
        Mixed FP64 responses in the original voxel order.
    """
    t = linear._torch()
    linear._matrix(standardized_beta, "standardized beta")
    if standardized_beta.shape[1] != mixing.shape[0]:
        raise ValueError("Fixed spatial voxel support changed")
    return t.sparse.mm(mixing, standardized_beta.T).T


def sufficient_statistics(standardized_covariance, standardized_rhs, mixing):
    """Apply the spatial operator to the TRAIN normal equations.

    Parameters
    ----------
    standardized_covariance : torch.Tensor
        TRAIN covariance in standardized voxel space.
    standardized_rhs : torch.Tensor
        Cross covariance of standardized TRAIN voxels and targets.
    mixing : torch.Tensor
        Sparse output-by-input spatial weights.

    Returns
    -------
    tuple
        Transformed covariance and target cross covariance.
    """
    t = linear._torch()
    linear._matrix(standardized_covariance, "TRAIN covariance")
    linear._matrix(standardized_rhs, "TRAIN RHS")
    left = t.sparse.mm(mixing, standardized_covariance)
    gram = t.sparse.mm(mixing, left.T)
    rhs = t.sparse.mm(mixing, standardized_rhs)
    if not bool(t.isfinite(gram).all()) or not bool(t.isfinite(rhs).all()):
        raise RuntimeError("Nonfinite spatial sufficient statistics")
    asymmetry = float((gram - gram.T).abs().max()) / max(1.0, float(gram.abs().max()))
    if asymmetry > 1e-12:
        raise RuntimeError("Spatial covariance symmetry failed")
    return (gram + gram.T) * 0.5, rhs
