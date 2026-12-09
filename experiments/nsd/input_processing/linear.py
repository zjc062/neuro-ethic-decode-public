"""Full FP64 ridge sufficient statistics and image-level validation for NSD."""

import collections
import math
import time

from .assignments import membership_settings, subject_assignments

ARMS = ("centered_released_beta", "train_standardized", "train_standardized_pca64")
PCA_RANK = 64
RESIDUAL_MAX = 1e-8
ORTHOGONALITY_MAX = 1e-7


def _torch():
    import torch

    return torch


def support(row_ids, row_image_ids, role, repeats=3):
    """Build the physical-trial and image-group index.

    Parameters
    ----------
    row_ids : sequence
        Distinct physical trial identifiers in beta row order.
    row_image_ids : sequence of int
        Stimulus IDs of the corresponding physical trials.
    role : str
        Partition name train, dev, test or synthetic.
    repeats : int
        Required trial count per image.

    Returns
    -------
    dict
        Split identifiers, counts and repetition groups.
    """
    if role not in ("train", "dev", "test", "synthetic"):
        raise ValueError("Explicit support role required")
    rows, images = list(row_ids), list(row_image_ids)
    if not rows or len(rows) != len(images) or len(set(rows)) != len(rows):
        raise ValueError("Empty, repeated or unpaired physical row IDs")
    if any(type(x) not in (int, str) for x in rows) or any(
        type(x) is not int for x in images
    ):
        raise ValueError("Physical IDs must be int/string; image IDs must be integers")
    counts = collections.Counter(images)
    if any(v != repeats for v in counts.values()):
        raise ValueError("Every image must retain exactly the declared repetitions")
    unique = list(dict.fromkeys(images))
    d = dict(
        role=role,
        row_ids=rows,
        row_image_ids=images,
        image_ids=unique,
        repeats=repeats,
        rows=len(rows),
        images=len(unique),
    )
    return d


def assert_disjoint(train_support, other_support):
    """Check that the two splits have disjoint trials and stimulus identities.

    Parameters
    ----------
    train_support : dict
        Explicit TRAIN row identities and stimulus groups.
    other_support : dict
        Evaluation row and image identities.
    """
    if set(train_support["row_ids"]) & set(other_support["row_ids"]):
        raise ValueError("TRAIN/evaluation physical rows overlap")
    if set(train_support["image_ids"]) & set(other_support["image_ids"]):
        raise ValueError("TRAIN/evaluation image groups overlap")


def group_derangement(image_ids, subject, assignments_path=None):
    """Assign a distinct donor image to each TRAIN image.

    Parameters
    ----------
    image_ids : sequence of int
        Distinct NSD stimulus identifiers.
    subject : int
        NSD participant number.
    assignments_path : path-like, optional
        CSV specifying the training images in their fixed cyclic donor order.

    Returns
    -------
    dict
        Cyclic image-to-donor mapping.
    """
    ids = list(image_ids)
    if len(ids) < 2 or len(set(ids)) != len(ids) or any(type(i) is not int for i in ids):
        raise ValueError("At least two distinct integer image groups required")
    if assignments_path is None:
        assignments_path = membership_settings()["image_assignments"]
    assignments = subject_assignments(assignments_path, subject)
    if any(i not in assignments or assignments[i].donor_order is None for i in ids):
        raise ValueError("All fitted images must have a training donor position")
    ordered = sorted(ids, key=lambda i: assignments[i].donor_order)
    return {i: ordered[(k + 1) % len(ordered)] for k, i in enumerate(ordered)}


def _matrix(x, name):
    t = _torch()
    if not isinstance(x, t.Tensor) or x.ndim != 2 or x.dtype != t.float64:
        raise ValueError(f"{name} must be a two-dimensional FP64 tensor")
    if not bool(t.isfinite(x).all()):
        raise ValueError(f"{name} contains nonfinite values")
    return x


def _guard(guard, device=None):
    if device is not None and device.type == "cuda":
        _torch().cuda.synchronize(device)
    if guard is not None:
        guard()


def join_targets(features, target_image_ids, row_support, *, require_unit=True):
    """Expand image targets by explicit trial identity.

    Parameters
    ----------
    features : torch.Tensor
        Normalized FP64 feature vectors, one row per image.
    target_image_ids : sequence of int
        Stimulus IDs in target matrix row order.
    row_support : dict
        Physical-trial identities and corresponding stimulus groups.
    require_unit : bool
        Require unit Euclidean norm for each target.

    Returns
    -------
    torch.Tensor
        One target per physical row.
    """
    t = _torch()
    _matrix(features, "image features")
    ids = list(target_image_ids)
    if len(ids) != len(features) or len(set(ids)) != len(ids):
        raise ValueError("Target cache IDs are repeated or have wrong coverage")
    if set(ids) != set(row_support["image_ids"]):
        raise ValueError("Target image set differs from physical-row image support")
    if require_unit and float((features.norm(dim=1) - 1).abs().max()) > 1e-5:
        raise ValueError("B32 targets must be unit-normalized")
    index = {i: k for k, i in enumerate(ids)}
    positions = t.tensor(
        [index[i] for i in row_support["row_image_ids"]], device=features.device
    )
    return features.index_select(0, positions)


def paired_targets(
    features, target_image_ids, train_support, subject, *, assignments_path=None
):
    """Construct aligned and group-misaligned TRAIN targets.

    Parameters
    ----------
    features : torch.Tensor
        Normalized FP64 feature vectors, one row per image.
    target_image_ids : sequence of int
        Stimulus IDs in target matrix row order.
    train_support : dict
        Explicit TRAIN row identities and stimulus groups.
    subject : int
        NSD participant number.
    assignments_path : path-like, optional
        CSV with the training image order for the mismatched control.

    Returns
    -------
    tuple
        Paired target matrix, intercept and donor mapping.
    """
    t = _torch()
    if train_support["role"] not in ("train", "synthetic"):
        raise ValueError("Only TRAIN may construct fitted targets")
    aligned = join_targets(features, target_image_ids, train_support)
    donors = group_derangement(train_support["image_ids"], subject, assignments_path)
    lookup = {i: k for k, i in enumerate(target_image_ids)}
    idx = t.tensor(
        [lookup[donors[i]] for i in train_support["row_image_ids"]],
        device=features.device,
    )
    mismatched = features.index_select(0, idx)
    mean = aligned.mean(dim=0)
    if not t.allclose(mean, mismatched.mean(dim=0), atol=1e-13, rtol=1e-12):
        raise RuntimeError("Group permutation failed target-mean preservation")
    return t.cat((aligned, mismatched), dim=1), t.cat((mean, mean)), donors


def fit_covariance(beta_train, train_support, *, chunk_rows=512, guard=None):
    """Accumulate the exact centered covariance on TRAIN trials.

    Parameters
    ----------
    beta_train : torch.Tensor
        FP64 matrix of TRAIN trials by released voxel columns.
    train_support : dict
        Explicit TRAIN row identities and stimulus groups.
    chunk_rows : int
        Number of physical trials per matrix block.
    guard : callable, optional
        Callback between numerical operations.

    Returns
    -------
    dict
        Covariance divided by trial count, population scaling and fit support.
    """
    t = _torch()
    x = _matrix(beta_train, "TRAIN beta")
    if (
        train_support["role"] not in ("train", "synthetic")
        or len(x) != train_support["rows"]
    ):
        raise ValueError("TRAIN physical-row support mismatch")
    if chunk_rows <= 0:
        raise ValueError("Positive accumulation chunk required")
    _guard(guard, x.device)
    start = time.monotonic()
    mean = x.mean(dim=0)
    gram = t.zeros((x.shape[1], x.shape[1]), dtype=t.float64, device=x.device)
    for begin in range(0, len(x), chunk_rows):
        _guard(guard)
        block = x[begin : begin + chunk_rows] - mean
        gram.addmm_(block.T, block, beta=1.0, alpha=1.0 / len(x))
    if not bool(t.isfinite(gram).all()) or bool((gram.diagonal() < 0).any()):
        raise RuntimeError("Invalid exact covariance")
    asymmetry = float((gram - gram.T).abs().max()) / max(1.0, float(gram.abs().max()))
    if asymmetry > 1e-12:
        raise RuntimeError("Covariance symmetry residual exceeds FP64 tolerance")
    gram = (gram + gram.T) * 0.5
    scale = gram.diagonal().sqrt().clone()
    zero = scale == 0
    scale[zero] = 1.0
    _guard(guard, x.device)
    return dict(
        mean=mean,
        scale=scale,
        centered_gram=gram,
        fit_support=train_support,
        rows=len(x),
        voxels=x.shape[1],
        zero_variance_voxels=int(zero.sum()),
        covariance_symmetry_relative_error=asymmetry,
        covariance_seconds=time.monotonic() - start,
    )


def standardized_gram(covariance):
    """Convert the centered covariance to standardized units.

    Parameters
    ----------
    covariance : dict
        TRAIN voxel means, scales, voxel count and centered covariance.

    Returns
    -------
    torch.Tensor
        Square FP64 standardized covariance.
    """
    g = covariance["centered_gram"]
    s = covariance["scale"]
    return g / s[:, None] / s[None, :]


def fit_pca64(gram, *, rank=PCA_RANK, guard=None):
    """Fit exact PCA on standardized TRAIN responses.

    Parameters
    ----------
    gram : torch.Tensor
        Square FP64 covariance in the selected input space.
    rank : int
        Fixed count of 64 standardized TRAIN components.
    guard : callable, optional
        Callback between numerical operations.

    Returns
    -------
    tuple
        Sign-fixed 64-component basis and eigensolver diagnostics.
    """
    t = _torch()
    _matrix(gram, "standardized TRAIN covariance")
    if rank != PCA_RANK or gram.shape[0] != gram.shape[1] or gram.shape[0] < rank:
        raise ValueError("Frozen rank64 and square full covariance required")
    _guard(guard, gram.device)
    start = time.monotonic()
    values, vectors = t.linalg.eigh(gram)
    _guard(guard, gram.device)
    if not bool(t.isfinite(values).all()) or not bool(t.isfinite(vectors).all()):
        raise RuntimeError("Nonfinite exact PCA eigensystem")
    maximum = float(values[-1])
    minimum = float(values[0])
    if minimum < -max(1.0, maximum) * 1e-10:
        raise RuntimeError("Materially negative TRAIN covariance eigenvalue")
    selected = values[-rank:].flip(0)
    basis = vectors[:, -rank:].flip(1).contiguous()
    if float(selected[-1]) <= maximum * 1e-12:
        raise RuntimeError("TRAIN cannot support frozen PCA64; no rank substitution")
    # Deterministic sign convention only; no outcome-based component choice.
    columns = t.arange(rank, device=gram.device)
    anchors = basis.abs().argmax(dim=0)
    signs = basis[anchors, columns].sign()
    signs[signs == 0] = 1
    basis = basis * signs
    orth = float(
        (basis.T @ basis - t.eye(rank, device=gram.device, dtype=t.float64)).abs().max()
    )
    residual = gram @ basis - basis * selected
    eigerr = float(residual.norm() / (gram.norm() * basis.norm()).clamp_min(1e-30))
    if orth > ORTHOGONALITY_MAX or eigerr > RESIDUAL_MAX:
        raise RuntimeError("Exact PCA orthogonality/eigen residual failed")
    trace = float(gram.trace())
    report = dict(
        method="exact_full_FP64_symmetric_eigh",
        rank=rank,
        whiten=False,
        orthogonality_max_error=orth,
        relative_eigen_residual=eigerr,
        train_variance_retained_fraction=float(selected.sum()) / trace,
        minimum_full_eigenvalue=minimum,
        maximum_full_eigenvalue=maximum,
        selected_eigenvalues=selected.detach().cpu().tolist(),
        fit_seconds=time.monotonic() - start,
    )
    return basis, report


def fit_rhs(beta_train, covariance, paired_y, paired_mean, *, chunk_rows=512, guard=None):
    """Accumulate centered voxel-by-target cross covariance on TRAIN.

    Parameters
    ----------
    beta_train : torch.Tensor
        FP64 matrix of TRAIN trials by released voxel columns.
    covariance : dict
        TRAIN voxel means, scales, voxel count and centered covariance.
    paired_y : torch.Tensor
        Aligned and mismatched trial targets concatenated by column.
    paired_mean : torch.Tensor
        TRAIN intercepts for the two aligned target blocks.
    chunk_rows : int
        Number of physical trials per matrix block.
    guard : callable, optional
        Callback between numerical operations.

    Returns
    -------
    torch.Tensor
        FP64 right-hand side for both alignment conditions.
    """
    t = _torch()
    x = _matrix(beta_train, "TRAIN beta")
    y = _matrix(paired_y, "TRAIN targets")
    if len(x) != covariance["rows"] or len(y) != len(x) or x.device != y.device:
        raise ValueError("TRAIN RHS support/device mismatch")
    if paired_mean.shape != (y.shape[1],) or not t.allclose(
        y.mean(0), paired_mean, atol=1e-13, rtol=1e-12
    ):
        raise ValueError("Unpenalized intercept must be the TRAIN target mean")
    rhs = t.zeros((x.shape[1], y.shape[1]), dtype=t.float64, device=x.device)
    for begin in range(0, len(x), chunk_rows):
        _guard(guard)
        rhs.addmm_(
            (x[begin : begin + chunk_rows] - covariance["mean"]).T,
            y[begin : begin + chunk_rows] - paired_mean,
            beta=1.0,
            alpha=1.0 / len(x),
        )
    _guard(guard, x.device)
    if not bool(t.isfinite(rhs).all()):
        raise RuntimeError("Nonfinite TRAIN RHS")
    return rhs


def arm_statistics(covariance, centered_rhs, arm, *, pca_basis=None):
    """Form the normal equations for one processing condition.

    Parameters
    ----------
    covariance : dict
        TRAIN voxel means, scales, voxel count and centered covariance.
    centered_rhs : torch.Tensor
        Centered voxel-by-target cross covariance on TRAIN.
    arm : str
        Baseline processing condition in ARMS.
    pca_basis : torch.Tensor, optional
        TRAIN eigenbasis with 64 columns.

    Returns
    -------
    tuple
        Covariance and target cross covariance in matched arm coordinates.
    """
    if arm not in ARMS:
        raise ValueError("Unknown frozen processing arm")
    g = covariance["centered_gram"]
    rhs = centered_rhs
    if arm != ARMS[0]:
        g = standardized_gram(covariance)
        rhs = rhs / covariance["scale"][:, None]
    if arm == ARMS[2]:
        if pca_basis is None or pca_basis.shape != (covariance["voxels"], PCA_RANK):
            raise ValueError("Fixed TRAIN PCA64 basis required")
        g = pca_basis.T @ g @ pca_basis
        rhs = pca_basis.T @ rhs
    return g, rhs


def solve_ridge(gram, rhs, alpha, *, guard=None):
    """Solve the FP64 ridge equations by exact Cholesky factorization.

    Parameters
    ----------
    gram : torch.Tensor
        Square FP64 covariance in the selected input space.
    rhs : torch.Tensor
        Cross covariance of transformed TRAIN voxels and centered targets.
    alpha : float
        Positive ridge penalty on mean squared error.
    guard : callable, optional
        Callback between numerical operations.

    Returns
    -------
    tuple
        Coefficient matrix and numerical residual diagnostics.
    """
    t = _torch()
    _matrix(gram, "Gram")
    _matrix(rhs, "RHS")
    if (
        not math.isfinite(float(alpha))
        or float(alpha) <= 0
        or gram.shape[0] != gram.shape[1]
        or len(rhs) != len(gram)
    ):
        raise ValueError("Ridge alpha/dimensions differ from frozen contract")
    _guard(guard, gram.device)
    start = time.monotonic()
    regularized = gram.clone()
    regularized.diagonal().add_(float(alpha))
    factor, info = t.linalg.cholesky_ex(regularized, check_errors=False)
    if int(info) != 0:
        raise RuntimeError("Exact ridge Cholesky failed; no hidden jitter or fallback")
    weights = t.cholesky_solve(rhs, factor)
    residual = regularized @ weights - rhs
    per_rhs = residual.norm(dim=0) / rhs.norm(dim=0).clamp_min(1e-14)
    error = float(per_rhs.max())
    if (
        not bool(t.isfinite(weights).all())
        or not math.isfinite(error)
        or error > RESIDUAL_MAX
    ):
        raise RuntimeError("Ridge normal-equation residual failed")
    _guard(guard, gram.device)
    return weights, dict(
        solver="exact_FP64_primal_Cholesky",
        alpha=float(alpha),
        objective="sum_squared_error/n + alpha*sum_weights_squared",
        maximum_per_RHS_relative_normal_residual=error,
        coefficient_error_Frobenius_upper_bound=float(residual.norm()) / float(alpha),
        solve_seconds=time.monotonic() - start,
        features=gram.shape[0],
        target_columns=rhs.shape[1],
    )


def transform(beta, covariance, arm, pca_basis=None):
    """Apply the frozen preprocessing transformation to evaluation rows.

    Parameters
    ----------
    beta : torch.Tensor
        FP64 trial-by-voxel matrix in released column order.
    covariance : dict
        TRAIN voxel means, scales, voxel count and centered covariance.
    arm : str
        Baseline processing condition in ARMS.
    pca_basis : torch.Tensor, optional
        TRAIN eigenbasis with 64 columns.

    Returns
    -------
    torch.Tensor
        Centered, standardized, or PCA-projected evaluation trials.
    """
    _matrix(beta, "evaluation beta")
    if beta.shape[1] != covariance["voxels"] or arm not in ARMS:
        raise ValueError("Evaluation voxel order/dimension or arm mismatch")
    z = beta - covariance["mean"]
    if arm != ARMS[0]:
        z = z / covariance["scale"]
    if arm == ARMS[2]:
        if pca_basis is None:
            raise ValueError("Missing frozen TRAIN basis")
        z = z @ pca_basis
    return z


def predict(
    beta,
    covariance,
    arm,
    weights,
    target_mean,
    pca_basis=None,
    *,
    chunk_rows=512,
    guard=None,
):
    """Apply the selected linear head in the frozen TRAIN coordinate system.

    Parameters
    ----------
    beta : torch.Tensor
        FP64 trial-by-voxel matrix in released column order.
    covariance : dict
        TRAIN voxel means, scales, voxel count and centered covariance.
    arm : str
        Baseline processing condition in ARMS.
    weights : torch.Tensor
        Fitted coefficients from transformed voxels to target features.
    target_mean : torch.Tensor
        Unpenalized target intercept estimated on TRAIN.
    pca_basis : torch.Tensor, optional
        TRAIN eigenbasis with 64 columns.
    chunk_rows : int
        Number of physical trials per matrix block.
    guard : callable, optional
        Callback between numerical operations.

    Returns
    -------
    torch.Tensor
        Predicted target vectors in physical-trial order.
    """
    t = _torch()
    _matrix(beta, "evaluation beta")
    _matrix(weights, "ridge weights")
    result = []
    for begin in range(0, len(beta), chunk_rows):
        _guard(guard)
        result.append(
            transform(beta[begin : begin + chunk_rows], covariance, arm, pca_basis)
            @ weights
            + target_mean
        )
    _guard(guard, beta.device)
    return t.cat(result)


def grouped_metrics(predictions, row_support, targets, target_image_ids):
    """Average repeated predictions and score each unique image.

    Parameters
    ----------
    predictions : torch.Tensor
        Feature predictions for individual trials.
    row_support : dict
        Physical-trial identities and corresponding stimulus groups.
    targets : torch.Tensor
        FP64 normalized image target vectors.
    target_image_ids : sequence of int
        Stimulus IDs in target matrix row order.

    Returns
    -------
    tuple
        Image and aggregate MSE and cosine, followed by image-average predictions.
    """
    t = _torch()
    _matrix(predictions, "predictions")
    _matrix(targets, "targets")
    if len(predictions) != row_support["rows"]:
        raise ValueError("Prediction physical-row coverage changed")
    if len(set(target_image_ids)) != len(target_image_ids) or set(
        target_image_ids
    ) != set(row_support["image_ids"]):
        raise ValueError("Evaluation target group coverage changed")
    ids = list(target_image_ids)
    positions = {i: [] for i in ids}
    for row, image in enumerate(row_support["row_image_ids"]):
        positions[image].append(row)
    if any(len(positions[i]) != row_support["repeats"] for i in ids):
        raise ValueError("Image repetition support changed")
    # Explicit fixed-order gathering avoids nondeterministic GPU atomic index_add.
    idx = t.tensor([positions[i] for i in ids], device=predictions.device)
    means = predictions[idx].mean(dim=1)
    norms = means.norm(dim=1)
    if bool((norms == 0).any()) or not bool(t.isfinite(means).all()):
        raise RuntimeError(
            "Zero/nonfinite image prediction; preserve failure, no exclusions"
        )
    mse = ((means - targets) ** 2).mean(dim=1)
    cosine = ((means / norms[:, None]) * targets).sum(dim=1)
    return dict(
        image_ids=ids,
        mean_image_mse=float(mse.mean()),
        mean_image_cosine=float(cosine.mean()),
        per_image_mse=mse.detach().cpu().tolist(),
        per_image_cosine=cosine.detach().cpu().tolist(),
    ), means


def select_alpha(dev_results, alphas=None):
    """Minimize DEV image MSE and resolve numerical ties toward larger penalties.

    Parameters
    ----------
    dev_results : list of dict
        One development image MSE for each candidate alpha.

    Returns
    -------
    float
        Selected penalty from the configured candidate grid.
    """
    if alphas is None:
        alphas = membership_settings()["ridge_alphas"]
    if (
        not alphas
        or len(set(alphas)) != len(alphas)
        or sorted(float(r["alpha"]) for r in dev_results) != sorted(alphas)
    ):
        raise ValueError("DEV alpha grid differs or has duplicate fits")
    if any(not math.isfinite(r["mean_image_mse"]) for r in dev_results):
        raise ValueError("Nonfinite DEV criterion")
    best = min(r["mean_image_mse"] for r in dev_results)
    return max(
        float(r["alpha"]) for r in dev_results if r["mean_image_mse"] <= best + 1e-12
    )
