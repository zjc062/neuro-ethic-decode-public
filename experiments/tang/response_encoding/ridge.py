"""Whole-story budgets, delayed predictors and per-voxel ridge selection.

Adapted from the response-encoding experiment in NeuralBench.
"""

from . import load_settings


def nested_story_budgets(order, durations, fractions=None):
    """Smallest fixed-order whole-story prefix reaching each duration target."""
    if fractions is None:
        fractions = load_settings()["ridge"]["training_duration_fractions"]
    if len(set(order)) != len(order) or any(durations[s] <= 0 for s in order):
        raise ValueError(
            "Unique stories with positive acquisition durations are required."
        )
    total = sum(durations[s] for s in order)
    plans = []
    for fraction in fractions:
        current, seconds = [], 0.0
        for story in order:
            current.append(story)
            seconds += durations[story]
            if seconds >= total * fraction:
                break
        if len(current) < 3:
            raise ValueError(
                "Smallest budget has fewer than three stories; revise before test evaluation."
            )
        plans.append(
            dict(
                fraction=fraction,
                stories=current,
                recording_seconds=seconds,
                realized_fraction=seconds / total,
            )
        )
    if len({tuple(p["stories"]) for p in plans}) != len(plans):
        raise ValueError("Budgets must produce distinct whole-story prefixes.")
    return plans


def story_folds(stories, max_folds=5):
    if len(stories) < 2:
        raise ValueError(
            "At least two training stories are needed for internal validation."
        )
    count = min(max_folds, len(stories))
    return [
        (
            [s for j, s in enumerate(stories) if j % count != fold],
            [s for j, s in enumerate(stories) if j % count == fold],
        )
        for fold in range(count)
    ]


def delayed_story(features, delays=None):
    """Delay one story only; drop its first max-delay rows rather than wrap."""
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    if delays is None:
        delays = load_settings()["ridge"]["response_delays_tr"]
    start = max(delays)
    if features.ndim != 2 or len(features) <= start or not np.isfinite(features).all():
        raise ValueError("Invalid finite, two-dimensional story features.")
    return np.concatenate(
        [features[start - delay : len(features) - delay] for delay in delays], axis=1
    )


def fit_scaling(x):
    import numpy as np

    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale[scale == 0] = 1
    return mean, scale


def _response_variation(y):
    """Center each voxel within this story and measure its total sum of squares."""
    import numpy as np

    if y.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("Response scoring requires matching finite matrices.")
    centered = y - np.mean(y, axis=0)
    denominator = np.sum(centered**2, axis=0)
    denominator[np.all(y == y[:1], axis=0)] = 0.0
    return centered, denominator


def _response_r2(y, prediction, denominator):
    import numpy as np

    if y.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Response scoring requires matching finite matrices.")
    residual = np.sum((y - prediction) ** 2, axis=0)
    r2 = np.full(y.shape[1], np.nan)
    valid = denominator > 0
    r2[valid] = 1 - residual[valid] / denominator[valid]
    return r2


def response_scores(y, prediction):
    """Per-voxel R2 and Pearson correlation for the final held-out stories."""
    import numpy as np

    centered, denominator = _response_variation(y)
    r2 = _response_r2(y, prediction, denominator)
    pred_centered = prediction - np.mean(prediction, axis=0)
    norm = np.sqrt(denominator * np.sum(pred_centered**2, axis=0))
    correlation = np.full_like(r2, np.nan)
    okay = norm > 0
    correlation[okay] = np.sum(centered * pred_centered, axis=0)[okay] / norm[okay]
    return r2, correlation


def restore_response_columns(values):
    """Restore only the audited all-NaN story columns to official-loader zeros.

    The released loader uses np.nan_to_num. The TRAIN audit found only
    columns missing throughout a story, never partial holes or infinities.
    Keep every finite value/column; fail on unqualified forms of missingness.
    A zero training column is still fitted and can have defined held-out R2.
    """
    import numpy as np

    if values.ndim != 2 or np.isinf(values).any():
        raise ValueError(
            "Response matrices must be two-dimensional and contain no infinities."
        )
    missing = np.isnan(values)
    all_missing = missing.all(axis=0)
    if np.any(missing.any(axis=0) & ~all_missing):
        raise ValueError(
            "Partial NaN response columns require a separate input qualification."
        )
    if all_missing.any():
        values = values.copy()
        values[:, all_missing] = 0.0
    return values


class RidgeFactor:
    """A design-only eigendecomposition reused across response blocks/alphas."""

    def __init__(self, x):
        import numpy as np

        self.mean, self.scale = fit_scaling(x)
        self.x = (x - self.mean) / self.scale
        self.eigenvalues, self.vectors = np.linalg.eigh(self.x.T @ self.x)
        self.eigenvalues = np.maximum(self.eigenvalues, 0)

    def weights(self, y, alpha):
        import numpy as np

        y_mean = np.mean(y, axis=0)
        projected = self.vectors.T @ (self.x.T @ (y - y_mean))
        # Objective: sum squared residuals + alpha * sum squared weights.
        weights = self.vectors @ (
            projected / (self.eigenvalues[:, None] + np.asarray(alpha))
        )
        return weights, y_mean

    def predict(self, x, weights, y_mean):
        return ((x - self.mean) / self.scale) @ weights + y_mean


class RidgeDesign:
    """Prepare design-only folds once, then reuse across voxel blocks/people."""

    def __init__(self, x_by_story, max_folds=5, check=lambda: None):
        import numpy as np

        self.stories = list(x_by_story)
        self.folds = []
        for fit_stories, validation_stories in story_folds(self.stories, max_folds):
            check()
            factor = RidgeFactor(np.vstack([x_by_story[s] for s in fit_stories]))
            projections = {
                s: ((x_by_story[s] - factor.mean) / factor.scale) @ factor.vectors
                for s in validation_stories
            }
            self.folds.append((fit_stories, validation_stories, factor, projections))
        check()
        self.final = RidgeFactor(np.vstack(list(x_by_story.values())))


def select_and_fit(
    x_by_story, y_by_story, alphas, max_folds=5, check=lambda: None, design=None
):
    """Whole-story CV with fold-local scaling and per-voxel ridge selection."""
    import numpy as np

    design = design or RidgeDesign(x_by_story, max_folds, check)
    scores = np.zeros((len(alphas), next(iter(y_by_story.values())).shape[1]))
    counts = np.zeros_like(scores)
    for fit_stories, validation_stories, factor, projections in design.folds:
        check()
        y = np.vstack([y_by_story[s] for s in fit_stories])
        center = y.mean(axis=0)
        projected = factor.vectors.T @ (factor.x.T @ (y - center))
        denominators = {
            story: _response_variation(y_by_story[story])[1]
            for story in validation_stories
        }
        for index, alpha in enumerate(alphas):
            check()
            regularized = projected / (factor.eigenvalues[:, None] + alpha)
            for story in validation_stories:
                value = _response_r2(
                    y_by_story[story],
                    projections[story] @ regularized + center,
                    denominators[story],
                )
                valid = np.isfinite(value)
                scores[index, valid] += value[valid]
                counts[index, valid] += 1
    means = np.full_like(scores, -np.inf)
    np.divide(scores, counts, out=means, where=counts > 0)
    selected = np.asarray(alphas)[np.argmax(means, axis=0)]
    # Constant validation targets cannot rank penalties. Keep their columns and
    # choose the largest fixed penalty; undefined evaluation R2 remains NaN.
    selected[np.all(counts == 0, axis=0)] = alphas[-1]
    factor = design.final
    weights, center = factor.weights(
        np.vstack([y_by_story[s] for s in design.stories]), selected[None, :]
    )
    return factor, weights, center, selected, means
