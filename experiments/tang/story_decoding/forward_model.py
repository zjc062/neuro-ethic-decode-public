"""Timing and fMRI likelihood for Tang et al.'s perceived-speech decoder."""

from functools import cache

import numpy as np

from . import load_settings


@cache
def _default_lags():
    """Resolve the released timing settings for standalone model calls."""
    return tuple(load_settings()["response_timing"]["hemodynamic_lags_tr"])


def predict_word_rate(resp, wt, vox, mean_rate, *, lags=None):
    """Predict the number of words per TR from subsequent auditory responses.

    The released regression weights group the selected voxels at offsets four,
    three, two and one TR ahead of the word. Missing future responses are zero.
    """
    if lags is None:
        lags = _default_lags()
    auditory = resp[:, vox]
    scans, channels = auditory.shape
    design = np.zeros((scans, len(lags), channels), dtype=np.float64)
    for column, ahead in enumerate(reversed(lags)):
        design[:-ahead, column] = auditory[ahead:]
    fitted = design.reshape(scans, channels * len(lags)) @ wt
    return np.rint(np.maximum((fitted + mean_rate).ravel(), 0)).astype(int)


def predict_word_times(word_rate, resp, starttime=0, tr=2):
    """Return evenly spaced word centers and TR centers on the stimulus clock.

    Parameters
    ----------
    word_rate : array-like of int
        Number of predicted words in each TR.
    resp : numpy.ndarray
        Response array with one row per TR. Only its length is used.
    starttime : float
        Onset of the stimulus in seconds relative to the first scanner trigger.
    tr : float
        Interval in seconds between consecutive scanner triggers.
    """
    half_tr = tr / 2
    centers = np.arange(len(resp)) * tr - starttime + half_tr
    onsets = [
        np.linspace(center - half_tr, center + half_tr, count, endpoint=False)
        + half_tr / count
        for center, count in zip(centers, word_rate, strict=True)
        if count > 0
    ]
    word_times = np.concatenate(onsets) if onsets else np.empty(0)
    return word_times, centers


def get_lanczos_mat(oldtime, newtime, window=3, cutoff_mult=1.0):
    """Return the unnormalized Lanczos weights from event times to a TR grid.

    Rows correspond to target times and columns to source events. The cutoff
    frequency is the target sampling frequency scaled by ``cutoff_mult``.
    """
    source = np.asarray(oldtime)
    targets = np.asarray(newtime)
    frequency = (1 / np.diff(targets).mean()) * cutoff_mult
    weights = np.zeros((len(targets), len(source)), dtype=np.float64)
    for row, target in zip(weights, targets):
        distance = (target - source) * frequency
        interior = (distance != 0) & (np.abs(distance) <= window)
        phase = np.pi * distance[interior]
        denominator = (np.pi**2) * np.square(distance[interior])
        row[interior] = window * np.sin(phase) * np.sin(phase / window) / denominator
        row[distance == 0] = 1.0
    return weights


def affected_trs(start_index, end_index, lanczos_mat, *, lags=None):
    """Return the TR indices influenced by any word in the inclusive interval."""
    if lags is None:
        lags = _default_lags()
    first = np.flatnonzero(lanczos_mat[:, start_index])[0] + min(lags)
    last = np.flatnonzero(lanczos_mat[:, end_index])[-1] + max(lags)
    return np.arange(first, min(last + 1, len(lanczos_mat)))


class EncodingModel:
    """Score candidate stimulus sequences under a Gaussian fMRI response model.

    Parameters
    ----------
    resp : numpy.ndarray of shape (n_trs, n_voxels)
        Observed fMRI responses for one participant and story.
    weights : numpy.ndarray
        Released linear map from delayed stimulus features to voxels.
    voxels : numpy.ndarray
        Indices of the voxels used for likelihood evaluation.
    sigma : numpy.ndarray
        Residual covariance on the selected voxels.
    device : str
        Torch device for batch projection and scoring.
    """

    def __init__(self, resp, weights, voxels, sigma, device="cpu"):
        import torch

        self.device = device
        self.response = torch.as_tensor(
            resp[:, voxels], dtype=torch.float32, device=device
        )
        self.weights = torch.as_tensor(
            weights[:, voxels], dtype=torch.float32, device=device
        )
        self.covariance = sigma

    def set_shrinkage(self, alpha):
        """Shrink the residual covariance toward identity and invert it."""
        import torch

        regularized = (1 - alpha) * self.covariance + alpha * np.eye(len(self.covariance))
        self.precision = torch.as_tensor(
            np.linalg.inv(regularized), dtype=torch.float32, device=self.device
        )

    def prs(self, stim, trs):
        """Return each candidate's summed Gaussian log likelihood up to a constant."""
        import torch

        with torch.no_grad():
            design = stim.to(device=self.device, dtype=torch.float32)
            residual = design @ self.weights - self.response[trs]
            gram = (residual @ self.precision) @ residual.transpose(1, 2)
            score = gram.diagonal(dim1=1, dim2=2).sum(dim=1) * -0.5
            return score.cpu().numpy()


class StimulusModel:
    """Transform candidate word embeddings into delayed fMRI predictors.

    Parameters
    ----------
    lanczos_mat : numpy.ndarray
        Interpolation weights with one row per TR and one column per word.
    tr_stats : pair of numpy.ndarray
        Mean and standard deviation of the training features at TR resolution.
    word_mean : numpy.ndarray
        Mean training embedding used to fill future positions.
    device : str
        Torch device used for interpolation and feature construction.
    """

    def __init__(self, lanczos_mat, tr_stats, word_mean, device="cpu", *, lags=None):
        import torch

        self.device = device
        self.lags = _default_lags() if lags is None else lags
        self.interpolation = torch.as_tensor(
            lanczos_mat, device=device, dtype=torch.float32
        )
        self.mean = torch.as_tensor(tr_stats[0], device=device, dtype=torch.float32)
        self.scale = torch.as_tensor(
            np.diag(1 / tr_stats[1]), device=device, dtype=torch.float32
        )
        self.future = torch.as_tensor(word_mean, device=device, dtype=torch.float32)

    def make_variants(self, sample_index, hypothesis_embs, var_embs, affected_trs):
        """Construct one delayed design per candidate on the requested TRs."""
        import torch

        with torch.no_grad():
            n_candidates = len(var_embs)
            n_trs, n_words = self.interpolation.shape
            n_features = self.future.numel()
            words = self.future.expand(n_candidates, n_words, n_features).clone()
            words[:, :sample_index] = torch.as_tensor(
                np.asarray(hypothesis_embs), device=self.device, dtype=words.dtype
            ).reshape(sample_index, n_features)
            words[:, sample_index] = torch.as_tensor(
                np.asarray(var_embs), device=self.device, dtype=words.dtype
            )
            at_trs = (self.interpolation.unsqueeze(0) @ words - self.mean) @ self.scale
            predictors = words.new_zeros(
                (n_candidates, n_trs, len(self.lags), n_features)
            )
            for column, lag in enumerate(self.lags):
                predictors[:, lag:, column] = at_trs[:, :-lag]
            return predictors.flatten(2)[:, affected_trs].cpu()


class LMFeatures:
    """Extract a candidate's final hidden state from a bounded GPT word context.

    Parameters
    ----------
    model : TangGPT
        Word-level language model for the perceived-speech stimulus.
    layer : int
        Index of the GPT hidden state used by the fitted encoding model.
    context_words : int
        Maximum number of words preceding the candidate in its context.
    """

    def __init__(self, model, layer, context_words):
        self.model = model
        self.layer = layer
        self.width = context_words + 1

    def extend(self, extensions):
        """Return one embedding per candidate at the active beam position."""
        histories = [words[-self.width :] for words in extensions]
        tokens = self.model.get_context_array(histories)
        hidden = self.model.get_hidden(tokens, layer=self.layer)
        return hidden[:, len(histories[0]) - 1]
