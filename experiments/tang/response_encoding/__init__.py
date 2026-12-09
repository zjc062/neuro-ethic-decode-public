"""Contextual and acoustic feature encoding of held-out story responses."""

import json
from pathlib import Path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "settings/configs/tang/response_encoding.json"
)


def load_settings(config=DEFAULT_CONFIG):
    """Read experiment settings for feature generation, fitting and reconciliation."""
    settings = json.loads(Path(config).read_text(encoding="utf-8"))
    ridge = settings["ridge"]
    budgets = ridge["training_duration_fractions"]
    if (
        not budgets
        or sorted(set(budgets)) != budgets
        or budgets[0] <= 0
        or budgets[-1] != 1
    ):
        raise ValueError(
            "Training duration fractions must increase from above zero to 1."
        )
    delays = ridge["response_delays_tr"]
    if (
        not delays
        or any(type(delay) is not int or delay <= 0 for delay in delays)
        or sorted(set(delays)) != delays
    ):
        raise ValueError(
            "Response delays must be strictly increasing positive whole TRs."
        )
    if not ridge["penalties"] or any(alpha <= 0 for alpha in ridge["penalties"]):
        raise ValueError("Ridge penalties must be positive.")
    if ridge["max_validation_folds"] < 2:
        raise ValueError("At least two validation folds are required.")
    features = settings["features"]
    if not 0 < features["hop_samples"] <= features["frame_samples"] <= features["n_fft"]:
        raise ValueError("Require hop_samples <= frame_samples <= n_fft, all positive.")
    if (
        not 0
        <= features["mel_min_hz"]
        < features["mel_max_hz"]
        <= features["audio_hz"] / 2
    ):
        raise ValueError(
            "Mel frequencies must be increasing and within the audio Nyquist limit."
        )
    if features["preceding_context_words"] < 0 or features["mel_bands"] < 1:
        raise ValueError("Word context must be nonnegative and mel_bands positive.")
    return settings
