"""Score saved THINGS-EEG2 predictions against the paper's 200-image galleries."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

_DEFAULT_SETTINGS = (
    Path(__file__).resolve().parents[2] / "settings/configs/things_eeg2/retrieval.json"
)


def _settings(config):
    return config if isinstance(config, dict) else json.loads(Path(config).read_text())


class ImageRetrievalScores:
    """Rank image targets and score matched target-present and target-absent menus.

    Each instance represents one data split for a single participant, model,
    repetition count and condition. The two menus for a query share 198 images.

    Parameters
    ----------
    scores : array-like of shape (n_queries, 200)
        Cosine similarity of every predicted embedding to each gallery image.
    target : array-like of int, shape (n_queries,)
        Zero-based column of the viewed stimulus for each query. Removing this
        column creates the target-absent menu.
    omitted_foil : array-like of int, shape (n_queries,)
        Zero-based column of the distractor removed for the target-present menu.
        Its index must differ from the target in the same row.
    """

    def __init__(
        self,
        scores: ArrayLike,
        target: ArrayLike,
        omitted_foil: ArrayLike,
        *,
        config=_DEFAULT_SETTINGS,
    ):
        settings = _settings(config)
        gallery_size = settings["gallery_size"]
        self._false_acceptance_rate = settings["calibration_absent_far"]
        if gallery_size < 3 or not 0 <= self._false_acceptance_rate <= 1:
            raise ValueError(
                "Scoring requires at least 3 candidates and a false acceptance rate in [0, 1]"
            )
        scores = np.asarray(scores)
        if scores.ndim != 2 or scores.shape[1] != gallery_size or len(scores) == 0:
            raise ValueError(
                f"Expected nonempty full_scores with shape (n_queries, {gallery_size})"
            )
        if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
            raise ValueError("full_scores must contain finite real scores")

        target = np.asarray(target)
        omitted_foil = np.asarray(omitted_foil)
        for name, indices in (("target", target), ("omitted_foil", omitted_foil)):
            if indices.shape != (len(scores),) or indices.dtype.kind not in "iu":
                raise ValueError(
                    f"{name} must contain one integer column index per query"
                )
            if (indices < 0).any() or (indices >= gallery_size).any():
                raise ValueError(
                    f"{name} columns must be between 0 and {gallery_size - 1}"
                )
        if (target == omitted_foil).any():
            raise ValueError("The omitted foil must differ from the target in each query")

        self._menu_columns = np.column_stack((target, omitted_foil))
        rows = np.arange(len(scores))
        self._truth = scores[rows, target]
        self._rank = (scores >= self._truth[:, None]).sum(axis=1)

        # The two 199-image menus share 198 distractors. Only their last item differs.
        columns = np.arange(gallery_size)
        shared = (columns != target[:, None]) & (columns != omitted_foil[:, None])
        best_distractor = scores.max(axis=1, where=shared, initial=scores.min())
        self._present_max = np.maximum(best_distractor, self._truth)
        self._absent_max = np.maximum(best_distractor, scores[rows, omitted_foil])
        self._present_correct = self._truth > best_distractor

    @classmethod
    def from_npz(
        cls, path: str | Path, *, config=_DEFAULT_SETTINGS
    ) -> "ImageRetrievalScores":
        """Read the score matrix and the two column vectors saved for this split."""
        with np.load(path, allow_pickle=False) as arrays:
            return cls(
                arrays["full_scores"],
                arrays["target"],
                arrays["omitted_foil"],
                config=config,
            )

    def calibration_threshold(self) -> float:
        """Configured upper quantile of target-absent maxima on calibration queries."""
        return float(
            np.quantile(
                self._absent_max, 1 - self._false_acceptance_rate, method="higher"
            )
        )

    def closed_metrics(self) -> dict:
        """Rank the target among all 200 images, assigning the worst tied rank."""
        return {
            "n": len(self._rank),
            "top1": float(np.mean(self._rank == 1)),
            "top5": float(np.mean(self._rank <= 5)),
            "mean_rank": float(self._rank.mean()),
            "mean_target_score": float(self._truth.mean()),
        }

    def acceptance_metrics(self, threshold: float) -> dict:
        """Apply the same cosine-similarity cutoff to both 199-image menus.

        Parameters
        ----------
        threshold : float
            Cutoff determined from calibration queries. A query is accepted if
            its highest menu score strictly exceeds this value.

        Returns
        -------
        dict
            Acceptance counts and rates across queries. A tied winner counts as
            incorrect. Conditional accuracy is ``None`` if no query was accepted.
        """
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")
        accepted = self._present_max > threshold
        absent_accepted = self._absent_max > threshold
        correct = accepted & self._present_correct
        wrong = accepted & ~self._present_correct
        n_accepted = int(accepted.sum())
        n_correct = int(correct.sum())
        return {
            "n": len(accepted),
            "threshold": float(threshold),
            "present_accepted_n": n_accepted,
            "present_correct_accepted_n": n_correct,
            "present_wrong_accepted_n": n_accepted - n_correct,
            "absent_accepted_n": int(absent_accepted.sum()),
            "present_correct_accepted_rate": float(correct.mean()),
            "present_wrong_accepted_rate": float(wrong.mean()),
            "present_acceptance": float(accepted.mean()),
            "absent_false_acceptance": float(absent_accepted.mean()),
            "present_accuracy_if_accepted": n_correct / n_accepted
            if n_accepted
            else None,
            "present_forced_accuracy": float(self._present_correct.mean()),
        }

    def calibration_report(self) -> dict:
        """Summarize calibration at its own cutoff."""
        threshold = self.calibration_threshold()
        return {
            "threshold": threshold,
            "calibration": self.acceptance_metrics(threshold),
            "calibration_closed": self.closed_metrics(),
        }

    def test_report(self, threshold: float) -> dict:
        """Summarize held-out retrieval at a previously calibrated cutoff."""
        return {
            "test": self.acceptance_metrics(threshold),
            "test_closed": self.closed_metrics(),
        }


def _require_separate_splits(calibration_file: str | Path, test_file: str | Path) -> None:
    if Path(calibration_file).samefile(test_file):
        raise ValueError("Use separate calibration and test files")


def evaluate(
    calibration_file: str | Path, test_file: str | Path, *, config=_DEFAULT_SETTINGS
) -> dict:
    """Calibrate on one split and report the same operating point on held-out scores."""
    _require_separate_splits(calibration_file, test_file)
    settings = _settings(config)
    calibration = ImageRetrievalScores.from_npz(
        calibration_file, config=settings
    ).calibration_report()
    test = ImageRetrievalScores.from_npz(test_file, config=settings)
    return {**calibration, **test.test_report(calibration["threshold"])}


def _load_conditions(
    folder: Path, split: str, repeat: str, settings: dict
) -> Iterator[tuple[str, ImageRetrievalScores]]:
    aligned_menus = None
    for name in ("aligned", "pairing_control", "no_eeg_prior"):
        suffix = f"R{repeat}_{name}.npz"
        path = folder / f"{split}_{suffix}"
        if split == "test":
            _require_separate_splits(folder / f"calibration_{suffix}", path)
        scores = ImageRetrievalScores.from_npz(path, config=settings)
        if aligned_menus is None:
            aligned_menus = scores._menu_columns
        elif not np.array_equal(scores._menu_columns, aligned_menus):
            raise ValueError(
                f"{path.name} has different target or foil columns from aligned"
            )
        yield name, scores


def evaluate_conditions(score_dir: str | Path, *, config=_DEFAULT_SETTINGS) -> dict:
    """Evaluate both repetition counts and all three EEG pairing conditions.

    Parameters
    ----------
    score_dir : str or pathlib.Path
        Directory containing twelve calibration and test score archives for one
        participant and model. R1 uses single trials and R4 uses four-trial averages.

    Returns
    -------
    dict
        Reports keyed under ``conditions`` by repetition count and condition.
        Each test split is scored at its own calibration cutoff and at the
        aligned cutoff for the same repetition count.
    """
    settings = _settings(config)
    folder = Path(score_dir)
    conditions = {}
    for repeat in ("1", "4"):
        conditions[repeat] = {
            name: scores.calibration_report()
            for name, scores in _load_conditions(folder, "calibration", repeat, settings)
        }

    for repeat, reports in conditions.items():
        aligned_threshold = reports["aligned"]["threshold"]
        for name, scores in _load_conditions(folder, "test", repeat, settings):
            report = reports[name]
            report.update(scores.test_report(report["threshold"]))
            report["test_at_aligned_threshold"] = scores.acceptance_metrics(
                aligned_threshold
            )
    return {"conditions": conditions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--scores-dir",
        type=Path,
        help="Directory of R1/R4 scores for one model and participant",
    )
    inputs.add_argument("--calibration", type=Path, help="Calibration score NPZ")
    parser.add_argument("--test", type=Path, help="Held-out score NPZ for --calibration")
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_SETTINGS,
        help="Retrieval JSON settings for gallery size and calibration false acceptance rate",
    )
    args = parser.parse_args()
    if args.scores_dir is not None:
        if args.test is not None:
            parser.error("--test must be used with --calibration")
        result = evaluate_conditions(args.scores_dir, config=args.config)
    else:
        if args.test is None:
            parser.error("--calibration requires --test")
        result = evaluate(args.calibration, args.test, config=args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
