import numpy as np

from .scoring import ImageRetrievalScores, evaluate


def test_tied_rank_and_target_present_menu():
    scores = np.zeros((2, 200))
    scores[:, 1] = 0.5  # Target
    scores[:, 8] = 0.75  # Omitted from the target-present menu
    scores[1, 9] = 0.5  # The target ties a remaining distractor on the second query.
    result = ImageRetrievalScores(scores, target=[1, 1], omitted_foil=[8, 8])

    assert result.closed_metrics()["mean_rank"] == 2.5  # Ranks 2 and 3
    accepted = result.acceptance_metrics(0.25)
    assert accepted["present_correct_accepted_n"] == 1
    assert accepted["present_wrong_accepted_n"] == 1


def test_held_out_scores_use_strict_calibration_cutoff(tmp_path):
    calibration = tmp_path / "calibration.npz"
    test = tmp_path / "test.npz"
    scores = np.zeros((2, 200))
    scores[:, 1] = [0.0, 0.5]  # The higher 95th percentile is 0.5.
    np.savez(calibration, full_scores=scores, target=[0, 0], omitted_foil=[1, 1])
    scores[:, 1] = [0.5, 0.75]
    np.savez(test, full_scores=scores, target=[0, 0], omitted_foil=[1, 1])

    report = evaluate(calibration, test)
    assert report["threshold"] == 0.5
    assert report["test"]["absent_accepted_n"] == 1


def test_scoring_uses_configured_gallery_and_calibration_rate(tmp_path):
    config = tmp_path / "scoring.json"
    config.write_text('{"gallery_size": 4, "calibration_absent_far": 0.5}')
    scores = np.zeros((4, 4))
    scores[:, 1] = [0, 1, 2, 3]
    for split in ("calibration", "test"):
        np.savez(
            tmp_path / f"{split}.npz",
            full_scores=scores,
            target=[0] * 4,
            omitted_foil=[1] * 4,
        )

    report = evaluate(tmp_path / "calibration.npz", tmp_path / "test.npz", config=config)
    assert report["threshold"] == 2
    assert report["test"]["absent_accepted_n"] == 1
