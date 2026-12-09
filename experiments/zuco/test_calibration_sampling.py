from .calibration.export import group_schedule


def test_calibration_batches_keep_the_original_sentence_window_order():
    windows = {
        "First sentence.": [0, 4],
        "Second sentence.": [1, 5],
        "A third sentence.": [2, 6],
        "La última frase.": [3, 7],
    }
    batches, coverage_steps = group_schedule(windows, 3, seed=33, steps=5)

    assert coverage_steps == 3
    assert batches.tolist() == [
        [6, 1, 7],
        [4, 2, 5],
        [3, 0, 2],
        [0, 3, 1],
        [5, 6, 4],
    ]
