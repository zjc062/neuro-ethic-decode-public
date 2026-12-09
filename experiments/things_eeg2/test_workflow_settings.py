import numpy as np

from .trial_averaging_metrics import derangement, packed_scores


def test_published_pairing_and_foil_selection():
    """Keep the original control assignments when loading the protocol from settings."""
    queries = [
        {
            "target_column": i,
            "stimulus_id": f"image-{i}",
            "query_id": f"query-{i}",
            "session_signature": str(i % 2),
        }
        for i in range(8)
    ]
    scores = np.zeros((len(queries), 200))
    np.testing.assert_array_equal(derangement(queries), [6, 3, 0, 5, 2, 7, 4, 1])
    np.testing.assert_array_equal(
        packed_scores(scores, queries)["omitted_foil"],
        [115, 182, 53, 107, 163, 128, 115, 143],
    )
