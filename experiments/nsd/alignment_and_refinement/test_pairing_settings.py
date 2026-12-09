import csv
import json

import numpy as np
import pytest

from .generation import read_stage_seeds
from .inputs import read_plan


def test_recipient_order_comes_from_settings(tmp_path):
    gallery = tmp_path / "ids.npy"
    np.save(gallery, [8, 5, 3, 13])
    config = tmp_path / "pairing.json"
    config.write_text(json.dumps({"gallery_size": 4, "selected_image_ids": [13, 5]}))
    assert read_plan(gallery, config) == ([8, 5, 3, 13], [13, 5])

    config.write_text(json.dumps({"gallery_size": 4, "selected_image_ids": [13, 1]}))
    with pytest.raises(ValueError, match="distinct images"):
        read_plan(gallery, config)


def test_seed_table_rejects_missing_and_duplicate_recipients(tmp_path):
    path = tmp_path / "sampling.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("subject", "recipient", "prior", "caption", "unclip", "blurry", "refinement")
        )
        writer.writerow((1, 9, 1, 2, 3, 4, 5))
        writer.writerow((2, 9, 6, 7, 8, 9, 10))
    assert read_stage_seeds(path, 1, [9])[9]["caption"] == 2
    assert read_stage_seeds(path, 2, [9])[9]["caption"] == 7
    with pytest.raises(ValueError, match="do not match"):
        read_stage_seeds(path, 1, [9, 11])
    with path.open("a", newline="") as handle:
        csv.writer(handle).writerow((1, 9, 11, 12, 13, 14, 15))
    with pytest.raises(ValueError, match="Duplicate seed row"):
        read_stage_seeds(path, 1, [9])
