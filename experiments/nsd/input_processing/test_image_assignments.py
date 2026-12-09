import json

import h5py
import numpy as np
import pytest

from . import linear, membership
from .assignments import subject_assignments


def test_profile_and_mismatched_control_use_the_configured_image_order(tmp_path):
    table = tmp_path / "assignments.csv"
    table.write_text(
        "subject,image_id,partition,donor_order,profile_order\n"
        "5,3,train,1,0\n"
        "5,4,train,0,\n"
        "5,7,train,2,\n"
        "5,8,dev,,1\n"
    )
    config = tmp_path / "study.json"
    config.write_text(
        json.dumps(
            {
                "subjects": [5],
                "trials_per_image": 1,
                "test_target_count": 1,
                "image_assignments": str(table),
                "development_profile": {
                    "subject": 5,
                    "train_images": 1,
                    "development_images": 1,
                },
            }
        )
    )
    (tmp_path / "subj05_native_train_groups.json").write_text(
        json.dumps({"3": [0], "4": [1], "7": [2], "8": [3]})
    )
    candidate_rows = [
        {"global_trial": i, "split": "candidate_train_nonshared", "stimulus": image}
        for i, image in enumerate([3, 4, 7, 8])
    ]
    candidate_rows.append({"global_trial": 4, "split": "shared_test", "stimulus": 1})
    (tmp_path / "trial_rows.json").write_text(json.dumps({"5": candidate_rows}))
    with h5py.File(tmp_path / "coco_images_224_float16.hdf5", "w") as release:
        release.create_dataset(
            "images", (73000, 3, 224, 224), dtype="float16", chunks=(1, 3, 224, 224)
        )

    membership.prepare_profile(tmp_path, tmp_path, config_path=config)
    with np.load(tmp_path / "profile_pixels.npz") as sample:
        assert sample["image_ids"].tolist() == [3, 8]
    parts = json.loads((tmp_path / "image_splits.json").read_text())
    assert parts["participants"]["5"]["train_beta_rows"] == [0, 1, 2]
    assert parts["participants"]["5"]["dev_beta_rows"] == [3]
    assert linear.group_derangement([3, 4, 7], 5, table) == {4: 3, 3: 7, 7: 4}
    with pytest.raises(ValueError, match="training donor position"):
        linear.group_derangement([3, 8], 5, table)


def test_rejects_duplicate_donor_positions(tmp_path):
    table = tmp_path / "assignments.csv"
    table.write_text(
        "subject,image_id,partition,donor_order,profile_order\n"
        "1,1,train,0,\n1,2,train,0,\n"
    )
    with pytest.raises(ValueError, match="missing or repeated"):
        subject_assignments(table, subject=1)
