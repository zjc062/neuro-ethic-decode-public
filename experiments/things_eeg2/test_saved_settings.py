"""Resume THINGS-EEG2 runs saved before the experiment settings moved."""

import json

import pytest

from . import cbramod_pretraining, output_reliability, retrieval, session_transfer

OLD_BASE = "settings/configs/image_core/reference.json"
NEW_BASE = "settings/configs/things_eeg2/retrieval.json"


def test_contrastive_and_calibration_settings_survive_move():
    archived = {
        "base_config": OLD_BASE,
        "transfer_config": "settings/configs/image_core/transfer.json",
        "epochs": 50,
    }
    current = {
        "base_config": NEW_BASE,
        "transfer_config": "settings/configs/things_eeg2/session_transfer.json",
        "epochs": 50,
    }
    assert retrieval.same_retrieval_config(archived, current)
    assert retrieval.same_retrieval_config(
        {"contrastive_protocol": current}, {"contrastive_protocol": archived}
    )
    assert not retrieval.same_retrieval_config(archived, dict(current, epochs=49))
    assert not retrieval.same_retrieval_config(
        archived, dict(current, base_config="custom/retrieval.json")
    )
    assert not retrieval.same_retrieval_config({"output": OLD_BASE}, {"output": NEW_BASE})


def test_completed_session_transfer_validates_archived_identity(tmp_path):
    config = retrieval.read_json("settings/configs/things_eeg2/session_transfer.json")
    config.update(scratch=str(tmp_path / "scratch"), results=str(tmp_path / "results"))
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(config))
    cell = session_transfer.cells_for(config)[0]
    _, dest = session_transfer.roots(config, cell)
    completion = dest / "cell_complete.json"
    identity = {
        "settings": dict(config, base_config=OLD_BASE),
        "base_config": retrieval.read_json(NEW_BASE),
        "cell": cell,
    }
    retrieval.save_json(completion, {"identity": identity})
    session_transfer.run(path, 0)
    identity["base_config"]["seed"] += 1
    retrieval.save_json(completion, {"identity": identity})
    with pytest.raises(ValueError, match="another configuration"):
        session_transfer.run(path, 0)


def test_completed_cbramod_fit_validates_archived_settings(tmp_path):
    config = retrieval.read_json("settings/configs/things_eeg2/cbramod_pretraining.json")
    config["run_root"] = str(tmp_path)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(config))
    completion = tmp_path / "seed-33" / "sub-01" / "random" / "training_complete.json"
    record = {
        "config": dict(config, subject=1, seed=33, base_config=OLD_BASE),
        "base_config": retrieval.read_json(NEW_BASE),
        "arm": "random",
    }
    retrieval.save_json(completion, record)
    (completion.parent / "best.pt").touch()
    cbramod_pretraining.train(path, 1, "random", device="cpu")
    record["config"]["epochs"] -= 1
    retrieval.save_json(completion, record)
    with pytest.raises(ValueError, match="different protocol"):
        cbramod_pretraining.train(path, 1, "random", device="cpu")


def test_paired_training_accepts_an_arm_completed_before_the_move(tmp_path):
    record = {
        "base_config": {"seed": 33},
        "epochs_completed": 50,
        "optimizer_steps": 100,
        "fit_trials": 16,
        "steps_per_epoch": 2,
        "best_epoch": 3,
        "update_proof": {
            "finite_backbone_gradients": True,
            "first_conv_weight_max_change": 1,
        },
        "calibration_or_test_scored": False,
    }
    for arm, config_path in [("random", OLD_BASE), ("pretrained", NEW_BASE)]:
        record.update(arm=arm, config={"base_config": config_path, "seed": 33})
        path = tmp_path / arm / "training_complete.json"
        retrieval.save_json(path, record)
    match, _, _ = output_reliability.paired_training(1, tmp_path, 33, 50)
    assert match["paired_config_and_update_check"]
    record["config"]["base_config"] = "custom/retrieval.json"
    retrieval.save_json(path, record)
    with pytest.raises(ValueError, match="Unmatched config"):
        output_reliability.paired_training(1, tmp_path, 33, 50)
