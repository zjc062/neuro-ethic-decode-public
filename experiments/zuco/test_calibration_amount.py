"""Historical dose designs and profiles can resume after settings move."""

import json

import pytest

from .calibration_amount import run_person


@pytest.mark.parametrize(
    ("design_changes", "profile_changes", "error"),
    [
        ({}, {}, None),
        ({"adaptation_steps": 10}, {}, "Dose settings differ"),
        ({}, {"source_config": "custom/access.json"}, "different design"),
    ],
)
def test_resume_saved_dose(design_changes, profile_changes, error, tmp_path):
    config = {
        "source_config": "settings/configs/zuco/calibration.json",
        "adaptation_steps": 20,
        "doses": ["half_span", "full_prefix"],
        "results": str(tmp_path / "results"),
        "scratch": str(tmp_path / "scratch"),
    }
    saved = {**config, "source_config": "settings/configs/zuco/access.json"}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "results"
    output.mkdir()
    person = {"subject": "ZuCo/example", "label": "example"}
    (output / "prefix_dose_design.json").write_text(
        json.dumps({"participants": [person], "config": {**saved, **design_changes}})
    )
    (output / "profile.json").write_text(
        json.dumps({"subject": person["subject"], "config": {**saved, **profile_changes}})
    )
    for dose in config["doses"]:
        scratch = tmp_path / "scratch" / person["label"] / dose
        result = output / person["label"] / dose
        scratch.mkdir(parents=True)
        result.mkdir(parents=True)
        (scratch / "prefix_labeled_final.pt").touch()
        (result / "prefix_labeled_complete.json").touch()

    if error is None:
        run_person(path, 0, score_test=False)
    else:
        with pytest.raises(ValueError, match=error):
            run_person(path, 0, score_test=False)


def test_old_fold_uses_the_published_optimizer_settings():
    from .calibration.protocol import read, same_config, training_settings

    current = read("settings/configs/zuco/calibration.json")
    previous = {
        k: v for k, v in current.items() if k not in {"training", "preprocessing"}
    }
    assert training_settings(previous) == current["training"]
    assert same_config(previous, current)
    changed = dict(current, training={**current["training"], "learning_rate": 0.01})
    assert not same_config(previous, changed)
    changed = dict(current, preprocessing={**current["preprocessing"], "notch_hz": [50]})
    assert not same_config(previous, changed)


def test_prepare_design_accepts_old_source_path_and_checks_participants(
    tmp_path, monkeypatch
):
    from .calibration_amount import prepare_design

    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "settings/configs/zuco"
    directory.mkdir(parents=True)
    (directory / "calibration.json").write_text(json.dumps({"results": str(tmp_path)}))
    (tmp_path / "access_contract.json").write_text(json.dumps({"contracts": []}))
    config = {
        "source_config": "settings/configs/zuco/calibration.json",
        "results": str(tmp_path),
    }
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(config))
    design = {
        "config": {**config, "source_config": "settings/configs/zuco/access.json"},
        "participants": [],
        "query_count": 0,
    }
    archive = tmp_path / "dose_manifest.json"
    archive.write_text(json.dumps(design))
    prepare_design(settings)
    result = tmp_path / "prefix_dose_design.json"
    assert json.loads(result.read_text()) == {**design, "config": config}
    result.unlink()
    design["participants"] = [{"subject": "changed"}]
    archive.write_text(json.dumps(design))
    with pytest.raises(ValueError, match="changed dose settings"):
        prepare_design(settings)
