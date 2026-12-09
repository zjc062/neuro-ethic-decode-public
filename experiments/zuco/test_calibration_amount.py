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
