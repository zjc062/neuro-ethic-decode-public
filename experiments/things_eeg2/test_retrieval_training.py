import numpy as np
import pandas as pd
import pytest
import torch

from . import retrieval
from .eegnet_training import train_fixed_updates


def test_raw_epoch_support_excludes_only_overlapping_samples():
    candidates = pd.DataFrame(
        {"source": ["session"] * 5, "onset_sample": [90, 91, 100, 109, 110]}
    )
    protected = candidates.iloc[[2]]
    assert retrieval.support_overlap(candidates, protected, 10).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]


def test_profile_resumes_only_with_matching_fit_trials_and_settings(tmp_path):
    rng = np.random.default_rng(73)
    epochs = rng.normal(size=(4, 63, 100)).astype(np.float32)
    targets = rng.normal(size=(4, 512)).astype(np.float32)
    image_rows = np.arange(4)
    source = tmp_path / "epochs.npy"
    np.save(source, epochs)
    checkpoint = tmp_path / "profile.pt"
    settings = {
        "updates": 2,
        "interval": 1,
        "batch_size": 2,
        "fit_trials": ["t0", "t1", "t2", "t3"],
        "input_files": [source],
        "profile_checkpoint": checkpoint,
    }

    def run(**changes):
        return train_fixed_updates(
            epochs,
            targets,
            image_rows,
            lambda model, norm: {"top1": 0.5, "top5": 1.0},
            **(settings | changes),
        )

    run(profile_only=True)
    resumed_history = run()[3]
    fresh_history = run(profile_checkpoint=None)[3]
    assert resumed_history[1:] == fresh_history[1:]
    with pytest.raises(ValueError, match="FIT trials or optimizer schedule changed"):
        run(fit_trials=list(reversed(settings["fit_trials"])))
    record = torch.load(checkpoint, weights_only=True)
    assert record["design"]["trial_ids"] == settings["fit_trials"]
    assert record["design"]["source_files"][0]["bytes"] == source.stat().st_size
    record["design"] = (33, 2, 1, 2, "older input record")
    torch.save(record, checkpoint)
    with pytest.warns(UserWarning, match="Repeating its first interval"):
        legacy_history = run()[3]
    assert legacy_history == fresh_history


def test_summary_uses_requested_bootstrap_draws(tmp_path):
    from .retrieval_summary import summarize

    config = {
        "subjects": [1, 2],
        "seed": 33,
        "scratch": str(tmp_path / "scores"),
        "results": str(tmp_path / "results"),
    }
    for subject in config["subjects"]:
        directory = tmp_path / "scores" / f"sub-{subject:02d}" / "ridge"
        directory.mkdir(parents=True)
        report = {
            "config": config,
            "subject": subject,
            "model": "ridge",
            "conditions": {},
        }
        for repeat in (1, 4):
            conditions = {}
            for variant in ("aligned", "pairing_control", "no_eeg_prior"):
                np.savez(
                    directory / f"test_R{repeat}_{variant}.npz",
                    target=[0, 1],
                    full_scores=[[0.9, 0.1], [0.2, 0.8]],
                    present_max=[0.9, 0.8],
                    absent_max=[0.1, 0.2],
                    present_correct=[True, True],
                )
                conditions[variant] = {"threshold": 0.5, "test": {}}
            report["conditions"][str(repeat)] = conditions
        retrieval.save_json(
            tmp_path / "results" / f"sub-{subject:02d}" / "ridge_results.json", report
        )
    summary = summarize(
        config, expected_subjects=2, training_config={"summary_bootstrap_draws": 7}
    )
    measure = summary["conditions"]["1"]["aligned"]["closed_top1"]
    assert measure["mean"] == 1.0
    assert "7 resamples" in measure["uncertainty"]
