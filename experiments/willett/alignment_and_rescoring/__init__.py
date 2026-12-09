"""Settings for the released Willett speech-decoding workflow."""

import json
from pathlib import Path

SETTINGS_DIR = Path(__file__).resolve().parents[3] / "settings/configs/willett"


def load_settings(config=None):
    """Read the workflow settings, or reuse settings already loaded by a stage."""
    if isinstance(config, dict):
        return config
    if config is None:
        config = SETTINGS_DIR / "alignment_and_rescoring.json"
    return json.loads(Path(config).read_text(encoding="utf-8"))


def stage_protocol(settings, stage):
    """Collect the scientific inputs used to produce a Willett stage's outputs."""
    release = settings["release_data"]
    evaluation = settings["evaluation"]
    ids = evaluation["checkpoint_session_ids"]
    indices = evaluation["session_indices"]
    if (
        not indices
        or len(ids) != len(set(ids))
        or len(indices) != len(set(indices))
        or any(not isinstance(i, int) or i < 0 or i >= len(ids) for i in indices)
    ):
        raise ValueError(
            "Willett evaluation needs distinct valid sessions from the release roster"
        )
    protocol = {
        "checkpoint_settings": release["checkpoint_settings"],
        "tfrecord_directory": release["tfrecord_directory"],
        "session_indices": indices,
        "sessions": [ids[i] for i in indices],
        "trials_per_session": evaluation["trials_per_session"],
        "emission_classes": evaluation["emission_classes"],
    }
    if stage == "rnn":
        return protocol

    decoder = settings["word_decoder"]
    protocol["fivegram"] = decoder["fivegram"]
    protocol["graph_files"] = decoder["graph_files"]
    protocol["search"] = decoder["search"]
    build = settings["decoder_build"]
    protocol["decoder"] = {
        key: build[key] for key in ("repository", "ref", "wheel_version")
    }
    if stage == "nbest":
        return protocol

    protocol["opt_model"] = {key: settings["opt"][key] for key in ("repository", "ref")}
    protocol["rescoring"] = settings["rescoring"]
    if stage == "rescore":
        return protocol
    if stage != "analysis":
        raise ValueError(f"Unknown Willett stage for saved settings: {stage}")
    for key in ("duration_bin_seconds", "logit_frames_per_second", "matched_trials"):
        protocol[key] = evaluation[key]
    return protocol


def check_stage_protocol(report, settings, stage):
    """Validate a saved stage or interpret an unlabelled historical report with the paper settings."""
    recorded = report.get("protocol")
    if recorded is None:
        recorded = stage_protocol(load_settings(), stage)
    if recorded != stage_protocol(settings, stage):
        raise ValueError(
            f"Saved {stage} protocol differs from the requested Willett settings"
        )
