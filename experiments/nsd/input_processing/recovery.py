"""Recover historical NSD test targets and their paired evaluations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.torch_version import TorchVersion

from . import data, evaluate
from .figure_brief import check_baseline_controls
from .fit import frozen


def _copy_repaired(source, destination):
    """Read the archived version string and retain the image IDs and tensor."""
    with torch.serialization.safe_globals([TorchVersion]):
        original = torch.load(source, map_location="cpu", weights_only=True)
    torch.save(
        {"image_ids": original["image_ids"], "features": original["features"]},
        destination,
    )


def recover(config_path, original_targets):
    """Recover the historical target cache and finish the frozen evaluation pair.

    Parameters
    ----------
    config_path : path-like
        CPU study settings, pointing to all selected baseline and spatial fits.
    original_targets : path-like
        Original pre-repair TEST_targets.pt from the interrupted historical run.

    Returns
    -------
    tuple of pathlib.Path
        Baseline and matched spatial cohort evaluations.
    """
    c = data.load_config(config_path)
    baseline_fits = {str(s): frozen(c, s) for s in c["subjects"]}
    spatial_fits = {str(s): frozen(c, s, True) for s in c["subjects"]}
    baseline = Path(c["output"]) / "evaluation/complete.json"
    spatial = Path(c["spatial_output"]) / "evaluation/complete.json"
    with TemporaryDirectory() as tmp:
        repaired = Path(tmp) / "repaired.pt"
        _copy_repaired(original_targets, repaired)
        if baseline.exists():
            completed = json.loads(baseline.read_text())
            saved = baseline.parent / "test_targets.pt"
            evaluate.check_evaluated_fits(completed, baseline_fits)
            _, saved_features = data.test_targets(c, saved, output=repaired.parent)
            _, repaired_features = data.test_targets(c, repaired, output=repaired.parent)
            if not torch.equal(saved_features, repaired_features):
                raise ValueError("Existing baseline uses different test target features")
        else:
            evaluate.evaluate(config_path, repaired)
        if spatial.exists():
            completed = json.loads(spatial.read_text())
            evaluate.check_evaluated_fits(completed, spatial_fits)
            check_baseline_controls(completed, json.loads(baseline.read_text()))
        else:
            evaluate.evaluate_spatial(config_path)
    return baseline, spatial
