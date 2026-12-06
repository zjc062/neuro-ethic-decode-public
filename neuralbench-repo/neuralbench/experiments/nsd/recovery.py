"""Recover the authenticated historical NSD TEST target cache and its paired evaluations."""

import hashlib
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .training import data, evaluate
from .training.fit import frozen, identity

ORIGINAL_SHA256 = "e5f6099a83c87c0cb6541cb6affc7f27c489bfac6abe5347c93a93dc04069b07"
ORIGINAL_BYTES = 2053656
MEMBER_DIGESTS = {
    "TEST_targets.pt.tmp/data.pkl": [
        "1ddc28dd4e4043f87eb3457a43556cf5f76812cc34a8b9445436571c3835168d",
        "a287824dd600cd31eb01708af5294ad5cbb2278f928f2c726802f2f4b2311aa3",
    ],
    "TEST_targets.pt.tmp/byteorder": [
        "180ca01b95f0dfdd36fbb600e51cf6e46c8ef468de56b017847886fefaf7b6f9",
        "180ca01b95f0dfdd36fbb600e51cf6e46c8ef468de56b017847886fefaf7b6f9",
    ],
    "TEST_targets.pt.tmp/data/0": [
        "4d7a44018489ff0a020cf71db59ff44a57c99eeea45dfe6e8609f60162b47c16",
        "4d7a44018489ff0a020cf71db59ff44a57c99eeea45dfe6e8609f60162b47c16",
    ],
    "TEST_targets.pt.tmp/version": [
        "1121cfccd5913f0a63fec40a6ffd44ea64f9dc135c66634ba001d10bcf4302a2",
        "1121cfccd5913f0a63fec40a6ffd44ea64f9dc135c66634ba001d10bcf4302a2",
    ],
    "TEST_targets.pt.tmp/.data/serialization_id": [
        "e265fb2c087839b5be8473b64ea5a3a3a6c13e94918238625c59aa774b08e225",
        "e265fb2c087839b5be8473b64ea5a3a3a6c13e94918238625c59aa774b08e225",
    ],
}


def _copy_repaired(source, destination):
    """Preserve the archived tensor storage and normalize only its known version field."""
    # This historical source is uniquely identified before reading any archive metadata.
    with Path(source).open("rb") as stream:
        if stream.seek(0, 2) != ORIGINAL_BYTES:
            raise ValueError("Unexpected historical TEST archive length")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != ORIGINAL_SHA256:
            raise ValueError("Historical TEST archive digest differs")
        stream.seek(0)
        with (
            zipfile.ZipFile(stream) as archive,
            zipfile.ZipFile(destination, "w") as output,
        ):
            if set(archive.namelist()) != MEMBER_DIGESTS.keys():
                raise ValueError("Unexpected historical TEST archive members")
            output.comment = archive.comment
            for entry in archive.infolist():
                value = archive.read(entry)
                if hashlib.sha256(value).hexdigest() != MEMBER_DIGESTS[entry.filename][0]:
                    raise ValueError("Original cache member differs")
                if entry.filename.endswith("/data.pkl"):
                    # The original pickle only wraps the serialized torch version string.
                    # Both byte spans and the resulting full-member digest were verified
                    # in the native repair against this exact source fingerprint.
                    value = value[:4162] + value[4198:4216] + value[4220:]
                if hashlib.sha256(value).hexdigest() != MEMBER_DIGESTS[entry.filename][1]:
                    raise ValueError("Repaired cache member differs")
                output.writestr(entry, value)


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
    for subject in c["subjects"]:
        frozen(c, subject)
        frozen(c, subject, True)
    baseline = Path(c["output"]) / "evaluation/complete.json"
    spatial = Path(c["spatial_output"]) / "evaluation/complete.json"
    with TemporaryDirectory() as tmp:
        repaired = Path(tmp) / "repaired.pt"
        _copy_repaired(original_targets, repaired)
        if baseline.exists():
            completed = json.loads(baseline.read_text())
            saved = baseline.parent / "test_targets.pt"
            if (
                identity(saved)["sha256"] != identity(repaired)["sha256"]
                or completed["target_features"]["sha256"] != identity(saved)["sha256"]
                or completed["freeze"] != {str(s): frozen(c, s) for s in c["subjects"]}
            ):
                raise ValueError("Existing baseline differs from the recovery inputs")
        else:
            evaluate.evaluate(config_path, repaired)
        if spatial.exists():
            completed = json.loads(spatial.read_text())
            if completed["baseline_evaluation"]["sha256"] != identity(baseline)[
                "sha256"
            ] or completed["freeze"] != {
                str(s): frozen(c, s, True) for s in c["subjects"]
            }:
                raise ValueError(
                    "Existing spatial evaluation differs from the frozen pair"
                )
        else:
            evaluate.evaluate_spatial(config_path)
    return baseline, spatial
