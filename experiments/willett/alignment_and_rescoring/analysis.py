"""Run the Willett released-test decoding stages and analyze paired speech errors."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from . import check_stage_protocol, load_settings
from .metrics import aggregate, session_estimates


def native_stage(
    stage,
    python,
    data_dir,
    external_repo=None,
    output_dir=None,
    opt_dir=None,
    *,
    config=None,
):
    """Run a stage selected by an older catalog in its original Python environment.

    The native CPU decoder uses Python 3.9, TensorFlow 2.7, PyTorch 1.13 and
    the upstream compiled WFST extension. OPT uses a separate CUDA environment
    with Transformers, Accelerate and bitsandbytes. Only local assets are used
    by the inference stages.

    Parameters
    ----------
    stage : str
        One of setup, rnn, nbest, opt, threegram, prior or analysis.
    python : str
        Interpreter for the stage, as an executable name or a path.
    data_dir : str
        Willett Dryad data directory containing the derived and LM releases.
    external_repo : str, optional
        Ignored. Older catalogs passed a SpeechBCI source directory here.
    output_dir : str
        Directory for intermediate trial/session products and reports.
    opt_dir : str
        Directory for the released OPT-6.7B weights and tokenizer.
    config : path-like, optional
        Willett workflow settings forwarded to the native interpreter.
    """
    import os
    import shutil

    executable = shutil.which(os.fspath(python))
    if executable is None:
        raise FileNotFoundError(f"SpeechBCI interpreter not found: {python}")
    if output_dir is None or opt_dir is None:
        raise TypeError("native_stage requires output_dir and opt_dir")
    paths = [Path(path).resolve() for path in (data_dir, output_dir, opt_dir)]
    # Import only the experiment namespace in the legacy runtime. NeuralBench
    # itself targets a newer Python and imports its training stack on startup.
    command = [
        Path(executable).absolute(),
        "-m",
        "experiments.willett.alignment_and_rescoring.released_decoder",
        stage,
        *paths,
    ]
    if config is not None:
        command.extend(["--config", Path(config).resolve()])
    subprocess.run(command, cwd=Path(__file__).resolve().parents[3], check=True)


def analyze_factorial(paired_rows=None, output=None, *, output_dir=None, config=None):
    """Summarize the fixed within-session alignment × OPT comparison.

    Parameters
    ----------
    paired_rows : str or pathlib.Path, optional
        Published JSONL with one row per retained recipient, with aligned and
        donor edit counts for the same reference. Defaults to
        ``paired_rows.jsonl`` in output_dir.
    output : str or pathlib.Path, optional
        Destination for the overall and per-session word-error counts and rates.
        Defaults to ``alignment_rescoring.json`` in output_dir.
    output_dir : str or pathlib.Path, optional
        Run directory used for either omitted path. Explicit file paths are
        used as given, including paths relative to the working directory.
    config : path-like, optional
        Willett settings specifying the matched trial count and evaluation sessions.

    Returns
    -------
    dict
        Four cell estimates, error transitions and difference-in-differences
        computed with reference-word denominators.
    """
    if output_dir is None and (not paired_rows or not output):
        raise TypeError("Specify output_dir or both paired_rows and output")
    data_path = (
        Path(paired_rows) if paired_rows else Path(output_dir) / "paired_rows.jsonl"
    )
    path = Path(output) if output else Path(output_dir) / "alignment_rescoring.json"
    settings = load_settings(config)
    evaluation = settings["evaluation"]
    roster = evaluation["checkpoint_session_ids"]
    indices = evaluation["session_indices"]
    if not indices or any(
        type(i) is not int or not 0 <= i < len(roster) for i in indices
    ):
        raise ValueError(
            "Evaluation session index outside the released checkpoint roster"
        )
    expected_sessions = sorted(roster[i] for i in indices)
    if len(set(expected_sessions)) != len(indices):
        raise ValueError("Expected distinct evaluation sessions")
    with data_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    trials = evaluation["matched_trials"]
    if len(rows) != trials or len({row["sample_id"] for row in rows}) != trials:
        raise ValueError(f"Expected {trials} distinct matched trials")
    sessions = sorted({row["session"] for row in rows})
    if sessions != expected_sessions:
        raise ValueError("Paired rows do not contain the configured evaluation sessions")
    # New native runs record their protocol beside the rows; the archived standalone
    # rows were produced with the paper's published protocol.
    native_summary = data_path.with_name("paired_5gram_opt_summary.json")
    metadata = {}
    if data_path.name == "paired_rows.jsonl" and native_summary.is_file():
        metadata = json.loads(native_summary.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete_primary_case_study":
            raise ValueError("The paired native analysis has not completed")
        if sorted(s["session"] for s in metadata["sessions"]) != sessions:
            raise ValueError("Paired rows and native summary have different sessions")
    check_stage_protocol(metadata, settings, "analysis")
    summary = {
        "status": "complete",
        "input": str(data_path),
        "independent_participants": 1,
        "overall": aggregate(rows),
        "sessions": session_estimates(rows, sessions),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as tmp:
        json.dump(summary, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)
    return summary


def prepare_opt(opt_dir, config=None):
    """Fetch the configured OPT checkpoint and tokenizer for N-best rescoring.

    Parameters
    ----------
    opt_dir : str or pathlib.Path
        Local model directory used by the CUDA inference stage.
    config : path-like, optional
        Willett workflow settings with the model repository, ref and required files.
    """
    from huggingface_hub import snapshot_download

    model = load_settings(config)["opt"]
    snapshot_download(
        repo_id=model["repository"],
        revision=model["ref"],
        local_dir=str(opt_dir),
        allow_patterns=model["files"],
    )
