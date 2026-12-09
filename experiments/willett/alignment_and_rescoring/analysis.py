"""Run the Willett released-test decoding stages and analyze paired speech errors."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from .metrics import aggregate, session_estimates


def native_stage(
    stage, python, data_dir, external_repo=None, output_dir=None, opt_dir=None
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
    subprocess.run(
        [
            Path(executable).absolute(),
            "-m",
            "experiments.willett.alignment_and_rescoring.released_decoder",
            stage,
            *paths,
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )


def analyze_factorial(paired_rows=None, output=None, *, output_dir=None):
    """Summarize the fixed within-session alignment × OPT comparison.

    Parameters
    ----------
    paired_rows : str or pathlib.Path, optional
        Published JSONL with one row per retained recipient, with aligned and
        donor edit counts for the same reference. The comparison has 591
        recipients across 15 sessions of one participant. Defaults to
        ``paired_rows.jsonl`` in output_dir.
    output : str or pathlib.Path, optional
        Destination for the overall and per-session word-error counts and rates.
        Defaults to ``alignment_rescoring.json`` in output_dir.
    output_dir : str or pathlib.Path, optional
        Run directory used for either omitted path. Explicit file paths are
        used as given, including paths relative to the working directory.

    Returns
    -------
    dict
        Four cell estimates, error transitions and difference-in-differences
        computed with reference-word denominators.
    """
    if output_dir is None and (not paired_rows or not output):
        raise TypeError("Specify output_dir or both paired_rows and output")
    paired_rows = paired_rows or Path(output_dir) / "paired_rows.jsonl"
    path = Path(output) if output else Path(output_dir) / "alignment_rescoring.json"
    with Path(paired_rows).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    sessions = sorted({row["session"] for row in rows})
    if (
        len(rows) != 591
        or len({row["sample_id"] for row in rows}) != 591
        or len(sessions) != 15
    ):
        raise ValueError("Expected the 591 distinct matched trials across 15 sessions")
    summary = {
        "status": "complete",
        "input": str(paired_rows),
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


def prepare_opt(opt_dir):
    """Fetch the fixed OPT checkpoint and tokenizer used for N-best rescoring.

    Parameters
    ----------
    opt_dir : str or pathlib.Path
        Local model directory used by the CUDA inference stage.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="facebook/opt-6.7b",
        revision="a45aa65bbeb77c1558bc99bedc6779195462dab0",
        local_dir=str(opt_dir),
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "merges.txt",
            "vocab.json",
            "pytorch_model*.bin",
            "pytorch_model.bin.index.json",
        ],
    )
