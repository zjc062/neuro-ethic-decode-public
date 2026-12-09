"""MLflow records for the scientific functions selected by the paper catalog."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import traceback
from collections.abc import Mapping
from contextlib import contextmanager
from itertools import groupby
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

_CREDENTIAL_NAME = (
    r"(?:authorization|token|password|passwd|secret|api[_-]key|credentials?|"
    r"cookie|access[_-]key(?:[_-]id)?|secret[_-]key)"
)
_CREDENTIAL_KEY = re.compile(r"(?:^|[_-])" + _CREDENTIAL_NAME + r"$", re.I)
_URL = re.compile(r"https?://[^\s'\"<>]+", re.I)
_HTTP_HEADER = re.compile(
    r"\b((?:proxy-)?authorization|(?:set-)?cookie):[ \t]*[^\r\n]*", re.I
)
_ASSIGNMENT = re.compile(
    r"(?<![\w-])(?P<field>(?:[\w-]+[_-])?" + _CREDENTIAL_NAME + r"""['"]?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|(?:Bearer|Basic)\s+[^\s,;}\]]+|[^\s,;}\]]+)""",
    re.I,
)


def _public_text(text):
    """Remove HTTP credentials and signed URL parameters from stored log text."""

    def url(match):
        try:
            parts = urlsplit(match[0])
            return urlunsplit(
                (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", "")
            )
        except ValueError:
            return "<redacted URL>"

    text = _HTTP_HEADER.sub(r"\1: <redacted>", _URL.sub(url, text))
    return _ASSIGNMENT.sub(r"\g<field><redacted>", text)


def summarize_result(result, paths):
    """Select finite aggregate scores from a scientific function's returned mapping.

    Parameters
    ----------
    result : object
        The function's return value. A mapping may contain a scalar ``metrics``
        dictionary or named fields such as ``test/accuracy``.
    paths : sequence of str
        Additional scalar fields to record. Dots select nested dictionary keys.

    Returns
    -------
    dict
        JSON-compatible metrics and acquisition provenance. Arrays and individual
        predictions stay in the scientific outputs.
    """
    result = result if isinstance(result, Mapping) else {}
    source = result.get("metrics")
    scores = dict(source) if isinstance(source, Mapping) else {}
    scores.update(
        (k, v)
        for k, v in result.items()
        if isinstance(k, str) and k.startswith(("train/", "val/", "test/"))
    )
    for path in paths:
        value = result
        for key in path.split("."):
            value = value.get(key) if isinstance(value, Mapping) else None
        if (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            scores[path] = value
        else:
            print(f"MLflow: result has no finite scalar at {path!r}", file=sys.stderr)
    metrics = {
        k: float(v)
        for k, v in scores.items()
        if isinstance(k, str)
        and isinstance(v, Real)
        and not isinstance(v, bool)
        and math.isfinite(v)
    }
    acquisition = result.get("acquisition")
    tags = (
        {"acquisition": acquisition}
        if isinstance(acquisition, str)
        and acquisition in ("downloaded", "cached", "local")
        else {}
    )
    return {"metrics": metrics, "tags": tags}


def _public_argument(value):
    """Retain configured settings while removing credentials from keys and URLs."""
    if isinstance(value, Mapping):
        return {
            k: _public_argument(v)
            for k, v in value.items()
            if not _CREDENTIAL_KEY.search(str(k))
        }
    if isinstance(value, (list, tuple)):
        return [_public_argument(v) for v in value]
    if isinstance(value, str):
        return _public_text(value)
    return value


@contextmanager
def _handle_termination():
    """Allow the foreground runner to finalize a SIGTERM until a worker handles it."""

    def terminate(signum, frame):
        # Lightning composes this handler with its own. Its notifier and normal
        # checkpoint/exit sequence own the signal as soon as that happens.
        if signal.getsignal(signum) is terminate:
            raise SystemExit(128 + signum)

    install = (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )
    if install:
        signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        if install and signal.getsignal(signal.SIGTERM) is terminate:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)


class ExperimentTracker:
    """Record each workflow and its scientific calls in an MLflow experiment.

    Parameters
    ----------
    settings : dict
        The catalog's tracking settings. ``directory`` holds the local SQLite
        database and artifacts. ``experiment_name`` names the experiment in the
        MLflow UI. The ``MLFLOW_TRACKING_URI`` and ``MLFLOW_EXPERIMENT_NAME``
        environment variables override the configured destination and name.
    """

    def __init__(self, settings):
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        try:
            from mlflow import MlflowClient
            from mlflow.exceptions import MlflowException
        except ImportError as error:
            raise ValueError(
                "Install the tracking extra with pip install -e './neuralbench-repo[tracking]'"
            ) from error

        self.directory = Path(settings.get("directory", "runs/mlflow")).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        uri = (
            os.getenv("MLFLOW_TRACKING_URI")
            or f"sqlite:///{self.directory / 'tracking.db'}"
        )
        self.client = MlflowClient(tracking_uri=uri)
        name = os.getenv("MLFLOW_EXPERIMENT_NAME") or settings.get(
            "experiment_name", "paper-experiments"
        )
        experiment = self.client.get_experiment_by_name(name)
        if experiment is None:
            artifacts = (
                (self.directory / "artifacts").as_uri()
                if uri.startswith("sqlite:")
                else None
            )
            try:
                self.experiment_id = self.client.create_experiment(
                    name, artifact_location=artifacts
                )
            except MlflowException:
                experiment = self.client.get_experiment_by_name(name)
                if experiment is None:
                    raise
        if experiment is not None:
            self.experiment_id = experiment.experiment_id
        self.execution_id = uuid4().hex

    @contextmanager
    def _run(self, name, tags):
        run = self.client.create_run(
            self.experiment_id,
            run_name=name,
            tags={"execution_id": self.execution_id, **tags},
        )
        run_id = run.info.run_id
        try:
            yield run_id
        except BaseException as error:
            cancelled = isinstance(error, (KeyboardInterrupt, SystemExit)) or (
                isinstance(error, subprocess.CalledProcessError)
                and error.returncode in (-signal.SIGINT, -signal.SIGTERM)
            )
            self.client.set_terminated(run_id, "KILLED" if cancelled else "FAILED")
            raise
        else:
            self.client.set_terminated(run_id, "FINISHED")

    def execute(self, steps, datasets):
        """Run the planned calls and link parameters, measurements and console logs."""
        from mlflow.entities import Metric, Param, RunTag

        from .console import capture_logs

        for workflow, actions in groupby(steps, key=lambda step: step.experiment):
            tags = {"experiment": workflow, "dataset": ", ".join(datasets[workflow])}
            with _handle_termination(), self._run(workflow, tags) as parent:
                for step in actions:
                    name = f"{step.stage}: {step.call.split(':')[1]}"
                    stage_tags = {
                        **tags,
                        "mlflow.parentRunId": parent,
                        "stage": step.stage,
                        "call": step.call,
                        "python": step.python or sys.executable,
                    }
                    with (
                        self._run(name, stage_tags) as run_id,
                        TemporaryDirectory(dir=self.directory) as tmp,
                    ):
                        arguments = _public_argument(step.args)
                        params = [
                            Param(k, v if isinstance(v, str) else json.dumps(v))
                            for k, v in arguments.items()
                        ]
                        self.client.log_batch(run_id, params=params)
                        log = Path(tmp) / "captured.log"
                        started = monotonic()
                        observed = {}
                        last_epoch_timestamp = 0

                        def log_epoch(epoch, metrics):
                            # MLflow identifies a point by time, name, value and step.
                            nonlocal last_epoch_timestamp
                            last_epoch_timestamp = max(
                                time_ns() // 1_000_000, last_epoch_timestamp + 1
                            )
                            self.client.log_batch(
                                run_id,
                                metrics=[
                                    Metric(k, v, last_epoch_timestamp, epoch)
                                    for k, v in metrics.items()
                                ],
                            )

                        try:
                            with capture_logs(log, on_epoch=log_epoch) as observed:
                                print(
                                    f"{workflow}  {step.stage}  {step.call}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                try:
                                    report = step.execute(tracked=True)
                                except BaseException as error:
                                    # CalledProcessError prints the entire child command, including its args.
                                    message = (
                                        f"Child process exited with code {error.returncode}"
                                        if isinstance(
                                            error, subprocess.CalledProcessError
                                        )
                                        else str(error)
                                    )
                                    for frame, line in traceback.walk_tb(
                                        error.__traceback__
                                    ):
                                        print(
                                            f"  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}",
                                            file=sys.stderr,
                                        )
                                    print(
                                        f"{type(error).__name__}: {_public_text(message)}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    raise
                            timestamp = time_ns() // 1_000_000
                            self.client.log_batch(
                                run_id,
                                metrics=[
                                    Metric(k, v, timestamp, 0)
                                    for k, v in report["metrics"].items()
                                ],
                                tags=[RunTag(k, v) for k, v in report["tags"].items()],
                            )
                        finally:
                            self.client.log_metric(
                                run_id, "duration_s", monotonic() - started
                            )
                            for k in ("exca_uid", "exca_folder"):
                                if k in observed:
                                    self.client.set_tag(run_id, k, str(observed[k]))
                            if log.is_file():
                                artifact = Path(tmp) / "console.log"
                                with log.open(
                                    encoding="utf-8", errors="surrogateescape", newline=""
                                ) as source:
                                    with artifact.open(
                                        "w",
                                        encoding="utf-8",
                                        errors="surrogateescape",
                                        newline="",
                                    ) as output:
                                        for line in source:
                                            output.write(_public_text(line))
                                self.client.log_artifact(run_id, str(artifact))
