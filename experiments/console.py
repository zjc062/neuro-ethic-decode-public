"""Capture console output and native Exca run information for a catalog step."""

from __future__ import annotations

import codecs
import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path


class _NativeRun(logging.Handler):
    """Observe identifiers and epoch metrics from the current native experiment."""

    def __init__(self, observed: dict[str, str], on_epoch) -> None:
        super().__init__()
        self.observed = observed
        self.on_epoch = on_epoch
        self.epoch_process = os.getpid()

    def emit(self, record: logging.LogRecord) -> None:
        if os.getpid() != self.epoch_process:
            return
        if hasattr(record, "exca_uid") and hasattr(record, "exca_folder"):
            self.observed.update(exca_uid=record.exca_uid, exca_folder=record.exca_folder)
        if hasattr(record, "fit_epoch") and self.on_epoch is not None:
            # The native callback attaches both fields to its LogRecord.
            metrics: dict[str, float] = getattr(record, "fit_metrics")
            self.on_epoch(record.fit_epoch, metrics)


def _fileno(stream):
    try:
        return stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _replace_handler_stream(old, new):
    """Keep library handlers attached to the active notebook or redirected stream."""
    loggers = [logging.root, *logging.Logger.manager.loggerDict.copy().values()]
    for logger in loggers:
        if isinstance(logger, logging.Logger):
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream is old:
                    handler.setStream(new)


@contextlib.contextmanager
def _console_channel(name, descriptor, log):
    """Mirror one descriptor to its original console and the step log."""
    original = getattr(sys, name)
    with contextlib.ExitStack() as stack:
        original.flush()
        saved = os.dup(descriptor)
        stack.callback(os.close, saved)
        # A regular file stays writable for library workers that outlive the step.
        # A pipe would keep the caller waiting for them to close their descriptors.
        spool = stack.enter_context(tempfile.TemporaryFile())
        os.dup2(spool.fileno(), descriptor)
        stack.callback(os.dup2, saved, descriptor)
        conventional = _fileno(original) == descriptor
        encoding = getattr(original, "encoding", None) or "utf-8"
        if not conventional:
            # Notebook streams and redirect_stdout/StringIO do not write to fd 1/2.
            stream = stack.enter_context(
                os.fdopen(os.dup(descriptor), "w", buffering=1, encoding=encoding)
            )
            _replace_handler_stream(original, stream)
            stack.callback(_replace_handler_stream, stream, original)
            stack.enter_context(getattr(contextlib, "redirect_" + name)(stream))
        decoder = codecs.getincrementaldecoder(encoding)("replace")
        offset = 0

        def forward():
            nonlocal offset
            remaining = os.fstat(spool.fileno()).st_size - offset
            while remaining:
                data = os.pread(spool.fileno(), min(remaining, 65536), offset)
                if not data:
                    break
                offset += len(data)
                remaining -= len(data)
                log.write(data)
                if conventional:
                    view = memoryview(data)
                    while view:
                        written = os.write(saved, view)
                        view = view[written:]
                else:
                    original.write(decoder.decode(data))
                    original.flush()

        yield forward


@contextlib.contextmanager
def capture_logs(
    path: Path,
    *,
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
) -> Iterator[dict[str, str]]:
    """Mirror the step's Python, native and subprocess console output on POSIX.

    Parameters
    ----------
    path : pathlib.Path
        Destination for combined standard output and standard error.
    on_epoch : callable, optional
        Receive the one-based fit epoch and its measured training or validation scalars.

    Yields
    ------
    dict of str to str
        Native Exca UID and folder when a NeuralBench fit reports them.
    """
    observed: dict[str, str] = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        log = stack.enter_context(path.open("ab", buffering=0))
        channels = [
            stack.enter_context(_console_channel(name, fd, log))
            for name, fd in (("stdout", 1), ("stderr", 2))
        ]
        observer = _NativeRun(observed, on_epoch)
        names = ["neuralbench.main"]
        if on_epoch is not None:
            names.append("neuralbench.callbacks")
            events = stack.enter_context(
                tempfile.NamedTemporaryFile(dir=path.parent, suffix=".jsonl")
            )
            key = "NEURALBENCH_EPOCH_EVENTS"
            previous = os.environ.get(key)
            os.environ[key] = str(Path(events.name).resolve())
            if previous is None:
                stack.callback(os.environ.pop, key, None)
            else:
                stack.callback(os.environ.__setitem__, key, previous)
        for name in names:
            logger = logging.getLogger(name)
            logger.addHandler(observer)
            stack.callback(logger.removeHandler, observer)
            stack.callback(logger.setLevel, logger.level)
            if logger.getEffectiveLevel() > logging.INFO:
                logger.setLevel(logging.INFO)

        stop = threading.Event()

        def forward():
            while not stop.wait(0.05):
                for channel in channels:
                    channel()

        monitor = threading.Thread(target=forward, name="step-console", daemon=True)
        monitor.start()
        try:
            yield observed
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                stop.set()
                monitor.join()
                for channel in channels:
                    channel()
                if on_epoch is not None:
                    # Spawned rank-zero workers cannot call the parent's tracking client.
                    for line in events:
                        epoch, metrics = json.loads(line)
                        on_epoch(epoch, metrics)
