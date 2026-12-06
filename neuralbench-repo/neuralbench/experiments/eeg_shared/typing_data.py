"""Prepare Levy typing EEG epochs for the class-balanced and unweighted EEGNet fits."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..artifact_paths import renamed_path

EPOCH_INDEX_NAME = "epoch_index.json"
_PREVIOUS_INDEX_NAME = "epoch_manifest.json"


def epoch_index_path(path):
    """Find the recording-to-epoch-file index, including earlier cache layouts."""
    return renamed_path(path, EPOCH_INDEX_NAME, _PREVIOUS_INDEX_NAME)


def normalized_fit_config(config):
    """Read fit settings saved before or after the epoch index was renamed."""
    config = dict(config)
    if "epoch_manifest" in config:
        previous = config.pop("epoch_manifest")
        if "epoch_index" in config and epoch_index_path(
            config["epoch_index"]
        ) != epoch_index_path(previous):
            raise ValueError("The fit settings specify two different epoch indexes")
        config.setdefault("epoch_index", previous)
    if "epoch_index" in config:
        source = epoch_index_path(config["epoch_index"])
        # Two archived fit reports can be compared without the epoch files present.
        if source.name == _PREVIOUS_INDEX_NAME and not source.exists():
            source = source.with_name(EPOCH_INDEX_NAME)
        config["epoch_index"] = str(source)
    return config


class EEGRecording:
    """Read one multiplexed BrainVision EEG recording.

    Parameters
    ----------
    header_path : str or pathlib.Path
        BrainVision VHDR whose binary EEG and marker paths are relative to it.

    Attributes
    ----------
    channels : list of str
        All sensor names in acquisition order, including EOG.
    sfreq : float
        Sampling frequency in Hz.
    resolution : numpy.ndarray, shape (n_channels,)
        Header units per stored sample for each sensor.
    raw : numpy.memmap, shape (n_samples, n_channels)
        The recording on disk, before multiplying by channel resolution.
    """

    def __init__(self, header_path):
        from .typing_data_alignment import read_ini

        header_path = Path(header_path)
        header = read_ini(header_path)
        common = header["Common Infos"]
        if (common["DataFormat"], common["DataOrientation"]) != ("BINARY", "MULTIPLEXED"):
            raise ValueError(f"Unsupported BrainVision format in {header_path}")
        data = header_path.parent / common["DataFile"]
        self.marker_path = header_path.parent / common["MarkerFile"]
        self.sfreq = 1e6 / float(common["SamplingInterval"])
        channel_info = [value.split(",") for value in header["Channel Infos"].values()]
        self.channels = [row[0] for row in channel_info]
        self.resolution = np.asarray([float(row[2]) for row in channel_info])
        if len(channel_info) != int(common["NumberOfChannels"]):
            raise ValueError(f"Inconsistent channel count in {header_path}")
        formats = {"INT_16": "<i2", "INT_32": "<i4", "IEEE_FLOAT_32": "<f4"}
        dtype = np.dtype(formats[header["Binary Infos"]["BinaryFormat"]])
        self.n_samples, extra = divmod(
            data.stat().st_size, len(channel_info) * dtype.itemsize
        )
        if extra or not self.n_samples:
            raise ValueError(f"Incomplete EEG samples in {data}")
        self.raw = np.memmap(
            data, mode="r", dtype=dtype, shape=(self.n_samples, len(channel_info))
        )

    def epochs(self, times, splits, offsets):
        """Average samples into 100 centered bins spanning −0.2 to +0.8 s.

        Parameters
        ----------
        times : numpy.ndarray, shape (n_events,)
            Keypress centers in seconds from the beginning of this recording.
        splits : numpy.ndarray, shape (n_events,)
            Global sentence split. Values 0, 1 and 2 denote train, validation and test.
        offsets : numpy.ndarray, shape (n_jitters, n_test)
            Signed shifts in seconds for the test events, in their original order.

        Returns
        -------
        exact : numpy.ndarray, shape (n_events, n_channels, 100)
            Float16 per-window DC-subtracted means in the header's channel units.
        jittered : numpy.ndarray, shape (n_jitters, n_test, n_channels, 100)
            Corresponding test epochs centered at the shifted times.
        """
        total = np.zeros((self.n_samples + 1, len(self.channels)), dtype=np.float64)
        for start in range(0, self.n_samples, 100000):
            stop = min(self.n_samples, start + 100000)
            block = np.asarray(self.raw[start:stop], dtype=np.float64) * self.resolution
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite raw EEG samples")
            total[start + 1 : stop + 1] = np.cumsum(block, axis=0) + total[start]

        def extract(centers):
            result = np.empty((len(centers), len(self.channels), 100), dtype=np.float16)
            for start in range(0, len(centers), 256):
                batch = centers[start : start + 256]
                edges = np.rint(
                    (batch[:, None] + np.linspace(-0.2, 0.8, 101)) * self.sfreq
                ).astype(int)
                if edges.min() < 0 or edges.max() > self.n_samples:
                    raise ValueError("Typing epoch extends outside the recording")
                means = (total[edges[:, 1:]] - total[edges[:, :-1]]) / np.diff(
                    edges, axis=1
                )[:, :, None]
                means -= means.mean(axis=1, keepdims=True)
                result[start : start + len(batch)] = means.transpose(0, 2, 1)
            return result

        return extract(times), np.stack(
            [extract(times[splits == 2] + shift) for shift in offsets]
        )


def _prepare_record(rec, index, seed, split_fractions, jitter_s, folder):
    from .typing_data_alignment import aligned_clock, read_trials

    raw = EEGRecording(rec.raw)
    trials, events = read_trials(rec.log, seed, split_fractions)
    clock = aligned_clock(raw.marker_path, raw.sfreq, raw.n_samples, events)
    if clock is None:
        return None
    slope, offset = clock
    times, codes, groups, splits = [], [], [], []
    if any(not trial[4] for trial in trials.values()):
        raise ValueError(f"Missing presented sentence in {rec.log}")
    for t, code, trial_id, is_key in events:
        if not is_key:
            continue
        start, end, group, split, _ = trials[trial_id]
        t = slope * t + offset
        guard = 0.5 if split == 2 else 0.0
        if (
            t - 0.2 - guard >= slope * start + offset
            and t + 0.8 + guard <= slope * end + offset
        ):
            times.append(t)
            codes.append(code + 32 if 65 <= code <= 90 else code)
            groups.append(group)
            splits.append(split)
    times = np.asarray(times, dtype=float)
    splits = np.asarray(splits, dtype=np.int8)
    draws = np.random.default_rng(seed + index).uniform(-1, 1, int((splits == 2).sum()))
    offsets = np.stack([draws * amplitude for amplitude in jitter_s[1:]])
    epochs, jitter_epochs = raw.epochs(times, splits, offsets)
    path = Path("epochs") / (Path(rec.raw).stem + ".npz")
    np.savez_compressed(
        folder / path,
        epochs=epochs,
        splits=splits,
        codes=np.asarray(codes, np.int64),
        groups=np.asarray(groups, dtype="U64"),
        times=times,
        channels=raw.channels,
        jitter_epochs=jitter_epochs,
        jitter_offsets=offsets,
    )
    return {
        "recording": Path(rec.raw).name,
        "subject": str(rec.subject),
        "channels": raw.channels,
        "epoch_path": path.as_posix(),
        "source_keypresses": sum(event[3] for event in events),
        "selected_keypresses": len(times),
        "trial_count": len(trials),
        "groups_by_split": {
            str(k): sorted({t[2] for t in trials.values() if t[3] == k})
            for k in (0, 1, 2)
        },
        "raw_duration_s": raw.n_samples / raw.sfreq,
    }


def prepare_epochs(
    dataset_root,
    output_dir,
    *,
    seed=264,
    split_fractions=(0.6, 0.2, 0.2),
    jitter_s=(0.0, 0.1, 0.25, 0.5),
):
    """Read the licensed Levy study's download/EEG tree and write a shared epoch cache.

    Parameters
    ----------
    dataset_root : str or pathlib.Path
        Levy study root containing the licensed BrainVision files and MATLAB logs
        under `download/EEG` in the NeuralFetch layout.
    output_dir : str or pathlib.Path
        Dedicated epoch cache shared by the two fits. Its recording index lists
        the NPZ files relative to this directory.
    seed : int
        Seed for global sentence splits and the paired timing jitter per recording.
    split_fractions : sequence of float
        Train, validation and test fractions for presented sentences, respectively.
    jitter_s : sequence of float
        Timing jitter half-widths in seconds, starting with zero (exact centers).

    Returns
    -------
    dict
        Contents of `epoch_index.json` with acquisition-order channels, relative
        archive paths and held-out sentence counts. Each archive contains float16
        windows, normalized keycodes, their split and sentence group, exact seconds
        from recording start and the paired test offsets.
    """
    if (
        len(split_fractions) != 3
        or min(split_fractions) <= 0
        or not np.isclose(sum(split_fractions), 1)
    ):
        raise ValueError(
            "Specify positive train, validation and test fractions summing to one"
        )
    if (
        len(jitter_s) < 2
        or jitter_s[0] != 0
        or any(not 0 < amp <= 0.5 for amp in jitter_s[1:])
    ):
        raise ValueError("The test windows support positive jitter up to half a second")
    root, output = Path(dataset_root).resolve(), Path(output_dir).resolve()
    config = dict(
        seed=seed,
        split_fractions=list(split_fractions),
        jitter_s=list(jitter_s),
        epoch_start_s=-0.2,
        epoch_end_s=0.8,
        epoch_hz=100,
        max_records=0,
        dataset_root=os.path.relpath(root, output),
    )
    index = output / EPOCH_INDEX_NAME

    def read_existing(path):
        data = json.loads(path.read_text())
        if data["config"] != config:
            raise ValueError(
                f"Existing epochs at {output} were prepared with different inputs"
            )
        for record in data["recordings"]:
            if not (output / record["epoch_path"]).is_file():
                raise FileNotFoundError(output / record["epoch_path"])
        return data

    cached_index = epoch_index_path(index)
    if cached_index.exists():
        return read_existing(cached_index)
    from neuralfetch.studies.levy2026noninvasive import Levy2026NoninvasiveEeg

    sources = Levy2026NoninvasiveEeg(path=root)._get_all_files()
    if sources.raw.map(lambda p: Path(p).stem).duplicated().any():
        raise ValueError("Typing recording filenames must be unique")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "epochs_cache"
        (staged / "epochs").mkdir(parents=True)
        records, excluded = [], []
        for row in sources.itertuples():
            # Seed index counts accepted recordings, as in the original preparation.
            record = _prepare_record(
                row, len(records), seed, split_fractions, jitter_s, staged
            )
            if record is None:
                excluded.append(Path(row.raw).name)
                continue
            if records and record["channels"] != records[0]["channels"]:
                raise ValueError(f"Different EEG channel order in {record['recording']}")
            records.append(record)
        if not records:
            raise ValueError("No Levy typing recordings passed clock alignment")
        data = dict(
            config=config,
            recordings=records,
            subjects=sorted({r["subject"] for r in records}),
            excluded_recordings=excluded,
            split_unique_sentences={
                str(k): len(set().union(*(r["groups_by_split"][str(k)] for r in records)))
                for k in (0, 1, 2)
            },
        )
        (staged / index.name).write_text(json.dumps(data, indent=2) + "\n")
        try:
            staged.rename(output)
        except OSError:
            cached_index = epoch_index_path(index)
            if cached_index.is_file():
                return read_existing(cached_index)
            raise
    return data
