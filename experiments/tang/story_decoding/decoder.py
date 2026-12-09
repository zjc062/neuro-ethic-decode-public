"""Tang perceived-speech beam decoding and TRAIN-only native parity check."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from . import load_settings


def _seed(spec, device):
    import numpy as np
    import torch

    if device not in ("cuda", "cpu"):
        raise ValueError("Device must be cpu or cuda")
    np.random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(spec["seed"])
    torch.set_num_threads(spec["threads"])
    torch.use_deterministic_algorithms(True)


def _training_story(spec):
    selection = spec["qualification"]
    index = Path(spec["asset_root"]) / "data_train/sess_to_story.json"
    return json.loads(index.read_text())[selection["session"]][selection["story_index"]]


def _qualification_identity(spec, device):
    """Bind the TRAIN comparison to the decoder used for the held-out stories."""
    import torch

    from .reference import reference_path

    assets = Path(spec["asset_root"]).resolve(strict=True)
    train_index = assets / "data_train/sess_to_story.json"
    train_story = _training_story(spec)
    training_subject = spec["qualification"]["subject"]
    models = spec["sources"]["participant_models"]["files"]
    paths = [
        train_index,
        assets / "data_lm/decoder_vocab.json",
        assets / "data_lm/perceived/vocab.json",
        assets / "data_train/train_response" / training_subject / f"{train_story}.hf5",
        *sorted((assets / "data_lm/perceived/model").glob("*")),
    ]
    for subject in spec["subjects"]:
        paths.extend(
            [
                assets / "models" / subject / models["word_rate"],
                assets / "models" / subject / models["encoding"],
                assets
                / "data_test/test_response"
                / subject
                / spec["experiment"]
                / f"{spec['task']}.hf5",
            ]
        )
    files = {}
    for path in paths:
        if path.is_dir():
            continue
        stat = path.stat()
        files[str(path.relative_to(assets))] = [stat.st_size, stat.st_mtime_ns]
    here = Path(__file__).parent
    implementation = (
        here / "decoder.py",
        here / "beam_search.py",
        here / "forward_model.py",
        here.parent / "language_model.py",
        here / "reference.py",
    )
    sources = {}
    for path in (*implementation, reference_path(spec.get("train_reference"))):
        stat = path.stat()
        sources[path.name] = {"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
    runtime = {
        name: version(name)
        for name in ("torch", "numpy", "transformers", "h5py", "scipy", "nltk")
    }
    runtime.update(
        python=platform.python_version(),
        device=device,
        threads=spec["threads"],
        mkl_cbwr=os.environ.get("MKL_CBWR"),
        deterministic_algorithms=True,
    )
    if device == "cuda":
        runtime.update(cuda=torch.version.cuda, device_name=torch.cuda.get_device_name())
    settings = {
        key: spec[key]
        for key in (
            "subjects",
            "conditions",
            "experiment",
            "task",
            "seed",
            "native_settings",
            "response_timing",
            "word_policy",
            "qualification",
        )
    }
    return dict(
        settings=settings,
        decoder_sources=sources,
        assets=files,
        runtime=runtime,
    )


def _condition(condition):
    semantic, timing, suffix = condition.split("_")
    if (
        semantic not in ("aligned", "shifted", "prior")
        or timing not in ("neural", "train")
        or suffix != "timing"
    ):
        raise ValueError(f"Unknown Tang condition {condition}")
    return semantic, timing


class PerceivedSpeechDecoder:
    """Reconstruct a Tang story from a participant's response and fitted models.

    Parameters
    ----------
    spec : dict
        Configuration for the released model assets and beam search.
    subject, condition, device, story : str
        Participant, semantic and timing control, Torch device, and story to decode.
    training : bool
        Use the training response directory and check the story against the fitted
        encoding model's training split. Held-out decoding reads the TEST response.

    Attributes
    ----------
    timing : dict of str to numpy.ndarray
        ``word_rate`` gives integer counts per 2-second TR. ``word_times`` and
        ``tr_times`` hold the corresponding word onsets and TR centers in seconds.
    donors : numpy.ndarray of shape (n_trs,) or None
        Source response row for each semantic-likelihood TR. The aligned arm
        uses the identity map and the shifted arm uses a circular half-record shift.
        Prior-only beams do not use response rows for semantic scoring.
    """

    def __init__(self, spec, subject, condition, device, story, training):
        import h5py
        import numpy as np

        from ..language_model import TangGPT
        from . import forward_model
        from .beam_search import Decoder, LanguageModel

        self.semantic, timing = _condition(condition)
        settings = spec["native_settings"]
        timing_settings = spec["response_timing"]
        self.lags = timing_settings["hemodynamic_lags_tr"]
        word_policy = spec["word_policy"]
        self.minimum_context_words = word_policy["minimum_context_words"]
        model_files = spec["sources"]["participant_models"]["files"]
        self.context_seconds = settings["LM_TIME"]
        root = Path(spec["asset_root"])
        if training:
            response_dir = root / "data_train/train_response" / subject
        else:
            response_dir = root / "data_test/test_response" / subject / spec["experiment"]
        with h5py.File(response_dir / f"{story}.hf5", "r") as handle:
            dataset = handle["data"]
            if dataset.ndim != 2:
                raise ValueError("Tang response must have shape (TR, voxel)")
            n_trs = dataset.shape[0]
            # Prior with TRAIN timing may use acquisition duration only.
            response = None
            if self.semantic != "prior" or timing == "neural":
                response = np.nan_to_num(dataset[:])

        models = root / "models" / subject
        with np.load(models / model_files["word_rate"]) as wr:
            if timing == "neural":
                rates = forward_model.predict_word_rate(
                    response, wr["weights"], wr["voxels"], wr["mean_rate"], lags=self.lags
                )
            else:
                rates = np.full(n_trs, int(np.round(float(wr["mean_rate"]))), dtype=int)
        times, tr_times = forward_model.predict_word_times(
            rates,
            np.empty((n_trs, 0)),
            starttime=timing_settings["stimulus_start_seconds"],
            tr=timing_settings["tr_seconds"],
        )
        if len(times) == 0:
            raise ValueError("Native timing produced no words")
        self.timing = dict(word_rate=rates, word_times=times, tr_times=tr_times)

        lm_dir = root / "data_lm"
        vocab = json.loads((lm_dir / "perceived/vocab.json").read_text())
        decoder_vocab = json.loads((lm_dir / "decoder_vocab.json").read_text())
        model_path = (lm_dir / "perceived/model").resolve(strict=True)
        gpt = TangGPT(str(model_path), vocab, device=device)
        self.lm = LanguageModel(
            gpt,
            decoder_vocab,
            settings["LM_MASS"],
            settings["LM_RATIO"],
            initial_words=word_policy["opening_words"],
            stop_words=word_policy["stop_words"],
        )
        self.features = forward_model.LMFeatures(
            gpt, settings["GPT_LAYER"], settings["GPT_WORDS"]
        )
        self.donors = None
        if self.semantic != "prior":
            donors = np.arange(n_trs)
            if self.semantic == "shifted":
                shift = n_trs // 2
                displacement = min(shift, n_trs - shift) * timing_settings["tr_seconds"]
                if displacement < timing_settings["minimum_shift_seconds"]:
                    raise ValueError(
                        "The circular mismatch is shorter than the configured minimum shift"
                    )
                donors = np.roll(donors, shift)
            self.donors = donors
            with np.load(models / model_files["encoding"]) as enc:
                if (story in enc["stories"].astype(str)) != training:
                    raise ValueError(
                        "Story split disagrees with encoding model training stories"
                    )
                self.encoding = forward_model.EncodingModel(
                    response[donors],
                    enc["weights"],
                    enc["voxels"],
                    enc["noise_model"],
                    device=device,
                )
                self.encoding.set_shrinkage(settings["NM_ALPHA"])
                self.lanczos = forward_model.get_lanczos_mat(times, tr_times)
                self.stimulus = forward_model.StimulusModel(
                    self.lanczos,
                    enc["tr_stats"],
                    enc["word_stats"][0],
                    device=device,
                    lags=self.lags,
                )
        self.decoder = Decoder(times, settings["WIDTH"], settings["EXTENSIONS"])

    def advance(self, start, stop):
        """Extend the current beam over zero-based word indices in ``[start, stop)``."""
        import numpy as np

        from .beam_search import Hypothesis
        from .forward_model import affected_trs

        decoder = self.decoder
        for index in range(start, stop):
            if self.semantic != "prior":
                trs = affected_trs(
                    decoder.first_difference(), index, self.lanczos, lags=self.lags
                )
            context = decoder.time_window(
                index, self.context_seconds, floor=self.minimum_context_words
            )
            proposals = self.lm.beam_propose(decoder.beam, context)
            for (hyp, count), (words, logprobs) in zip(
                decoder.get_hypotheses(), proposals, strict=True
            ):
                if not words:
                    continue
                if self.semantic == "prior":
                    embs = [np.zeros(1) for _ in words]
                    likelihoods = np.asarray(logprobs) + sum(hyp.logprobs)
                else:
                    embs = list(
                        self.features.extend([hyp.words + [word] for word in words])
                    )
                    stimulus = self.stimulus.make_variants(index, hyp.embs, embs, trs)
                    likelihoods = self.encoding.prs(stimulus, trs)
                extensions = [
                    Hypothesis(parent=hyp, extension=ext)
                    for ext in zip(words, logprobs, embs, strict=True)
                ]
                decoder.add_extensions(extensions, likelihoods, count)
            decoder.extend(verbose=False)
            if not decoder.beam:
                raise RuntimeError(f"Empty beam at word {index}")


def decode(
    config: str | Path, device: str, unit: int, asset_root: str | Path | None = None
) -> dict:
    """Decode one held-out perceived-speech recording under one control condition.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON configuration with the native decoder settings, subject and condition
        order, held-out story and output directory.
    device : {"cpu", "cuda"}
        Torch device used for both TRAIN qualification and TEST decoding.
    unit : int
        Zero-based index in subject-major order over three people and six conditions.
    asset_root : str or pathlib.Path, optional
        Directory containing the released data and fitted models. Defaults to
        ``asset_root`` in the configuration.

    Returns
    -------
    dict
        Subject, condition, decoded word count and path to the native prediction NPZ.
        Its ``words`` and ``times`` arrays each have shape ``(n_words,)``.
        Times are in seconds on the stimulus clock.
    """
    import numpy as np

    spec = load_settings(config)
    if asset_root:
        spec["asset_root"] = str(asset_root)
    conditions = spec["conditions"]
    if not 0 <= unit < len(spec["subjects"]) * len(conditions):
        raise ValueError("Tang unit is outside the configured subject × condition design")
    subject_index, condition_index = divmod(unit, len(conditions))
    subject, condition = spec["subjects"][subject_index], conditions[condition_index]
    root = Path(spec["output_root"])
    marker = root / f"{device}_qualification_passed.json"
    if not marker.is_file():
        raise ValueError(
            f"Run TRAIN decoder qualification on {device} before formal decoding"
        )
    qualification = json.loads(marker.read_text())
    recorded = qualification.get("identity")
    if (
        qualification.get("status") != "passed"
        or qualification.get("device") != device
        or not qualification.get("native_reference_exact")
        or not qualification.get("resume_exact")
        or not isinstance(recorded, dict)
        or "settings" not in recorded
        or recorded != _qualification_identity(spec, device)
    ):
        raise ValueError(
            "Repeat the TRAIN comparison for the current decoder, assets and runtime"
        )
    folder = root / "formal" / subject / condition
    _seed(spec, device)
    model = PerceivedSpeechDecoder(spec, subject, condition, device, spec["task"], False)
    n_words = len(model.timing["word_times"])
    model.advance(0, n_words)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging)
        np.savez(tmp / "timing.npz", **model.timing)
        if model.donors is not None:
            np.save(tmp / "semantic_donor_rows.npy", model.donors)
            (tmp / "semantic_donor_rows.npy").replace(folder / "semantic_donor_rows.npy")
        model.decoder.save(str(tmp / "prediction"))
        (tmp / "timing.npz").replace(folder / "timing.npz")
        (tmp / "prediction.npz").replace(folder / "prediction.npz")
    return dict(
        subject=subject,
        condition=condition,
        words=n_words,
        prediction=str(folder / "prediction.npz"),
    )


def _training_prefix(spec, device, story, words, checkpoint=None):
    import numpy as np
    import torch

    _seed(spec, device)
    model = PerceivedSpeechDecoder(
        spec,
        spec["qualification"]["subject"],
        spec["qualification"]["condition"],
        device,
        story,
        True,
    )
    start = 0
    if checkpoint is not None:
        # This checkpoint is produced and consumed within the same private temporary directory.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        start = saved["index"]
        model.decoder.beam = saved["beam"]
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["torch"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda"])
    model.advance(start, words)
    return dict(
        index=words,
        beam=model.decoder.beam,
        times=model.timing["word_times"],
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if device == "cuda" else [],
    )


def qualify_decoder(
    config: str | Path, device: str, words: int = 4, asset_root: str | Path | None = None
) -> dict:
    """Verify native decoding and interrupted replay on the S1 training prefix.

    The comparison uses the first story in TRAIN session 2 with aligned response
    values and neural word timing. Each beam hypothesis must match the independently
    recorded native result in words, log probabilities and embeddings. Restoring after
    the first word must reproduce the uninterrupted beam, timing and RNG state.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON configuration defining the decoder and local input/output directories.
    device : {"cpu", "cuda"}
        Torch device. The packaged reference records the CPU result. Alternate
        devices or prefix lengths require a matching reference NPZ under ``train_reference``.
    words : int, default 4
        Number of decoded words in the qualification prefix. Must be at least two.
    asset_root : str or pathlib.Path, optional
        Directory containing the training data and fitted models. Defaults to
        ``asset_root`` in the configuration.

    Returns
    -------
    dict
        Qualification outcome, TRAIN subject and story, prefix length and beam
        size. A passing result is also saved for the selected device.
    """
    import numpy as np
    import torch

    from .reference import TrainingReference

    if words < 2:
        raise ValueError("Interrupted TRAIN parity requires at least two words")
    spec = load_settings(config)
    if asset_root:
        spec["asset_root"] = str(asset_root)
    qualification = spec["qualification"]
    story = _training_story(spec)
    reference = TrainingReference(
        qualification["subject"],
        story,
        device,
        words,
        settings=spec["native_settings"],
        condition=qualification["condition"],
        reference=spec.get("train_reference"),
    )
    root = Path(spec["output_root"])
    root.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=root) as directory:
        tmp = Path(directory)
        continuous = _training_prefix(spec, device, story, words)
        reference.compare(continuous)
        first = _training_prefix(spec, device, story, 1)
        checkpoint = tmp / "train_prefix.pt"
        torch.save(first, checkpoint)
        resumed = _training_prefix(spec, device, story, words, checkpoint)
        np.testing.assert_array_equal(continuous["times"], resumed["times"])
        for left, right in zip(continuous["beam"], resumed["beam"], strict=True):
            for field in ("words", "logprobs", "embs"):
                np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
        for left, right in zip(continuous["numpy"], resumed["numpy"], strict=True):
            np.testing.assert_array_equal(left, right)
        if not torch.equal(continuous["torch"], resumed["torch"]):
            raise ValueError("Resumed CPU random state differs")
        for left, right in zip(continuous["cuda"], resumed["cuda"], strict=True):
            if not torch.equal(left, right):
                raise ValueError("Resumed CUDA random state differs")
        result = dict(
            status="passed",
            subject=qualification["subject"],
            split="train",
            story=story,
            words=words,
            device=device,
            native_reference_exact=True,
            resume_exact=True,
            beam_size=len(continuous["beam"]),
            identity=_qualification_identity(spec, device),
        )
        marker = f"{device}_qualification_passed.json"
        (tmp / marker).write_text(json.dumps(result, indent=2) + "\n")
        (tmp / marker).replace(root / marker)
    return result
