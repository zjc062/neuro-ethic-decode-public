"""Read an independently recorded Tang TRAIN beam for numerical comparison."""

import json
from pathlib import Path


def reference_path(reference=None):
    """Locate an explicit reference NPZ or the packaged four-word CPU reference."""
    return (
        Path(__file__).with_name("train_reference.npz")
        if reference is None
        else Path(reference)
    )


class TrainingReference:
    """A native reference beam and its word-onset schedule for one TRAIN prefix.

    Parameters
    ----------
    subject, story, device : str
        Participant, TRAIN recording and Torch device used by the decoder.
    words : int
        Number of word positions in the recorded prefix.
    settings : dict
        Parameters for the encoding model, word proposals and beam search.
    reference : path-like, optional
        NPZ exported from an independent decoder run. It contains a scalar JSON
        string named ``metadata``, the full ``word_times`` vector and three ordered
        beam arrays: ``words``, ``logprobs`` and ``embeddings``. The packaged reference
        records the four-word CPU prefix on S1's first story in TRAIN session 2.
    """

    def __init__(
        self,
        subject,
        story,
        device,
        words,
        *,
        settings,
        condition="aligned_neural_timing",
        reference=None,
    ):
        import numpy as np

        path = reference_path(reference)
        identity = dict(
            subject=subject,
            story=story,
            device=device,
            words=words,
            condition=condition,
            native_settings=settings,
        )
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(data["metadata"].item())
            for key, value in identity.items():
                if self.metadata.get(key) != value:
                    raise ValueError(
                        f"{path.name} records {key}={self.metadata.get(key)!r}; "
                        f"the requested {value!r} requires a matching train_reference NPZ"
                    )
            self.times = data["word_times"]
            self.words = data["words"]
            self.logprobs = data["logprobs"]
            self.embeddings = data["embeddings"]

        if (
            self.words.dtype.kind != "U"
            or self.words.ndim != 2
            or self.words.shape[0] == 0
            or self.words.shape[1] != words
            or self.logprobs.shape != self.words.shape
            or self.embeddings.ndim != 3
            or self.embeddings.shape[:2] != self.words.shape
            or self.embeddings.shape[2] == 0
            or self.times.ndim != 1
            or len(self.times) < words
            or any(
                array.dtype.kind != "f"
                for array in (self.times, self.logprobs, self.embeddings)
            )
        ):
            raise ValueError(f"Invalid Tang word times or beam arrays in {path}")

    def compare(self, state):
        """Compare every word, probability, representation and time in beam order."""
        import numpy as np

        if (
            state["index"] != self.words.shape[1]
            or len(state["beam"]) != self.words.shape[0]
        ):
            raise ValueError(
                "TRAIN beam size or prefix length differs from the independent reference"
            )
        np.testing.assert_array_equal(
            state["times"], self.times, strict=True, err_msg="TRAIN word times differ"
        )
        for rank, hypothesis in enumerate(state["beam"]):
            for name, actual, expected in (
                ("words", hypothesis.words, self.words[rank]),
                ("log probabilities", hypothesis.logprobs, self.logprobs[rank]),
                ("embeddings", hypothesis.embs, self.embeddings[rank]),
            ):
                # Native word lists infer their own per-hypothesis Unicode width.
                np.testing.assert_array_equal(
                    np.asarray(actual),
                    expected,
                    strict=(name != "words"),
                    err_msg=f"TRAIN {name} differ at beam index {rank}",
                )
