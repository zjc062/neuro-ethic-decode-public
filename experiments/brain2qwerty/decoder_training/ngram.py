"""Character language-model decoding of emissions from the SpanishBCBL keystroke model.

The top-five search adapts Meta's Brain2Qwerty v1 algorithm, distributed under
CC BY-NC 4.0 as described in the accompanying LICENSE.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .decoding import ALPHABET

if TYPE_CHECKING:
    import kenlm
    from numpy.typing import ArrayLike


class CharacterBeamSearch:
    """Decode SpanishBCBL keystrokes with the character model fitted on TRAIN.

    Parameters
    ----------
    lm : kenlm.Model
        Character language model. Spaces in the training corpus are encoded as
        ampersands. KenLM scores retain their native base-ten units.
    beam_size : int
        Number of candidate strings retained after each observed keystroke.
    lm_weight : float
        Weight of each KenLM increment in the combined model score.
    """

    def __init__(self, lm: kenlm.Model, *, beam_size: int = 30, lm_weight: float = 5.0):
        if beam_size < 1:
            raise ValueError("beam_size must be positive")
        self.lm = lm
        self.beam_size = beam_size
        self.lm_weight = lm_weight

    def decode(self, logits: ArrayLike, *, native_top5: bool = False) -> str:
        """Find the highest-scoring string for one sentence.

        Parameters
        ----------
        logits : array-like of shape (n_keys, 29)
            Neural emission scores in the released keystroke class order.
        native_top5 : bool
            Reproduce the paper's five most likely emissions per step, excluding
            digits after pruning. By default all 29 classes participate, including
            the number key, in their fixed class order.

        Returns
        -------
        str
            One character per retained key. The score includes the emission and
            language-model increments at each position and no end-of-sentence term.
        """
        import kenlm
        import torch

        scores = torch.as_tensor(logits, dtype=torch.float32, device="cpu")
        if scores.ndim != 2 or scores.shape[1] != len(ALPHABET) or not len(scores):
            raise ValueError("Expected a nonempty matrix of retained keys by 29 classes")
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite neural scores")

        start = kenlm.State()
        self.lm.BeginSentenceWrite(start)
        prefixes = [("", torch.tensor(0.0, dtype=torch.float32), start)]
        for row in scores:
            probabilities = row.softmax(dim=0)
            if native_top5:
                labels = probabilities.argsort(descending=True)[:5].tolist()
                labels = [label for label in labels if not ALPHABET[label].isdigit()]
            else:
                labels = range(len(ALPHABET))
            emissions = [
                (ALPHABET[label], probabilities[label].log()) for label in labels
            ]

            extensions = []
            for prefix, score, history in prefixes:
                for symbol, emission in emissions:
                    state = kenlm.State()
                    increment = self.lm.BaseScore(history, symbol, state)
                    combined = score + self.lm_weight * increment + emission
                    extensions.append((prefix + symbol, combined, state))
            # Stable ranking preserves the published class and parent order at ties.
            prefixes = sorted(
                extensions, key=lambda entry: float(entry[1]), reverse=True
            )[: self.beam_size]

        text, score, _ = prefixes[0]
        # The released top-five decoder selects the first tied path even when
        # pruning the number key leaves only zero-probability characters.
        if not native_top5 and not math.isfinite(float(score)):
            raise ValueError("No character sequence has a finite beam score")
        return text.replace("&", " ")
