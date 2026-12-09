"""Character beam search for Farmako Health's Brain2Qwerty v1 beta predictions.

Adapted from Farmako Health's ensemble_decode_grid.py under CC BY-NC 4.0.
The original Brain2Qwerty work is by Levy et al., using BCBL's SpanishBCBL data.
This adaptation loads the released character order and decoding recipe from
the experiment settings and takes the language model from a local file.

Source: https://huggingface.co/farmakohealth/brain2qwerty-v1-beta/blob/main/scripts/ensemble_decode_grid.py
License: https://creativecommons.org/licenses/by-nc/4.0/
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import itemgetter
from pathlib import Path


class BeamDecoder:
    """Combine released MEG emissions and KenLM scores at each keystroke."""

    def __init__(
        self,
        language_model: Path,
        *,
        alphabet: Sequence[str],
        excluded_characters: Sequence[str],
        lm_space_token: str,
        beam_size: int,
        max_labels: int,
        lm_weight: float,
        space_bias: float,
        repeat_penalty: float,
        acoustic_weight: float,
        logit_temperature: float,
    ):
        import kenlm

        if beam_size < 1 or not 1 <= max_labels <= len(alphabet):
            raise ValueError("Invalid beam size or number of candidate labels")
        if not math.isfinite(logit_temperature) or logit_temperature <= 0:
            raise ValueError("Logit temperature must be positive and finite")
        if not set(excluded_characters).issubset(alphabet):
            raise ValueError(
                "Excluded characters must be members of the decoder alphabet"
            )
        self.alphabet = tuple(alphabet)
        self.excluded = frozenset(excluded_characters)
        self.space_token = lm_space_token
        self.beam_size = beam_size
        self.max_labels = max_labels
        self.lm_weight = lm_weight
        self.space_bias = space_bias
        self.repeat_penalty = repeat_penalty
        self.acoustic_weight = acoustic_weight
        self.temperature = logit_temperature
        self.model = kenlm.Model(str(language_model))

    def decode(self, emissions: Sequence[Sequence[float]]) -> str:
        """Return the best sentence, preserving release label order at tied scores."""
        import kenlm

        start = kenlm.State()
        self.model.BeginSentenceWrite(start)
        beam = [(0.0, "", start)]
        for row in emissions:
            if len(row) != len(self.alphabet):
                raise ValueError("Emission width does not match the decoder alphabet")
            scaled = [value / self.temperature for value in row]
            maximum = max(scaled)
            normalizer = maximum + math.log(sum(math.exp(x - maximum) for x in scaled))
            log_probs = [value - normalizer for value in scaled]
            ranked = sorted(range(len(row)), key=log_probs.__getitem__, reverse=True)
            labels = [
                (self.alphabet[index], self.acoustic_weight * log_probs[index])
                for index in ranked[: self.max_labels]
                if self.alphabet[index] not in self.excluded
            ]
            if not labels:
                raise ValueError(
                    "Candidate pruning excluded all characters at a keystroke"
                )
            candidates = []
            for score, prefix, state in beam:
                for char, emission in labels:
                    new_state = kenlm.State()
                    token = self.space_token if char == " " else char
                    lm_score = self.model.BaseScore(state, token, new_state)
                    total = score + self.lm_weight * lm_score + emission
                    if char == " ":
                        total += self.space_bias
                    if prefix.endswith(char):
                        total += self.repeat_penalty
                    candidates.append((total, prefix + char, new_state))
            # Stable sorting keeps the parent and label order used to expand the beam.
            beam = sorted(candidates, key=itemgetter(0), reverse=True)[: self.beam_size]
        return beam[0][1]
