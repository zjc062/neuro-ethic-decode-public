"""Decode Willett phoneme emissions with the released word graphs."""

from pathlib import Path

import numpy as np

from . import load_settings


def graph_logits(logits):
    """Put CTC blank and silence before the phonemes on the last axis.

    The RNN emits phonemes, silence, then blank. The released word graphs
    use blank as their first symbol and silence as their second.
    """
    values = np.asarray(logits)
    symbols = values.shape[-1]
    order = [symbols - 1, symbols - 2, *range(symbols - 2)]
    return np.take(values, order, axis=-1)


def transcripts(array):
    """Read the null-terminated reference text for each trial in a TFRecord batch."""
    references = []
    for row in np.asarray(array):
        end = np.flatnonzero(row == 0)
        if not end.size:
            raise ValueError("A released transcription is missing its null terminator")
        references.append("".join(map(chr, row[: end[0]])))
    return references


class WordDecoder:
    """Decode consecutive trials with one loaded Willett word graph.

    Parameters
    ----------
    graph : path-like
        Directory with the released TLG word graph and its word table. The
        5-gram graph also supplies the two language models for rescoring.
    nbest : int
        Maximum number of hypotheses to retain per trial.
    acoustic_scale : float
        Weight of the acoustic evidence in beam search.
    options : dict, optional
        Graph filenames and search settings from the workflow's word_decoder section.
    """

    def __init__(self, graph, nbest, acoustic_scale, options=None):
        import lm_decoder

        if options is None:
            options = load_settings()["word_decoder"]
        graph = Path(graph)
        filenames = options["graph_files"]
        tlg = graph / filenames["decoding_graph"]
        words = graph / filenames["words"]
        rescoring = graph / filenames["unpruned_grammar"]
        grammar = graph / filenames["pruned_grammar"]
        required_files = [tlg, words]
        rescoring_graphs = ("", "")
        self._can_rescore = rescoring.is_file()
        if self._can_rescore:
            required_files.append(grammar)
            rescoring_graphs = (str(grammar), str(rescoring))
        for required in required_files:
            if not required.is_file():
                raise FileNotFoundError(required)
        resources = lm_decoder.DecodeResource(str(tlg), *rescoring_graphs, str(words), "")
        # The native constructor takes active-state limits, search and lattice
        # beams, acoustic scale, blank-skip threshold, length penalty, and N.
        search = options["search"]
        decoder_options = lm_decoder.DecodeOptions(
            search["max_active"],
            search["min_active"],
            search["beam"],
            search["lattice_beam"],
            acoustic_scale,
            search["blank_skip_threshold"],
            search["length_penalty"],
            nbest,
        )
        self._backend = lm_decoder
        self._decoder = lm_decoder.BrainSpeechDecoder(resources, decoder_options)

    def decode(self, logits, blank_penalty, rescore=False):
        """Return ranked (text, acoustic score, language score) tuples for one trial.

        The input contains the valid time frames in graph symbol order.
        Rescoring replaces the pruned language-model contribution with the
        unpruned 5-gram contribution. An empty lattice returns an empty list.
        """
        if rescore and not self._can_rescore:
            raise ValueError("Rescoring requires G.fst and G_no_prune.fst")
        frames = np.asarray(logits)
        if frames.ndim != 2:
            raise ValueError("Expected a (frames, symbols) logit matrix for one trial")
        prior = np.zeros((1, frames.shape[1]), dtype=np.float32)
        try:
            self._backend.DecodeNumpy(self._decoder, frames, prior, blank_penalty)
            self._decoder.FinishDecoding()
            if rescore:
                self._decoder.Rescore()
            return [
                (item.sentence, item.ac_score, item.lm_score)
                for item in self._decoder.result()
            ]
        finally:
            self._decoder.Reset()
