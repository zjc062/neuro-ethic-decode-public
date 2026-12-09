"""Ranked beam search for the Tang perceived-speech decoder."""

from operator import itemgetter

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from scipy.stats import rankdata


class Hypothesis:
    """One candidate transcript with its per-word scores and representations.

    Parameters
    ----------
    parent : Hypothesis, optional
        Transcript up to the preceding word. Omit for the initial empty beam.
    extension : tuple, optional
        Next word, language-model log probability and contextual embedding.
    """

    def __init__(self, parent=None, extension=None):
        if parent is None:
            self.words = []
            self.logprobs = []
            self.embs = []
            return
        word, score, embedding = extension
        self.words = [*parent.words, word]
        self.logprobs = [*parent.logprobs, score]
        self.embs = [*parent.embs, embedding]


class Decoder:
    """Track candidate transcripts across the predicted word onsets.

    Parameters
    ----------
    word_times : array-like
        Word onsets in seconds on the stimulus clock.
    beam_width : int
        Maximum number of transcripts retained for the next onset.
    extensions : int, default 5
        Maximum number of candidates contributed by any one parent transcript.
    """

    def __init__(self, word_times, beam_width, extensions=5):
        self.word_times = np.asarray(word_times)
        self.beam_width = beam_width
        self.extensions = extensions
        self.beam = [Hypothesis()]
        self._candidates = []

    def first_difference(self):
        """Return the first word index whose stimulus embedding may differ."""
        if len(self.beam) == 1:
            return len(self.beam[0].words)
        for index, column in enumerate(
            zip(*(hyp.words for hyp in self.beam), strict=True)
        ):
            if len(set(column)) > 1:
                return index
        # All duplicate hypotheses on a multi-transcript beam use the full history.
        return 0

    def time_window(self, sample_index, seconds, floor=0):
        """Count onsets strictly inside the lookback interval, with a minimum context."""
        end = self.word_times[sample_index]
        inside = (self.word_times > end - seconds) & (self.word_times < end)
        return max(floor, int(np.count_nonzero(inside)))

    def get_hypotheses(self):
        """Yield each parent and its expansion budget, averaging ranks for ties."""
        counts = [self.extensions] * len(self.beam)
        if self.beam[0].words:
            scores = [sum(parent.logprobs) for parent in self.beam]
            ranks = rankdata(scores)
            counts = np.ceil(ranks * self.extensions / len(scores)).astype(int).tolist()
        return zip(self.beam, counts, strict=True)

    def add_extensions(self, extensions, likelihoods, num_extensions):
        """Admit a parent's highest-likelihood children in stable score order."""
        children = zip(extensions, likelihoods, strict=True)
        best = sorted(children, key=itemgetter(1), reverse=True)
        self._candidates.extend(best[:num_extensions])

    def extend(self, verbose=False):
        """Select the best transcripts across all parents for the next word."""
        self._candidates.sort(key=itemgetter(1), reverse=True)
        self.beam = [child for child, _ in self._candidates[: self.beam_width]]
        self._candidates.clear()
        if verbose:
            print(self.beam[0].words)

    def save(self, path):
        """Write the best transcript and its word-onset array to an NPZ file."""
        np.savez(path, words=np.asarray(self.beam[0].words), times=self.word_times)


class LanguageModel:
    """Propose decoder words from a word-level causal language model.

    Parameters
    ----------
    model : object
        Word model exposing a vocabulary, context encoder and token probabilities.
    vocab : collection of str
        Vocabulary allowed for decoded transcripts.
    nuc_mass, nuc_ratio : float
        Cumulative probability cutoff and minimum fraction of the peak probability.
    initial_words : sequence of str
        Ordered starting words used in the reference TRAIN comparison.
    stop_words : collection of str
        Words exempt from the repeated-stem filter in that comparison.
    """

    def __init__(
        self, model, vocab, nuc_mass=1.0, nuc_ratio=0.0, *, initial_words, stop_words
    ):
        self.model = model
        allowed = set(vocab)
        self.allowed_ids = {
            index for word, index in model.word2id.items() if word in allowed
        }
        self.nuc_mass = nuc_mass
        self.nuc_ratio = nuc_ratio
        self.initial_words = tuple(initial_words)
        self.stop_words = frozenset(stop_words)
        self.stemmer = SnowballStemmer("english")

    def _next_words(self, context, probabilities):
        eligible = np.flatnonzero(probabilities >= self.nuc_ratio * probabilities.max())
        order = np.argsort(-probabilities[eligible], kind="stable")
        ranked = eligible[order]
        cumulative = np.cumsum(probabilities[ranked])
        reached = np.flatnonzero(cumulative >= self.nuc_mass)
        if reached.size:
            ranked = ranked[: reached[0] + 1]

        repeated = {
            after
            for before, after in zip(context[:-1], context[1:])
            if before == context[-1]
        }
        previous = set(context) | {self.stemmer.stem(token) for token in context}
        words = []
        for token_id in ranked:
            word = self.model.vocab[token_id]
            if token_id not in self.allowed_ids or word in repeated:
                continue
            if word not in self.stop_words and self.stemmer.stem(word) in previous:
                continue
            words.append(word)
        return words, np.log([probabilities[self.model.word2id[word]] for word in words])

    def beam_propose(self, beam, context_words):
        """Return candidate words and their original GPT log probabilities for each parent."""
        if len(beam) == 1:
            words = [
                word
                for word in self.initial_words
                if self.model.word2id[word] in self.allowed_ids
            ]
            scores = np.full(len(words), 1.0 / max(1, len(words)))
            return [(words, np.log(scores))]

        contexts = [parent.words[-context_words:] for parent in beam]
        ids = self.model.get_context_array(contexts)
        next_token = self.model.get_probs(ids)[:, len(contexts[0]) - 1]
        return [
            self._next_words(context, dist)
            for context, dist in zip(contexts, next_token, strict=True)
        ]
