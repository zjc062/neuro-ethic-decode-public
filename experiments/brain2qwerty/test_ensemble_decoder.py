import sys
from types import SimpleNamespace

from .ensemble_decoder import BeamDecoder


def test_label_pruning_and_language_model_state(monkeypatch, tmp_path):
    class LanguageModel:
        def BeginSentenceWrite(self, state):
            state.last = "<s>"

        def BaseScore(self, previous, symbol, next_state):
            next_state.last = symbol
            return float((previous.last, symbol) in {("<s>", "b"), ("b", "&")})

    monkeypatch.setitem(
        sys.modules,
        "kenlm",
        SimpleNamespace(Model=lambda path: LanguageModel(), State=SimpleNamespace),
    )
    options = dict(
        alphabet="ab 9",
        excluded_characters=["9"],
        lm_space_token="&",
        beam_size=4,
        max_labels=2,
        lm_weight=0.0,
        space_bias=0.0,
        repeat_penalty=0.0,
        acoustic_weight=1.0,
        logit_temperature=1.0,
    )
    decoder = BeamDecoder(tmp_path / "model", **options)
    # The high-scoring digit consumes one of the two slots before exclusion.
    assert decoder.decode([[2.0, 2.0, 0.0, 3.0]]) == "a"
    # With all ties, label order and then prefix order decide.
    assert decoder.decode([[0.0] * 4] * 2) == "aa"

    options.update(max_labels=4, lm_weight=1.0)
    decoder = BeamDecoder(tmp_path / "model", **options)
    assert decoder.decode([[0.0] * 4] * 2) == "b "
