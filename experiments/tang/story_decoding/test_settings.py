import json

from . import load_settings


def test_stopword_inventory_and_inline_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(load_settings()["word_policy"]["stop_words"]) == 179
    inventory = tmp_path / "words.txt"
    inventory.write_text("one\ntwo\n")
    config = tmp_path / "story.json"
    config.write_text(json.dumps({"word_policy": {"stop_words_file": str(inventory)}}))
    assert load_settings(config)["word_policy"]["stop_words"] == ["one", "two"]

    # Older run settings can supply the vocabulary directly.
    inventory.unlink()
    config.write_text(
        json.dumps(
            {"word_policy": {"stop_words_file": str(inventory), "stop_words": ["old"]}}
        )
    )
    assert load_settings(config)["word_policy"]["stop_words"] == ["old"]
