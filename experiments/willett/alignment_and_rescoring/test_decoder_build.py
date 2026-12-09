"""Compatibility of cached native wheels and configured Willett sources."""

import json

from . import load_settings
from .dependencies import _build_record, _matches_build, _probe


def test_cached_wheel_must_match_the_selected_source():
    original = load_settings()["decoder_build"]
    changed = dict(original, ref="another-branch")
    expected = _build_record(changed)
    assert _probe(changed)[-1] == "require-record"
    assert not _matches_build(expected, None, allow_original=False)
    assert not _matches_build(
        expected, json.dumps(_build_record(original)), allow_original=False
    )
    assert _matches_build(expected, json.dumps(expected), allow_original=False)


def test_archived_wheel_can_be_reused_from_another_directory():
    relocated = dict(load_settings()["decoder_build"], wheel_cache="other-cache")
    assert _probe(relocated)[-1] == "allow-original"
    assert _matches_build(_build_record(relocated), None, allow_original=True)
