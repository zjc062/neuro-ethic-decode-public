import pytest

from .history_overlap import _validate_history
from .word_history_policy import schedule


@pytest.mark.parametrize(
    "latest_history",
    [
        ["first", "second"],
        ["first", "second", "next"],
        ["first", "late"],
        ["first", "ongoing"],
        ["second", "first"],
        ["first", "first"],
        ["first"],
        ["first", "another-sequence"],
    ],
)
def test_audit_requires_the_eligible_words_in_chronological_order(latest_history):
    # The first two words finish by the final cue. The third is still ongoing.
    times = [
        ("first", 0, 1),
        ("second", 1, 3),
        ("ongoing", 2, 4),
        ("late", 3, 5),
        ("next", 6, 7),
    ]
    rows = [
        dict(
            split="test",
            subject="person-1",
            timeline="reading",
            sequence_id="sentence-1",
            source_event_id=name,
            event_id=name,
            start=start,
            stop=stop,
        )
        for name, start, stop in times
    ]
    key, events = schedule(rows)[0]
    names = [event["event_id"] for event in events]
    histories = [
        [],
        ["first"],
        ["first"],
        latest_history,
        ["first", "second", "ongoing", "late"],
    ]
    audit = [
        dict(event_id=name, past_event_ids=past) for name, past in zip(names, histories)
    ]
    groups = {names[0]: (0, key, events)}
    entry = dict(index=0, group=list(key))
    if latest_history == ["first", "second"]:
        _validate_history(audit, names, groups, entry)
    else:
        with pytest.raises(ValueError, match="eligible predecessors"):
            _validate_history(audit, names, groups, entry)
