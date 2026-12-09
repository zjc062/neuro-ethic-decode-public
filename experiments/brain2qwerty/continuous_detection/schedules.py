"""Clock-defined token groups and raw-press edit accounting; no model imports."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


import math

UNSUPPORTED = "<unsupported-observed-press>"


def clock_id(timeline: str, split: str, time: float, origin: float, width: float) -> str:
    """Assign a timestamp to a fixed, split-specific recording clock bin.

    Parameters
    ----------
    timeline, split : str
        Recording ID and either train or val.
    time, origin, width : float
        Query time, recording start and bin width, all in seconds.

    Returns
    -------
    str
        Clock-group ID, with floor-based boundaries measured from the recording start.
    """
    assert (
        split in ("train", "val")
        and all(math.isfinite(x) for x in (time, origin, width))
        and width > 0
    )
    return f"{timeline}|{split}|clock-{math.floor((time - origin) / width)}"


def clock_schedule(support: dict, width: float) -> list[dict]:
    """Divide the eligible recording support into split-specific fixed-clock groups.

    Parameters
    ----------
    support : dict
        Grid support for one recording, including its start time, queried times, observed
        presses, and eligible scored spans in seconds.
    width : float
        Width in seconds of a clock bin, measured from the recording start.

    Returns
    -------
    list of dict
        Ordered clock groups with grid times, observed truths, support intervals and
        eligible exposure in seconds. The supplied perception/unknown mask governs
        which times and intervals contribute.
    """
    timeline = support["record"]["timeline"]
    origin = support["alignment"]["raw_start"]
    groups: dict[str, dict] = {}
    for cell in support["cells"]:
        block = cell["block"]
        split = block["split"]
        assert split in ("train", "val")
        for time in cell["grid"]:
            key = clock_id(timeline, split, time, origin, width)
            item = groups.setdefault(
                key,
                dict(
                    group_id=key,
                    split=split,
                    timeline=timeline,
                    times=[],
                    truths=[],
                    support_spans=[],
                ),
            )
            item["times"].append(float(time))
        for lo, hi in cell["scored_spans"]:
            # Preserve continuous exposure separately from discrete query centers.
            first = math.floor((lo - origin) / width)
            last = math.floor((hi - origin) / width)
            for index in range(first, last + 1):
                a = max(lo, origin + index * width)
                b = min(hi, origin + (index + 1) * width)
                if b <= a:
                    continue
                key = clock_id(timeline, split, (a + b) / 2, origin, width)
                item = groups.setdefault(
                    key,
                    dict(
                        group_id=key,
                        split=split,
                        timeline=timeline,
                        times=[],
                        truths=[],
                        support_spans=[],
                    ),
                )
                item["support_spans"].append([a, b])
        for truth in cell["truths"]:
            assert (
                truth["key_identity_accessed"] and truth["trial_id"] == block["trial_id"]
            )
            key = clock_id(timeline, split, truth["time"], origin, width)
            assert key in groups
            groups[key]["truths"].append(dict(truth))
    for group in groups.values():
        group["times"].sort()
        group["truths"].sort(key=lambda row: (row["time"], row["event_id"]))
        assert len(group["times"]) == len(set(group["times"]))
        assert len({row["event_id"] for row in group["truths"]}) == len(group["truths"])
        assert all(
            clock_id(timeline, group["split"], t, origin, width) == group["group_id"]
            for t in group["times"]
        )
        group["exposure_seconds"] = sum(b - a for a, b in group["support_spans"])
    return sorted(
        groups.values(),
        key=lambda g: (
            g["split"],
            g["times"][0] if g["times"] else g["support_spans"][0][0],
        ),
    )


def candidate_order(
    times: Sequence[float],
    scores: Sequence[float],
    min_separation: float,
) -> list[int]:
    """Rank candidates with deterministic ties and minimum temporal separation.

    Parameters
    ----------
    times, scores : sequence of float
        Unique chronological candidate times in seconds and corresponding detector scores.
    min_separation : float
        Minimum interval in seconds between retained candidates.

    Returns
    -------
    list of int
        Retained row indices ranked by decreasing score, then increasing time.
    """
    assert (
        len(times) == len(scores)
        and len(set(times)) == len(times)
        and min_separation >= 0
    )
    assert all(math.isfinite(v) for v in list(times) + list(scores)) and list(
        times
    ) == sorted(times)
    selected: list[int] = []
    for index in sorted(range(len(times)), key=lambda i: (-scores[i], times[i])):
        if all(abs(times[index] - times[j]) >= min_separation for j in selected):
            selected.append(index)
    return selected


def select_tokens(
    order: list[int],
    scores: Sequence[float],
    *,
    threshold: float | None = None,
    oracle_count: int | None = None,
) -> list[int]:
    """Select chronological events from a shared ranked candidate list.

    Parameters
    ----------
    order : list of int
        Row indices after score ranking and minimum-separation filtering.
    scores : sequence of float
        One score per original time point.
    threshold : float, optional
        Retain candidates with scores strictly greater than this cutoff.
    oracle_count : int, optional
        Alternative to threshold: retain exactly this many eligible candidates.

    Returns
    -------
    list of int
        Selected original indices in chronological order.
    """
    if oracle_count is not None:
        assert threshold is None
        assert type(oracle_count) is int and oracle_count >= 0
        if oracle_count > len(order):
            raise ValueError(
                "Oracle count exceeds frozen candidate support; never pad or duplicate"
            )
        return sorted(order[:oracle_count])
    assert threshold is not None
    return sorted(i for i in order if scores[i] > threshold)


def raw_press_edit(target_codes: list[int], predicted_codes: list[int]) -> dict:
    """Measure edit distance against all observed key presses.

    Parameters
    ----------
    target_codes : list of int
        Observed press classes 0 through 28, with -1 for an unsupported press.
    predicted_codes : list of int
        Native output classes 0 through 28.

    Returns
    -------
    dict
        Edit/count totals, unsupported press count, and edits per observed press.
        The rate is None for an empty target; its insertions still contribute to
        edit totals.
    """
    assert all(type(v) is int and -1 <= v < 29 for v in target_codes)
    assert all(type(v) is int and 0 <= v < 29 for v in predicted_codes)
    target = [UNSUPPORTED if v < 0 else v for v in target_codes]
    previous = list(range(len(predicted_codes) + 1))
    for i, left in enumerate(target, 1):
        current = [i]
        for j, right in enumerate(predicted_codes, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right))
            )
        previous = current
    edits = previous[-1]
    return dict(
        raw_press_token_edits=edits,
        observed_presses=len(target),
        predicted_tokens=len(predicted_codes),
        raw_press_token_edit_rate=edits / len(target) if target else None,
        empty_target=not target,
        unsupported_targets=target.count(UNSUPPORTED),
        absolute_count_error=abs(len(target) - len(predicted_codes)),
    )


def pack_whole_groups(groups: list[dict], token_budget: int) -> list[list[dict]]:
    """Keep each bidirectional attention context intact when packing groups.

    Parameters
    ----------
    groups : list of dict
        Each group has chronological token indices; groups may be empty.
    token_budget : int
        Maximum total tokens per packet.

    Returns
    -------
    list of list of dict
        Packets containing whole groups in the supplied order.
    """
    assert token_budget > 0
    packets = []
    packet: list[dict] = []
    size = 0
    for group in groups:
        n = len(group["indices"])
        if n > token_budget:
            raise ValueError(
                "Context group exceeds execution ceiling; no truncation/splitting"
            )
        if packet and size + n > token_budget:
            packets.append(packet)
            packet = []
            size = 0
        packet.append(group)
        size += n
    if packet:
        packets.append(packet)
    return packets
