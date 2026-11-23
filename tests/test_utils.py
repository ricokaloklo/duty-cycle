import numpy as np

from duty_cycle import _UP, _DOWN
from duty_cycle.utils import (
    find_contiguous_up_and_down_segments,
    convert_start_end_indices_to_duration,
    convert_state_bit_timeseries_to_duty_cycle_timeseries,
    convert_duty_cycle_timeseries_to_state_bit_timeseries,
    available_timelines,
    load_timeline,
)


def test_segments_starting_up():
    up, down = find_contiguous_up_and_down_segments(np.array([1, 1, 0, 0, 0, 1]))
    assert up == [[0, 1], [5, 5]]
    assert down == [[2, 4]]


def test_segments_starting_down_have_no_spurious_up_segment():
    up, down = find_contiguous_up_and_down_segments(np.array([0, 0, 1, 1, 0]))
    assert up == [[2, 3]]
    assert down == [[0, 1], [4, 4]]


def test_segments_constant_and_empty():
    assert find_contiguous_up_and_down_segments(np.array([1, 1, 1])) == ([[0, 2]], [])
    assert find_contiguous_up_and_down_segments(np.array([0])) == ([], [[0, 0]])
    assert find_contiguous_up_and_down_segments(np.array([], dtype=int)) == ([], [])


def test_duration_counts_steps():
    assert convert_start_end_indices_to_duration(3, 3, dt=0.5) == 0.5
    assert convert_start_end_indices_to_duration(0, 9, dt=0.1) == 1.0


def test_duty_cycle_roundtrip():
    rng = np.random.default_rng(1)
    for first in (_UP, _DOWN):
        bit_ts = rng.integers(0, 2, size=500)
        bit_ts[:3] = first
        eta = convert_state_bit_timeseries_to_duty_cycle_timeseries(bit_ts)
        assert np.isclose(eta[-1], np.mean(bit_ts == _UP))
        back = convert_duty_cycle_timeseries_to_state_bit_timeseries(eta)
        np.testing.assert_array_equal(back, bit_ts)


def test_all_timelines_load():
    pairs = available_timelines()
    assert ("o3a", "H1") in pairs
    for run, detector in pairs:
        starts, ends, run_start, run_end = load_timeline(run, detector)
        assert len(starts) > 0


def test_up_segments_roundtrip_with_segment_data():
    from duty_cycle.utils import convert_state_bit_timeseries_to_up_segments
    bit_ts = np.array([0, 1, 1, 0, 0, 0, 1, 1, 1, 1])
    seg = convert_state_bit_timeseries_to_up_segments(bit_ts, dt=2.0, start_time=100.0)
    np.testing.assert_array_equal(seg, [[102, 106], [112, 120]])


def test_load_timeline_min_gap():
    from duty_cycle.utils import LOCK_LOSS_MIN_GAP_S, load_timeline
    s, e, rs, re_ = load_timeline("o4b", "V1")
    s2, e2, _, _ = load_timeline("o4b", "V1", min_gap=LOCK_LOSS_MIN_GAP_S)
    assert len(s2) < len(s)
    assert np.all(s2[1:] - e2[:-1] >= LOCK_LOSS_MIN_GAP_S)
    assert s2[0] == s[0] and e2[-1] == e[-1]
    # Only the short gaps are removed from the DOWN time
    short = s[1:] - e[:-1]
    assert np.isclose((e2 - s2).sum(), (e - s).sum() + short[short < LOCK_LOSS_MIN_GAP_S].sum())
