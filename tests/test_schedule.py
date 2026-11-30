import numpy as np
import pytest

import duty_cycle.generate as generate
from duty_cycle import _DOWN, _UP
from duty_cycle.schedule import ScheduleProfile, find_scheduled_exits, load_scheduled_exits
from duty_cycle.simulate_external import normalize_condition_factors
from duty_cycle.utils import datetime_to_gps
from tests.test_generate import fake_templates  # noqa: F401 (fixture)

import datetime as dtm

UTC = dtm.timezone.utc


def gps(*args):
    return datetime_to_gps(dtm.datetime(*args, tzinfo=UTC))


def test_find_scheduled_exits():
    # Locks ending at 15:30:04 (scheduled), 16:17:00 (random) and 18:00:00 inside an excluded window
    ends = np.array([gps(2024, 5, 1, 15, 30, 4), gps(2024, 5, 1, 16, 17), gps(2024, 5, 1, 18, 0), gps(2024, 5, 1, 20)])
    starts = np.r_[gps(2024, 5, 1, 12), ends[:-1] + 1800.0]
    out = find_scheduled_exits(starts, ends, exclude_windows=[[ends[2] - 10, ends[2] + 10]])
    np.testing.assert_allclose(out, [[ends[0], ends[0] + 1800.0]])


def test_profile_rate_and_mapping():
    start = gps(2024, 1, 1)  # a Monday
    weeks = 20
    exits = {"H1": np.array([[start + w * 604800 + 2 * 86400 + 55800, start + w * 604800 + 2 * 86400 + 55800 + 7200]
                             for w in range(weeks)]),
             "L1": np.array([[start + w * 604800 + 2 * 86400 + 55860, start + w * 604800 + 2 * 86400 + 55860 + 3600]
                             for w in range(weeks)])}
    prof = ScheduleProfile.from_exits([(exits, (start, start + weeks * 604800))])
    assert len(prof.events) == weeks  # H1 and L1 one minute apart: one event each week
    assert prof.rate_per_week == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(200):
        breaks = prof.draw({"E1": "H1", "E2": None}, start, 70, rng)
        counts.append(len(breaks))
        for b in breaks:
            assert set(b["detectors"]) == {"E1"}
            a, e = b["detectors"]["E1"]
            assert e - a == pytest.approx(7200)
            when = dtm.datetime(1980, 1, 6, tzinfo=UTC) + dtm.timedelta(seconds=a - 18)
            assert (when.weekday(), when.hour, when.minute) == (2, 15, 30)
    assert np.mean(counts) == pytest.approx(10, rel=0.1)


def test_generator_scheduled_exits_profile(fake_templates):  # noqa: F811
    start = gps(2024, 1, 1)
    exits = {"H1": np.array([[start + w * 604800 + 86400 * 5 + 64800, start + w * 604800 + 86400 * 5 + 64800 + 4 * 3600]
                             for w in range(10)])}
    prof = ScheduleProfile.from_exits([(exits, (start, start + 10 * 604800))])
    gen = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=start, duration_days=28,
                                    dt_seconds=60, scheduled_exits={"profile": prof}, common_cause={})
    a = gen.sample(seed=1)
    breaks = gen.network.disturbances["scheduled_exits"].breaks
    assert len(breaks) >= 1
    for b in breaks:
        s, e = b["detectors"]["H1"]
        i, j = int((s - start) // 60) + 1, int((e - start) // 60) - 1
        assert np.all(a["H1"][i:j] == _DOWN)
        assert set(b["detectors"]) == {"H1"}  # the profile only knows H1
    b2 = gen.sample(seed=2)
    assert gen.network.disturbances["scheduled_exits"].breaks != breaks or not np.array_equal(a["H1"], b2["H1"])


def test_scheduled_exits_of_past_run_load():
    breaks = load_scheduled_exits("o4b")
    assert breaks and all(b["restart"] == "up" for b in breaks)


def test_condition_factors_keep_dead_time():
    # Duty factor and loss rate are preserved with a relock floor that the factors do not scale
    pi, g, h = [0.7, 0.3], [1.0, 0.2], [1.0, 3.0]
    mean_up, mean_down, dead = 5.0, 1.0, 0.25
    cu, cd = normalize_condition_factors(pi, g, h, mean_up, mean_down, dead_down=dead)
    up = np.array([cu * gi * mean_up for gi in g])
    down = np.array([dead + cd * hi * (mean_down - dead) for hi in h])
    rate = np.sum(np.array(pi) / (up + down))
    duty = np.sum(np.array(pi) * up / (up + down))
    assert rate == pytest.approx(1 / (mean_up + mean_down), rel=1e-8)
    assert duty == pytest.approx(mean_up / (mean_up + mean_down), rel=1e-8)


def test_align_moves_single_exits_to_others_downtime():
    start = gps(2024, 1, 1)  # a Monday
    prof = ScheduleProfile([{"weekday": 2, "time_s": 55800, "durations_s": {"H1": 3600.0}, "weight": 1.0}], 1.0,
                           ["H1", "L1"], alignment={"H1": {"L1": 4.0}})
    nmax = 20 * 7 * 1440
    down_l1 = np.zeros(nmax, bool)
    down_l1[(7 * 1440) * 3:(7 * 1440) * 6] = True  # L1 down in weeks 3-5
    rng = np.random.default_rng(0)
    brk = prof.draw({"H1": "H1"}, start, 140, rng)[0]
    weeks = []
    for _ in range(2000):
        (a, _), = prof.align([brk], {"H1": np.zeros(nmax, bool), "L1": down_l1}, {"H1": "H1", "L1": "L1"},
                             start, 60.0, rng)[0]["detectors"].values()
        weeks.append(int((a - start) // (7 * 86400)))
    frac = np.mean(np.isin(weeks, [3, 4, 5]))
    # 3 of 20 weeks with odds 4: 12 / (12 + 17) = 0.41, against 0.15 without alignment
    assert abs(frac - 12 / 29) < 0.04
