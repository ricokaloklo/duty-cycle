import numpy as np
import pytest

import duty_cycle.generate as generate
from duty_cycle import _DOWN, _UP
from duty_cycle.schedule import (
    ExitShape,
    ScheduleProfile,
    add_triggered_exits,
    find_scheduled_exits,
    load_scheduled_exits,
    load_triggered_exits,
    stochastic_outages,
)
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


def ln_model(length_s, sigma=1e-6):
    return {"weights": [1.0], "mu": [float(np.log(length_s))], "sigma": [sigma]}


def quiet_background(**kw):
    return {"rate_per_week": 0.0, "weekday_p": [1 / 7] * 7, "hour_utc_p": [1 / 24] * 24, "half_hour_p": 0.0,
            "sets": {"H1": 1.0}, **kw}


def test_profile_slot_and_mapping():
    start = gps(2024, 1, 1)  # a Monday
    slot = {"timezone": "UTC", "weekday": 2, "time_s": 55800.0, "sd_s": 0.0, "p_week": 0.5,
            "sets": {"": 0.5, "H1": 0.25, "H1+L1": 0.25}, "lengths_ln_s": ln_model(7200.0)}
    prof = ScheduleProfile(["H1", "L1"], quiet_background(), [slot], {"lengths_ln_s": {"H1": ln_model(60.0)}})
    assert prof.rate_per_week == pytest.approx(0.5)
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(300):
        breaks = prof.draw({"E1": "H1", "E2": None}, start, 70, rng)
        counts.append(len(breaks))
        for b in breaks:
            assert set(b["detectors"]) == {"E1"}
            a, e = b["detectors"]["E1"]
            assert e - a == pytest.approx(7200, rel=1e-3)
            when = dtm.datetime(1980, 1, 6, tzinfo=UTC) + dtm.timedelta(seconds=a - 18)
            assert (when.weekday(), when.hour, when.minute) == (2, 15, 30)
    assert np.mean(counts) == pytest.approx(5, rel=0.1)


def test_profile_slot_follows_local_time():
    # 10:00 in Los Angeles is 18:00 UTC in winter and 17:00 UTC in summer
    slot = {"timezone": "America/Los_Angeles", "weekday": 5, "time_s": 36000.0, "sd_s": 0.0, "p_week": 1.0,
            "sets": {"H1": 1.0}, "lengths_ln_s": ln_model(600.0)}
    prof = ScheduleProfile(["H1"], quiet_background(), [slot], {"lengths_ln_s": {"H1": ln_model(60.0)}})
    hours = set()
    for b in prof.draw({"H1": "H1"}, gps(2024, 1, 1), 366, np.random.default_rng(0)):
        a, _ = b["detectors"]["H1"]
        when = dtm.datetime(1980, 1, 6, tzinfo=UTC) + dtm.timedelta(seconds=a - 18)
        assert when.weekday() == 5
        hours.add(when.hour)
    assert hours == {17, 18}


def test_profile_background_sets_times_and_offsets():
    start = gps(2024, 1, 1)
    bg = {"rate_per_week": 2.0, "weekday_p": [0, 0, 0, 0, 1, 0, 0], "hour_utc_p": [0] * 18 + [1] + [0] * 5,
          "half_hour_p": 0.0, "sets": {"H1+L1": 1.0}}
    shape = {"lengths_ln_s": {"H1": ln_model(3600.0), "L1": ln_model(1800.0)}, "offset_mean_s": 60.0}
    prof = ScheduleProfile(["H1", "L1"], bg, [], shape)
    breaks = prof.draw({"E1": "H1", "E2": "L1"}, start, 700, np.random.default_rng(2))
    assert len(breaks) / 2 == pytest.approx(200, rel=0.15)   # 100 weeks at 2 per week, two exits each
    starts = sorted((b["detectors"][n][0], n, b["detectors"][n][1] - b["detectors"][n][0])
                    for b in breaks for n in b["detectors"])
    for a, n, length in starts:
        when = dtm.datetime(1980, 1, 6, tzinfo=UTC) + dtm.timedelta(seconds=a - 18)
        assert when.weekday() == 4 and when.hour in (18, 19)   # the later exit can pass 19:00
        assert length == pytest.approx({"E1": 3600.0, "E2": 1800.0}[n], rel=1e-3)
    gaps = [b[0] - a[0] for a, b in zip(starts[::2], starts[1::2])]
    assert np.mean(gaps) == pytest.approx(60.0, rel=0.25)


def test_exit_shape_lengths_and_correlation():
    from duty_cycle.schedule import ExitShape
    mix = {"weights": [0.3, 0.7], "mu": [np.log(1800.0), np.log(4 * 3600.0)], "sigma": [0.1, 0.3]}
    shape = ExitShape({"H1": mix, "L1": mix}, length_correlation=0.8)
    rng = np.random.default_rng(4)
    draws = [shape.draw({"H1": "H1", "L1": "L1"}, rng) for _ in range(4000)]
    x = np.array([[d["H1"][1], d["L1"][1]] for d in draws])
    assert np.mean(x[:, 0] < 3600) == pytest.approx(0.3, abs=0.03)
    from scipy import stats
    assert stats.spearmanr(x[:, 0], x[:, 1])[0] > 0.6


def test_generator_scheduled_exits_profile(fake_templates):  # noqa: F811
    start = gps(2024, 1, 1)
    bg = {"rate_per_week": 1.0, "weekday_p": [0, 0, 0, 0, 0, 1, 0], "hour_utc_p": [0] * 18 + [1] + [0] * 5,
          "half_hour_p": 0.0, "sets": {"H1": 1.0}}
    prof = ScheduleProfile(["H1"], bg, [], {"lengths_ln_s": {"H1": ln_model(4 * 3600.0)}})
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


def test_stochastic_outages_skip_scheduled_starts():
    down = np.zeros(100, bool)
    down[10:20] = True   # starts in a scheduled interval: not stochastic, even after it ends
    down[40:50] = True   # stochastic
    down[60:80] = True   # stochastic, but a scheduled interval starting at 70 is decided
    m = stochastic_outages(down, [(8, 15, _UP), (70, 90, _UP)])
    assert not m[10:20].any() and m[40:50].all() and m[60:70].all() and not m[70:80].any() and m.sum() == 20


def test_triggered_exits_only_while_partner_in_stochastic_outage():
    n = 20000
    states = {"H1": np.full(n, _UP), "L1": np.full(n, _UP)}
    stochastic = {"H1": np.zeros(n, bool), "L1": np.zeros(n, bool)}
    stochastic["L1"][5000:15000] = True
    group = {"detectors": ["H1"], "partners": ["L1"], "rate_per_day": 2.0}
    shape = ExitShape({"H1": ln_model(600.0)})
    dt_days = 60.0 / 86400
    counts = []
    for seed in range(200):
        x = {k: v.copy() for k, v in states.items()}
        added = add_triggered_exits(x, stochastic, [group], shape, {"H1": "H1", "L1": "L1"}, dt_days,
                                    np.random.default_rng(seed))
        assert all(5000 <= i < 15000 and j - i == 10 for _, i, j in added)
        assert np.all(x["L1"] == _UP)
        counts.append(len(added))
    # Exposure 10000 min = 6.94 d at 2 per day, less the time held out by earlier exits
    expected = 2.0 * 10000 * dt_days
    assert 0.9 * expected < np.mean(counts) <= 1.01 * expected


def test_triggered_group_needs_all_members_up_and_uses_shape():
    n = 5000
    states = {"H1": np.full(n, _UP), "L1": np.full(n, _UP), "V1": np.full(n, _UP)}
    states["L1"][:2500] = _DOWN
    stochastic = {"H1": np.zeros(n, bool), "L1": np.zeros(n, bool), "V1": np.ones(n, bool)}
    group = {"detectors": ["H1", "L1"], "partners": ["V1"], "rate_per_day": 50.0}
    shape = ExitShape({"H1": ln_model(600.0), "L1": ln_model(1200.0)}, offset_mean_s=1.0)
    added = add_triggered_exits(states, stochastic, [group], shape, {"H1": "H1", "L1": "L1", "V1": "V1"},
                                60.0 / 86400, np.random.default_rng(1))
    starts = {}
    for name, i, j in added:
        starts.setdefault(name, []).append((i, j))
    assert starts and all(i >= 2500 for i, _ in starts["H1"])
    for (i, j), (k, m) in zip(starts["H1"], starts["L1"]):
        assert k == i and j - i == 10 and m - k == 20


def test_past_run_replay_leaves_out_triggered_exits():
    groups = load_triggered_exits("o4b")["groups"]
    trig = {(d, round(a, 3)) for g in groups for ev in g["exits"] for d, (a, _) in ev.items()}
    assert trig
    every = load_scheduled_exits("o4b")
    replay = load_scheduled_exits("o4b", triggered=False)
    assert len(every) - len(replay) == len(trig)
    assert not any((d, round(a, 3)) in trig for b in replay for d, (a, _) in b["detectors"].items())
