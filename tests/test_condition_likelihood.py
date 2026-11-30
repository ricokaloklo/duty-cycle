import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

from duty_cycle import condition_likelihood as CL

TEMPLATE = {"scale_up": 5.0, "shape_up_1": 0.9, "initial_deadtime_up": 0.0,
            "scale_down": 0.5, "shape_down_1": 1.3, "scale_ratio_down_2": 8.0, "shape_down_2": 0.8,
            "weight_frac_down_1": 0.7, "initial_deadtime_down": 0.2}


def fake_detector(name, seed, span_h=2000.0):
    """A detector with random UP/DOWN segments (seconds) and maintenance-like interruptions."""
    rng = np.random.default_rng(seed)
    t, starts, ends = 3600.0 * rng.uniform(0, 3), [], []
    while t < 3600 * span_h:
        starts.append(t)
        t += 3600 * rng.weibull(0.9) * 5
        ends.append(t)
        t += 3600 * (0.2 + rng.exponential(0.8))
    starts, ends = np.array(starts), np.array(ends)
    keep = ends < 3600 * span_h
    starts, ends = starts[keep], ends[keep]
    interruptions = np.array([[3600.0 * h, 3600.0 * (h + 4)] for h in range(100, int(span_h), 168)])
    up = CL.segments_with_times(starts, ends, 0.0, 3600 * span_h, interruptions)
    down = CL.segments_with_times(starts, ends, 0.0, 3600 * span_h, interruptions)
    return CL.Detector(name, up, down, pd.Series(TEMPLATE))


def params(conds, good=30.0, bad=3.0, up=0.5, down=2.0):
    return {f"{c}:{k}": v for c in conds for k, v in zip(CL.COND_PARAMS, (good, bad, up, down))}


def test_factors_one_give_the_template_likelihood():
    dets = [fake_detector("H1", 1), fake_detector("L1", 2)]
    like = CL.ConditionLikelihood(dets)
    assert like.conds == ["net", "c_H1", "c_L1"]
    flat = params(like.conds, up=1.0, down=1.0)
    template = sum(d.segment_loglik(1.0, 1.0).sum() for d in dets)
    assert like(flat) == pytest.approx(template, rel=1e-10)
    # Conditions that change durations change the likelihood
    assert like(params(like.conds)) != pytest.approx(template)


def test_forward_matches_matrix_exponentials():
    """The forward recursion against the joint chain propagated with expm of its generator."""
    rng = np.random.default_rng(0)
    n_cond, n_ev = 3, 7
    a_rates, b = rng.uniform(0.01, 0.2, n_cond), rng.uniform(0.05, 0.5, n_cond)
    dt = np.r_[0.0, rng.uniform(0.5, 30, n_ev - 1)]
    det = rng.integers(0, 2, n_ev).astype(np.int64)
    cover = np.array([[0, 1], [0, 2]], np.int64)   # detector k: network condition and its own
    ll = rng.normal(-2, 1, (n_ev, 4))
    pb0 = a_rates / (a_rates + b)
    a = np.tile(a_rates, (n_ev, 1))
    got = CL._forward(dt, det, ll, a, b, cover, pb0)

    n_states = 2 ** n_cond
    Q = np.zeros((n_states, n_states))
    for s in range(n_states):
        for j in range(n_cond):
            t = s ^ (1 << j)
            Q[s, t] = b[j] if (s >> j) & 1 else a_rates[j]
        Q[s, s] = -Q[s].sum()
    alpha = np.array([np.prod([pb0[j] if (s >> j) & 1 else 1 - pb0[j] for j in range(n_cond)]) for s in range(n_states)])
    total = 0.0
    for i in range(n_ev):
        alpha = alpha @ expm(Q * dt[i])
        r = [sum((((s >> cover[det[i], k]) & 1) << k) for k in range(2)) for s in range(n_states)]
        alpha = alpha * np.exp(ll[i, r])
        total += np.log(alpha.sum())
        alpha /= alpha.sum()
    assert got == pytest.approx(total, rel=1e-10)


def test_segments_with_times_censoring():
    # Locks [10, 20), [30, 50), [60, 70) in a run [0, 100) with an interruption [45, 62]
    up = CL.segments_with_times([10, 30, 60], [20, 50, 70], 0, 100, interruptions=[[45, 62]])
    segs = list(zip(up["t0"], up["dur"], up["up"], up["censored"]))
    assert (30.0, 20.0, True, True) in segs        # the lock ended in the interruption is censored
    assert not any(t0 == 50 for t0, *_ in segs)     # the outage started in it is dropped
    assert segs[-1][3]                              # the last segment is right-censored
    assert segs[0][0] == 10                         # the first (left-truncated) segment is dropped


def test_generator_hazard_gives_the_simulated_survival():
    """exp(-integral of the generator-form hazard) = prod_e (1 - p_e [F_e(t) - F_e(s)]), the
    probability that no event hits a lock over [s, t] in the simulator."""
    from duty_cycle.condition_fit import _catalog, earthquake_hazard
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity
    eq = MagnitudeDependentTeleseismicActivity(nmax=1)
    t0, mag, dist, p = _catalog("o4a", "H1")
    keep = p > 1e-4
    t0, mag, dist, p = t0[keep], mag[keep], dist[keep], p[keep]
    e = int(np.argmin(np.abs(p - 0.5)))                    # an event with a 50% chance of a loss
    s = t0[e] - 600.0
    t = np.linspace(s, t0[e] + 6 * 3600, 20001)
    h = earthquake_hazard("o4a", "H1", "generator")(t, s)
    integral = np.concatenate([[0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(t))])
    surv = np.prod(1 - p * (eq.loss_time_cdf(t[:, None] - t0, mag, dist) - eq.loss_time_cdf(s - t0, mag, dist)), axis=1)
    assert -integral[-1] == pytest.approx(np.log(surv[-1]), rel=1e-3)
    assert 1 - surv[-1] > 0.3                              # the check covers a sizeable hazard
    h_sum = earthquake_hazard("o4a", "H1", "sum")(t)
    assert np.all(h >= h_sum - 1e-15) and h[0] == pytest.approx(h_sum[0])


def test_o4a_matches_the_shipped_fit():
    """Regression: the O4a likelihood at the first sample of the shipped preset."""
    from duty_cycle.condition_fit import make_likelihood
    from duty_cycle.generate import CONDITION_DIR, load_condition_preset
    config = load_condition_preset("o4a")["fit_config"]
    like, priors = make_likelihood("o4a", work_hours=config["work_hours"],
                                   earthquake_hazard_form=config["earthquake_hazard_form"])
    assert set(priors) == set(like.param_names)
    row = pd.read_csv(CONDITION_DIR / "o4a.csv").iloc[0]
    p = {}
    for n in like.param_names:
        c, k = n.split(":", 1)
        p[n] = (row[f"{c}:scale_good_days"] if k == "mean_good_days" else
                row[f"{c}:scale_bad_days"] if k == "mean_bad_days" else row[n])
    assert like(p) == pytest.approx(-3362.4043182658447, abs=1e-6)


def test_preset_export_round_trip(tmp_path, monkeypatch):
    from duty_cycle import generate
    from duty_cycle.condition_fit import export_preset
    rng = np.random.default_rng(1)
    tmpl = generate.load_template("o4a_H1")["posterior"].iloc[0]
    post = pd.DataFrame([{**params(["net", "c_H1"], good=g, bad=1.0), **{f"H1:{k}": v for k, v in tmpl.items()}}
                         for g in rng.uniform(5, 50, 20)])
    export_preset(post, "o4a", tmp_path, nsample=50)
    monkeypatch.setattr(generate, "CONDITION_DIR", tmp_path)
    preset = generate.load_condition_preset("o4a")
    assert preset["conditions"] == {"net": ["H1"], "c_H1": ["H1"]} and preset["templates"] == {"H1": "o4a_H1"}
    assert np.all(preset["samples"]["net:shape"] == 1.0)
    gen = generate.NetworkGenerator({"H1": "o4a_H1"}, start_gps=1368975618, duration_days=10, earthquakes=False,
                                    maintenance=False, conditions="o4a")
    assert gen.joint_template_detectors == ["H1"]
    assert len(gen.sample(seed=0)["H1"]) == 10 * 1440


def test_preset_fit_config_and_work_hours(tmp_path, monkeypatch):
    from duty_cycle import generate
    from duty_cycle.condition_fit import export_preset, fit_config
    from duty_cycle.work_hours import WORK_HOURS_KEYS
    rng = np.random.default_rng(2)
    tmpl = generate.load_template("o4a_H1")["posterior"].iloc[0]
    wh = dict(zip(WORK_HOURS_KEYS, (8.0, 17.0, 0.5, 1.0, 2.0, 1.0)))
    post = pd.DataFrame([{**params(["net", "c_H1"], good=g, bad=1.0), **{f"H1:{k}": v for k, v in tmpl.items()},
                          **{f"wh_H1:{k}": v * (1 + 0.01 * i) for k, v in wh.items()}}
                         for i, g in enumerate(rng.uniform(5, 50, 20))])
    config = fit_config("o4a", ["H1"], work_hours=True, earthquake_hazard_form="generator", nlive=1000)
    export_preset(post, "o4a", tmp_path, nsample=50, fit_config=config)
    monkeypatch.setattr(generate, "CONDITION_DIR", tmp_path)
    preset = generate.load_condition_preset("o4a")
    assert preset["fit_config"] == config
    assert all(f"wh_H1:{k}" in preset["samples"].columns for k in WORK_HOURS_KEYS)
    assert "work-hours" in preset["notes"] and "without shared_outages" in preset["notes"]
    kw = dict(start_gps=1368975618, duration_days=10, earthquakes=False, maintenance=False, conditions="o4a")
    gen = generate.NetworkGenerator({"H1": "o4a_H1"}, **kw)
    assert gen.preset_work_hours == ["H1"]
    gen.draw_parameters(np.random.default_rng(0))
    assert set(gen.network.clocks) == {"H1"}
    # Explicit work hours win over the preset's
    gen.draw_parameters(np.random.default_rng(0), work_hours={"H1": {"up_work": 1.0, "up_weekend": 1.0,
                                                                     "down_work": 1.0, "down_weekend": 1.0}})
    assert np.allclose(np.diff(gen.network.clocks["H1"]["up"]), 1.0)
    with pytest.raises(ValueError, match="shared outages in the data"):
        generate.NetworkGenerator({"H1": "o4a_H1"}, shared_outages="o4a", **kw)


def test_shipped_preset_config():
    from duty_cycle.generate import load_condition_preset
    config = load_condition_preset("o4b")["fit_config"]
    assert config["shared_outages_in_data"] and config["work_hours"] and config["earthquake_hazard_form"] == "generator"


def test_span_cuts_the_run():
    """A fit span inside the run: segments cut at its ends, forced-loss rate from its own events."""
    from duty_cycle.condition_fit import forced_loss_rate, run_detector
    from duty_cycle.utils import OBSERVING_RUN_SPANS
    rs, re_ = OBSERVING_RUN_SPANS["o4a"]
    mid = rs + 0.5 * (re_ - rs)
    full, first, second = (run_detector("o4a", "H1", span=s) for s in (None, (rs, mid), (mid, re_)))
    assert np.all(3600 * (first.t0 + first.dur) <= mid + 1e-3) and np.all(3600 * second.t0 >= mid - 1e-3)
    n = lambda d: int(d.is_up.sum())
    assert abs(n(first) + n(second) - n(full)) <= 2      # the lock across the cut counts in both halves
    r = lambda s: forced_loss_rate("o4a", "H1", span=s) * (s[1] - s[0])
    assert r((rs, mid)) + r((mid, re_)) == pytest.approx(r((rs, re_)))
