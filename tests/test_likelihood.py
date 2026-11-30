import numpy as np
import pytest
from scipy import optimize

from duty_cycle import _UP
from duty_cycle.likelihood import (
    SegmentData,
    discrete_logpmf_from_logsf,
    shifted_weibull_logsf,
    weibull_vlmc_log_likelihood,
)
from duty_cycle.simulate import WeibullVLMC
from duty_cycle.utils import load_timeline

PARAMS = [
    [0.05, 1.0, 0.0, 0.02, 1.0, 0.0],
    [0.05, 2.5, 0.01, 0.02, 0.6, 0.005],
    [0.2, 0.5, 0.003, 0.01, 3.0, 0.002],
]


def stepwise_log_likelihood(sim, params, bit_ts):
    """Sum of the simulator's own per-step log transition probabilities."""
    sim.params = dict(zip(sim.param_names, params))
    total, last_change = 0.0, 0
    for idx in range(1, len(bit_ts)):
        if bit_ts[idx - 1] == _UP:
            h = sim.transition_prob_utd(idx, last_change, sim.dt, None)
        else:
            h = sim.transition_prob_dtu(idx, last_change, sim.dt, None)
        if bit_ts[idx] != bit_ts[idx - 1]:
            total += np.log(h)
            last_change = idx
        else:
            total += np.log1p(-h)
    return total


@pytest.mark.parametrize("params", PARAMS)
def test_discrete_likelihood_equals_stepwise_product(params):
    sim = WeibullVLMC(nmax=400, truncate_output=False, random_seed=10)
    for _ in range(5):
        bit_ts = sim.simulate_duty_cycle(params)
        data = SegmentData.from_state_bit_timeseries(bit_ts, sim.dt)
        expected = stepwise_log_likelihood(sim, params, bit_ts)
        assert np.isclose(weibull_vlmc_log_likelihood(params, data, dt=sim.dt), expected, rtol=1e-9)
        # And at a different parameter point, to check it is not trivially equal
        other = [p * 1.3 if p > 0 else p for p in params]
        expected = stepwise_log_likelihood(sim, other, bit_ts)
        assert np.isclose(weibull_vlmc_log_likelihood(other, data, dt=sim.dt), expected, rtol=1e-9)


def test_discrete_pmf_normalized():
    dt = 1e-3
    m = np.arange(1, 200_000)
    logsf = lambda t: shifted_weibull_logsf(t, 0.05, 0.7, 0.004)
    assert np.isclose(np.exp(discrete_logpmf_from_logsf(logsf, m, dt)).sum(), 1.0, atol=1e-6)


def test_mle_recovers_truth():
    truth = [0.05, 1.8, 0.004, 0.02, 0.8, 0.002]
    sim = WeibullVLMC(nmax=1000, truncate_output=False, random_seed=11)
    data = SegmentData.concatenate(
        SegmentData.from_state_bit_timeseries(sim.simulate_duty_cycle(truth), sim.dt) for _ in range(100)
    )
    # Fit scale and shape at the true dead times (dead times have a non-smooth likelihood)
    def nll(x):
        p = [np.exp(x[0]), np.exp(x[1]), truth[2], np.exp(x[2]), np.exp(x[3]), truth[5]]
        return -weibull_vlmc_log_likelihood(p, data, dt=sim.dt)
    x0 = np.log([0.1, 1.0, 0.1, 1.0])
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6})
    fit = np.exp(res.x)
    np.testing.assert_allclose(fit, [truth[0], truth[1], truth[3], truth[4]], rtol=0.1)


def test_from_up_segments_bookkeeping():
    # Run [0, 100): DOWN [0,10), UP [10,30), DOWN [30,35), UP [35,60), DOWN [60,100)
    data = SegmentData.from_up_segments([10, 35], [30, 60], run_start=0, run_end=100)
    np.testing.assert_array_equal(data.up, [20, 25])
    np.testing.assert_array_equal(data.down, [5])
    np.testing.assert_array_equal(data.down_censored, [40])
    assert len(data.up_censored) == 0
    # Bridging short gaps merges the UP segments
    merged = SegmentData.from_up_segments([10, 35], [30, 60], run_start=0, run_end=100, min_gap=10)
    np.testing.assert_array_equal(merged.up, [50])


def test_real_timeline_conserves_time():
    starts, ends, run_start, run_end = load_timeline("o3a", "H1")
    data = SegmentData.from_up_segments(starts, ends, run_start, run_end)
    total = data.up.sum() + data.down.sum() + data.up_censored.sum() + data.down_censored.sum()
    # Everything except the dropped first segment
    first = ends[0] - starts[0] if starts[0] == run_start else starts[0] - run_start
    assert np.isclose(total + first, run_end - run_start)
    assert np.isclose(data.up.sum() + data.up_censored.sum() + (first if starts[0] == run_start else 0),
                      np.sum(ends - starts))


from duty_cycle.durations import ShiftedWeibullMixture
from duty_cycle.likelihood import independent_segments_log_likelihood
from duty_cycle.simulate import WeibullMixtureVLMC

MIXTURE_PARAMS = {
    "scale_up": 0.005, "shape_up_1": 0.8, "scale_ratio_up_2": 20.0, "shape_up_2": 1.5,
    "weight_frac_up_1": 0.3, "initial_deadtime_up": 0.001,
    "scale_down": 0.002, "shape_down_1": 1.2, "scale_ratio_down_2": 8.0, "shape_down_2": 0.7,
    "weight_frac_down_1": 0.6, "scale_ratio_down_3": 10.0, "shape_down_3": 2.0,
    "weight_frac_down_2": 0.5, "initial_deadtime_down": 0.0,
}


def test_mixture_distribution_consistency():
    rng = np.random.default_rng(14)
    dist = ShiftedWeibullMixture([0.2, 0.5, 0.3], [0.01, 0.3, 2.0], [0.7, 1.5, 3.0], t_dead=0.002)
    x = dist.sample(200_000, rng)
    assert x.min() > 0.002
    for t in (0.005, 0.1, 1.0, 2.5):
        assert np.isclose(np.mean(x > t), np.exp(dist.logsf(t)), atol=4e-3)
    assert np.isclose(x.mean(), dist.mean(), rtol=1e-2)
    # pdf integrates to the cdf
    grid = np.linspace(0.002, 3.0, 400_001)
    integral = np.trapezoid(np.exp(dist.logpdf(grid[1:])), grid[1:])
    assert np.isclose(integral, dist.cdf(3.0) - dist.cdf(grid[1]), atol=2e-3)


def test_mixture_param_names():
    sim = WeibullMixtureVLMC(nmax=10, ncomponents_up=2, ncomponents_down=3)
    assert set(sim.param_names) == set(MIXTURE_PARAMS)
    assert len(sim.param_labels) == len(sim.param_names)


def test_mixture_discrete_likelihood_equals_stepwise_product():
    sim = WeibullMixtureVLMC(nmax=400, ncomponents_up=2, ncomponents_down=3, truncate_output=False, random_seed=15)
    params = [MIXTURE_PARAMS[n] for n in sim.param_names]
    for _ in range(3):
        bit_ts = sim.simulate_duty_cycle(params)
        data = SegmentData.from_state_bit_timeseries(bit_ts, sim.dt)
        expected = stepwise_log_likelihood(sim, params, bit_ts)
        got = independent_segments_log_likelihood(sim, params, data, dt=sim.dt)
        assert np.isclose(got, expected, rtol=1e-9)


def test_mixture_segment_matches_stepwise():
    import sys, os; sys.path.insert(0, os.path.dirname(__file__))
    from test_simulate import complete_lengths, assert_same_distribution
    sim = WeibullMixtureVLMC(nmax=400, ncomponents_up=2, ncomponents_down=3, truncate_output=False, random_seed=16)
    params = [MIXTURE_PARAMS[n] for n in sim.param_names]
    fast = [sim.simulate_duty_cycle(params) for _ in range(150)]
    slow = [sim.simulate_duty_cycle(params, method="stepwise") for _ in range(150)]
    for a, b in zip(complete_lengths(fast), complete_lengths(slow)):
        assert_same_distribution(a, b)


def test_invalid_mixture_params_give_minus_inf():
    sim = WeibullMixtureVLMC(nmax=10, ncomponents_up=2, ncomponents_down=3)
    bad = dict(MIXTURE_PARAMS, scale_ratio_up_2=0.5)
    data = SegmentData(up=[0.1], down=[0.2])
    assert independent_segments_log_likelihood(sim, bad, data) == -np.inf


def test_from_up_segments_interruptions():
    # Run [0, 100): DOWN [0,10), UP [10,30), DOWN [30,40), UP [40,60), DOWN [60,70), UP [70,100)
    starts, ends = [10, 40, 70], [30, 60, 100]
    plain = SegmentData.from_up_segments(starts, ends, 0, 100)
    np.testing.assert_array_equal(plain.up, [20, 20])
    np.testing.assert_array_equal(plain.down, [10, 10])
    np.testing.assert_array_equal(plain.up_censored, [30])
    # Maintenance window [58, 65]: the UP ending at 60 is censored, the DOWN [60,70) dropped
    data = SegmentData.from_up_segments(starts, ends, 0, 100, interruptions=[(58, 65)])
    np.testing.assert_array_equal(data.up, [20])
    np.testing.assert_array_equal(np.sort(data.up_censored), [20, 30])
    np.testing.assert_array_equal(data.down, [10])
    # Window [33, 36] inside the DOWN [30, 40): its first 3 units are kept, censored
    data = SegmentData.from_up_segments(starts, ends, 0, 100, interruptions=[(33, 36)])
    np.testing.assert_array_equal(data.down, [10])
    np.testing.assert_array_equal(data.down_censored, [3])


def test_scheduled_maintenance_in_network():
    from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator
    from duty_cycle.simulate_external import ScheduledMaintenance
    from duty_cycle.utils import detector_coordinates, gps_to_datetime
    from duty_cycle import _DOWN
    nmax = 28 * 24 * 60  # four weeks at one-minute steps, time unit = day
    net = IndependentUpDownSegmentsNetworkSimulator(nmax=nmax, duration=28.0, truncate_output=False, random_seed=17)
    net.initialize_network(components={"H1": WeibullVLMC}, components_coords=detector_coordinates)
    import functools
    fixed = dict(timezone="America/Los_Angeles", weekday=1, hour=7.75, lognormal_mu=np.log(8.0), lognormal_sigma=0.01)
    net.initialize_disturbances(disturbances={"maint": functools.partial(ScheduledMaintenance, schedule={"H1": fixed})},
                                disturbed_components={"maint": ["H1"]})
    net.disturbances["maint"].start_gps = 1368195220  # O4a start
    # Long locks and fast relocks, so that the maintenance dominates the downtime
    out = net.simulate_duty_cycle([100.0, 1.0, 0.0, 0.01, 1.0, 0.0])
    h1 = out["H1"]
    for k in range(nmax):
        lt = gps_to_datetime(1368195220 + 60 * k, "America/Los_Angeles")
        if lt.weekday() == 1 and lt.hour == 8:
            assert h1[k] == _DOWN
    # Outside maintenance it is almost always UP
    assert np.mean(h1 == _DOWN) < 0.1
    with pytest.raises(NotImplementedError):
        net.simulate_duty_cycle([100.0, 1.0, 0.0, 0.01, 1.0, 0.0], method="stepwise")


def test_fitted_maintenance_model():
    from duty_cycle.simulate_external import ScheduledMaintenance
    from duty_cycle.utils import weekly_local_times_gps
    m = ScheduledMaintenance(nmax=10, duration=1.0, random_seed=3)
    entry = ScheduledMaintenance.default_entry("H1", "o4a")
    assert entry["run"] == "o4a"
    starts = weekly_local_times_gps("America/Los_Angeles", 1, 7.75, 1368195220, 1368195220 + 4000 * 7 * 86400.0)
    t, length = m._draw(entry, starts)
    dm = entry["duration_ln_h"]
    level = dm["intercept"]["o4a"] if dm["per_run"] else dm["intercept"]["pooled"]
    # Mean ln duration of the mixture at that level, start offsets as fitted
    expected = level + np.dot(dm["weights"], dm["offsets"])
    assert np.mean(np.log(length / 3600)) == pytest.approx(expected, abs=0.05)
    assert np.mean((t - starts) / 3600) == pytest.approx(entry["start_offset_h"][0], abs=0.05)
    assert 0.0 < entry["skip_probability"] < 0.2
    with pytest.raises(ValueError):
        ScheduledMaintenance(nmax=10, schedule={"H1": dict(timezone="UTC", weekday=1, hour=8.0, lengths_hours=[1.0])})


def test_from_up_segments_censor_windows_keep_down():
    starts, ends = [10, 40, 70], [30, 60, 100]
    data = SegmentData.from_up_segments(starts, ends, 0, 100, censor_windows=[(59, 61)])
    np.testing.assert_array_equal(data.up, [20])
    np.testing.assert_array_equal(np.sort(data.up_censored), [20, 30])
    np.testing.assert_array_equal(data.down, [10, 10])


def test_common_cause_hits_both_detectors():
    from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator
    from duty_cycle.simulate_external import CommonCauseDisturbance
    from duty_cycle.utils import detector_coordinates
    net = IndependentUpDownSegmentsNetworkSimulator(nmax=20 * 1440, duration=20.0, truncate_output=False, random_seed=18)
    net.initialize_network(components={"H1": WeibullVLMC, "L1": WeibullVLMC}, components_coords=detector_coordinates)
    net.initialize_disturbances(disturbances={"cc": CommonCauseDisturbance}, disturbed_components={"cc": ["H1", "L1"]})
    # Practically never losing lock on their own, so all losses come from common shocks
    out = net.simulate_duty_cycle([1e6, 1.0, 0.0, 0.01, 1.0, 0.0] * 2 + [2.0])
    lh = np.flatnonzero(np.diff(out["H1"]) == -1)
    ll = np.flatnonzero(np.diff(out["L1"]) == -1)
    events = np.flatnonzero(out["cc"] == 1)
    assert len(events) > 10
    assert abs(len(lh) - len(events)) <= 2 and abs(len(ll) - len(events)) <= 2
    # Each H1 loss has an L1 loss within the maximum delay (600 s = 10 one-minute steps)
    assert all(np.min(np.abs(ll - t)) <= 10 for t in lh)


def test_external_competing_hazard_recovers_natural_parameters():
    rng = np.random.default_rng(19)
    lam, k, h_ext = 2.0, 1.5, 0.3
    natural = lam * rng.standard_exponential(4000) ** (1 / k)
    external = rng.exponential(1 / h_ext, 4000)
    d = np.minimum(natural, external)
    data = SegmentData(up=d, down=[1.0], up_external_hazard=np.full(len(d), h_ext))
    naive = SegmentData(up=d, down=[1.0])

    def fit(dd):
        nll = lambda x: -independent_segments_log_likelihood(
            WeibullVLMC(nmax=1), [np.exp(x[0]), np.exp(x[1]), 0.0, 1.0, 1.0, 0.0], dd)
        return np.exp(optimize.minimize(nll, [0.0, 0.0], method="Nelder-Mead").x)

    np.testing.assert_allclose(fit(data), [lam, k], rtol=0.06)
    assert fit(naive)[0] < 0.8 * lam  # ignoring the competing cause shortens the natural locks


def test_external_hazard_survives_scaling_and_from_up_segments():
    data = SegmentData.from_up_segments([10, 40, 70], [30, 60, 100], 0, 100, external_hazard=lambda t: 0.01 * t)
    np.testing.assert_allclose(data.up_external_hazard, [0.3, 0.6])
    np.testing.assert_allclose(data.scaled(0.5).up_external_hazard, [0.6, 1.2])
