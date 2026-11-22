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
