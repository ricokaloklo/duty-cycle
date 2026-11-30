import multiprocessing as mp

import numpy as np
import pytest
from scipy import stats

from duty_cycle import _UP, _DOWN
from duty_cycle.simulate import WeibullVLMC, MemorylessMarkovChain
from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator
from duty_cycle.simulate_external import TeleseismicActivity
from duty_cycle.utils import detector_coordinates, find_contiguous_up_and_down_segments

WEIBULL_PARAMS = [
    [0.05, 1.0, 0.0, 0.02, 1.0, 0.0],
    [0.05, 2.5, 0.01, 0.02, 0.6, 0.005],
    [0.2, 0.5, 0.003, 0.01, 3.0, 0.002],
]


def complete_lengths(series_list):
    """Lengths (in steps) of complete UP and DOWN segments, excluding the censored last one."""
    up, down = [], []
    for bit_ts in series_list:
        up_segs, down_segs = find_contiguous_up_and_down_segments(bit_ts)
        segs = sorted([(s, e, 1) for s, e in up_segs] + [(s, e, 0) for s, e in down_segs])[:-1]
        for s, e, is_up in segs:
            (up if is_up else down).append(e - s + 1)
    return np.array(up), np.array(down)


def assert_same_distribution(a, b, alpha=1e-3):
    # Two-sample Anderson-Darling on discrete data; tiny alpha keeps the suite stable
    res = stats.anderson_ksamp([a, b], variant="midrank", method=stats.PermutationMethod(n_resamples=200, random_state=0))
    assert res.pvalue > alpha, f"distributions differ (p={res.pvalue})"


@pytest.mark.parametrize("params", WEIBULL_PARAMS)
def test_weibull_segment_matches_stepwise(params):
    sim = WeibullVLMC(nmax=500, truncate_output=False, random_seed=1)
    fast = [sim.simulate_duty_cycle(params) for _ in range(300)]
    slow = [sim.simulate_duty_cycle(params, method="stepwise") for _ in range(300)]
    assert all(len(x) == 500 for x in fast)
    up_fast, down_fast = complete_lengths(fast)
    up_slow, down_slow = complete_lengths(slow)
    assert_same_distribution(up_fast, up_slow)
    assert_same_distribution(down_fast, down_slow)
    # Duty factor
    df_fast = [np.mean(x == _UP) for x in fast]
    df_slow = [np.mean(x == _UP) for x in slow]
    assert abs(np.mean(df_fast) - np.mean(df_slow)) < 5 * np.std(df_slow) / np.sqrt(len(df_slow)) + 1e-3


def test_weibull_deadtime_is_respected():
    sim = WeibullVLMC(nmax=1000, truncate_output=False, random_seed=2)
    lengths = []
    for _ in range(50):
        up, down = complete_lengths([sim.simulate_duty_cycle([0.01, 1.0, 0.02, 0.01, 1.0, 0.005])])
        lengths.append((up.min(), down.min()))
    lengths = np.array(lengths)
    # A segment cannot end before the dead time: L*dt > t_dead
    assert lengths[:, 0].min() * sim.dt > 0.02
    assert lengths[:, 1].min() * sim.dt > 0.005


def test_markov_segment_matches_stepwise():
    sim = MemorylessMarkovChain(nmax=400, truncate_output=False, random_seed=3)
    fast = [sim.simulate_duty_cycle([0.05, 0.2]) for _ in range(200)]
    slow = [sim.simulate_duty_cycle([0.05, 0.2], method="stepwise") for _ in range(200)]
    for a, b in zip(complete_lengths(fast), complete_lengths(slow)):
        assert_same_distribution(a, b)


def test_truncate_output_drops_last_segment():
    sim = WeibullVLMC(nmax=500, truncate_output=True, random_seed=4)
    for _ in range(20):
        out = sim.simulate_duty_cycle(WEIBULL_PARAMS[0])
        assert len(out) < 500


def test_same_seed_is_reproducible():
    a = WeibullVLMC(nmax=300, random_seed=5).simulate_duty_cycle(WEIBULL_PARAMS[1])
    b = WeibullVLMC(nmax=300, random_seed=5).simulate_duty_cycle(WEIBULL_PARAMS[1])
    np.testing.assert_array_equal(a, b)


def _draw(args):
    sim, seed = args
    sim.set_rng(seed)
    return sim.rng.random()


def test_forked_workers_draw_different_numbers():
    sim = WeibullVLMC(nmax=10, random_seed=6)
    seeds = np.random.SeedSequence(0).spawn(8)
    with mp.get_context("fork").Pool(4) as pool:
        draws = pool.map(_draw, [(sim, s) for s in seeds], chunksize=1)
    assert len(set(draws)) == 8


def make_network(seed):
    net = IndependentUpDownSegmentsNetworkSimulator(nmax=600, truncate_output=False, random_seed=seed)
    net.initialize_network(
        components={"H1": WeibullVLMC, "L1": WeibullVLMC, "V1": WeibullVLMC},
        components_coords=detector_coordinates,
    )
    net.initialize_disturbances(
        disturbances={"teleseismic": TeleseismicActivity},
        disturbed_components={"teleseismic": ["H1", "L1", "V1"]},
    )
    net.disturbances["teleseismic"].wave_speed_km_per_dt = 3.5 * 86400
    return net


def network_summaries(outputs):
    rows = []
    for out in outputs:
        h1, l1 = out["H1"], out["L1"]
        rows.append([
            np.mean(h1 == _UP),
            np.mean(l1 == _UP),
            np.mean((h1 == _UP) & (l1 == _UP)),
            np.sum(np.diff(h1) == -1),  # H1 UP->DOWN transitions
            np.sum(out["teleseismic"] == _UP),
        ])
    return np.array(rows)


def test_network_segment_matches_stepwise():
    # Long UP segments and a high earthquake rate, so that forcing dominates
    params = [0.5, 1.5, 0.0, 0.01, 1.0, 0.002] * 3 + [30.0]
    net = make_network(seed=7)
    assert net.param_names[-1] == "rate^teleseismic"
    fast = network_summaries([net.simulate_duty_cycle(params) for _ in range(300)])
    slow = network_summaries([net.simulate_duty_cycle(params, method="stepwise") for _ in range(300)])
    for j in range(fast.shape[1]):
        assert_same_distribution(fast[:, j], slow[:, j])


def test_network_rng_is_shared():
    net = make_network(seed=8)
    assert net.components["H1"].rng is net.rng
    assert net.disturbances["teleseismic"].rng is net.rng
    net.set_rng(9)
    assert net.components["L1"].rng is net.rng


from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity


def test_loss_probability_monotonic_and_missing_site():
    eq = MagnitudeDependentTeleseismicActivity(nmax=10, random_seed=12)
    p = eq.loss_probability(np.array([5.0, 6.0, 7.0]), 1e4, "L1")
    assert np.all(np.diff(p) > 0)
    assert eq.loss_probability(6.0, 3e3, "H1") > eq.loss_probability(6.0, 1e4, "H1")
    with pytest.raises(KeyError, match="I1"):
        eq.loss_probability(6.0, 1e4, "I1")
    eq2 = MagnitudeDependentTeleseismicActivity(nmax=10, response={"I1": (0.0, 3.0, -5.0)})
    assert np.isclose(eq2.loss_probability(6.0, 1e4, "I1"), 0.5)


def test_magnitude_dependent_network_segment_matches_stepwise():
    def make(seed):
        net = IndependentUpDownSegmentsNetworkSimulator(nmax=600, truncate_output=False, random_seed=seed)
        net.initialize_network(
            components={"H1": WeibullVLMC, "L1": WeibullVLMC},
            components_coords=detector_coordinates,
        )
        net.initialize_disturbances(
            disturbances={"eq": MagnitudeDependentTeleseismicActivity},
            disturbed_components={"eq": ["H1", "L1"]},
        )
        net.disturbances["eq"].wave_speed_km_per_dt = 3.5 * 86400
        net.disturbances["eq"].separate_outages = False  # the step-wise reference has no outage lengths
        return net
    params = [0.5, 1.5, 0.0, 0.01, 1.0, 0.002] * 2 + [60.0]
    net = make(13)

    def summaries(outs):
        return np.array([[np.mean(o["H1"] == _UP), np.mean(o["L1"] == _UP), np.sum(np.diff(o["L1"]) == -1)] for o in outs])

    fast = summaries([net.simulate_duty_cycle(params) for _ in range(300)])
    slow = summaries([net.simulate_duty_cycle(params, method="stepwise") for _ in range(300)])
    for j in range(fast.shape[1]):
        assert_same_distribution(fast[:, j], slow[:, j])
    # L1 is more susceptible than H1 with the default responses
    assert fast[:, 1].mean() < fast[:, 0].mean()


def test_mixture_fitted_tail():
    from scipy import stats
    from duty_cycle.simulate import WeibullMixtureVLMC
    tails = {"down": {"threshold": 0.2, "probability": 0.1, "excess_genpareto": {"shape": 0.36, "scale": 0.3}}}
    sim = WeibullMixtureVLMC(nmax=10, ncomponents_up=1, ncomponents_down=1, tails=tails, random_seed=20)
    sim.params = {"scale_up": 0.1, "shape_up_1": 1.0, "initial_deadtime_up": 0.0,
                  "scale_down": 0.1, "shape_down_1": 1.0, "initial_deadtime_down": 0.0}
    x = sim.sample_durations(_DOWN, 40000)
    assert np.isclose(np.mean(x > 0.2), 0.1, atol=0.01)
    # The excess over the threshold follows the generalized Pareto
    assert stats.kstest(x[x > 0.2] - 0.2, "genpareto", args=(0.36, 0, 0.3)).pvalue > 0.01
    with pytest.raises(ValueError):
        WeibullMixtureVLMC(nmax=10, tails={"down": {"threshold": 0.2, "values": [0.5], "probability": 0.1}})
    # UP has no tail: plain exponential with mean 0.1
    assert np.isclose(sim.sample_durations(_UP, 20000).mean(), 0.1, rtol=0.05)


def test_earthquake_site_copula():
    # Collocated detectors share each event's magnitude and distance, so even independent
    # losses (rho = 0) coincide with probability E[p^2] over events; rho = 1 nests them
    from duty_cycle.utils import great_circle_distance_km
    results = {}
    for rho in (0.0, 1.0):
        eq = MagnitudeDependentTeleseismicActivity(
            nmax=10, random_seed=21, sites={"E1": "EMR", "E2": "EMR"}, site_correlation=rho, loss_correlation=0.0,
            response={"E1": (0.0, 3.0, -5.0), "E2": (0.0, 3.0, -5.0)},
        )
        eq.wave_speed_km_per_dt = 3.5 * 86400
        coords = {"E1": (50.7, 5.9), "E2": (50.7, 5.9)}
        effects = [eq.event_effects(coords) for _ in range(4000)]
        hits = np.array([[n in e for n in ("E1", "E2")] for e in effects])
        results[rho] = (hits[:, 0].mean(), np.mean(hits.all(axis=1)))
    cat = eq.earthquake_catalog
    d = great_circle_distance_km(cat.latitude.to_numpy(), cat.longitude.to_numpy(), 50.7, 5.9)
    p = eq.loss_probability(cat.mag.to_numpy(), d, "E1")
    assert abs(results[0.0][1] - np.mean(p ** 2)) < 0.015
    assert abs(results[1.0][1] - results[1.0][0]) < 1e-12  # nested: both whenever one
    assert abs(results[0.0][0] - np.mean(p)) < 0.02


def test_common_cause_shared_outage_relocks_together():
    from duty_cycle.simulate_external import CommonCauseDisturbance
    net = IndependentUpDownSegmentsNetworkSimulator(nmax=20 * 1440, duration=20.0, truncate_output=False, random_seed=22)
    net.initialize_network(components={"H1": WeibullVLMC, "H2": WeibullVLMC},
                           components_coords={"H1": detector_coordinates["H1"], "H2": detector_coordinates["H1"]})
    import functools
    net.initialize_disturbances(
        disturbances={"site": functools.partial(CommonCauseDisturbance, hit_probability={"H1": 1.0, "H2": 1.0},
                                                max_delay=0.0, shared_outage_probability=1.0,
                                                shared_outage_durations=[0.1])},
        disturbed_components={"site": ["H1", "H2"]},
    )
    out = net.simulate_duty_cycle([1e6, 1.0, 0.0, 0.01, 1.0, 0.0] * 2 + [2.0])
    np.testing.assert_array_equal(out["H1"], out["H2"])
    assert np.sum(np.diff(out["H1"]) == -1) > 10


def test_site_shared_maintenance():
    from duty_cycle.simulate_external import ScheduledMaintenance
    entry = dict(timezone="Europe/Amsterdam", weekday=1, hour=8.0, lognormal_mu=1.8, lognormal_sigma=0.5,
                 site="EMR", restart="down")
    m = ScheduledMaintenance(nmax=28 * 1440, duration=28.0, schedule={"E1": entry, "E2": entry}, random_seed=23)
    m.start_gps = 1420070418
    iv = m.forced_intervals(["E1", "E2"])
    assert iv["E1"] == iv["E2"] and len(iv["E1"]) == 4
    assert all(state == _DOWN for _, _, state in iv["E1"])


def _condition_network(seed, with_condition):
    import functools
    from duty_cycle.simulate_external import WeibullCondition
    net = IndependentUpDownSegmentsNetworkSimulator(nmax=400 * 288, duration=400.0, truncate_output=False, random_seed=seed)
    net.initialize_network(components={"A": WeibullVLMC, "B": WeibullVLMC},
                           components_coords={"A": (0.0, 0.0), "B": (0.0, 0.0)})
    if with_condition:
        net.initialize_disturbances({"cond": WeibullCondition}, {"cond": ["A", "B"]})
    # Locks ~0.3 days, relocks ~0.05 days; GOOD chunks ~20 days, BAD ~5 days
    params = [0.3, 1.0, 0.0, 0.05, 1.0, 0.0] * 2
    if with_condition:
        params += [20.0, 1.5, 0.0, 5.0, 1.5, 0.0, 0.25, 3.0]
    return net, params


def test_condition_preserves_rates_and_correlates_detectors():
    rates, corr = {}, {}
    for with_condition in (False, True):
        net, params = _condition_network(24, with_condition)
        losses, cs = [], []
        for _ in range(4):
            out = net.simulate_duty_cycle(params)
            losses.append(np.sum(np.diff(out["A"]) == -1) / 400.0)
            wa = out["A"][: 57 * 7 * 288].reshape(57, -1).mean(1)
            wb = out["B"][: 57 * 7 * 288].reshape(57, -1).mean(1)
            cs.append(np.corrcoef(wa, wb)[0, 1])
        rates[with_condition], corr[with_condition] = np.mean(losses), np.mean(cs)
    # Same long-run lock-loss rate (within 10%), but correlated weekly duty factors
    assert abs(rates[True] / rates[False] - 1) < 0.1, rates
    assert corr[False] < 0.2 and corr[True] > 0.5, corr


def test_condition_fraction_bad():
    from duty_cycle.simulate_external import WeibullCondition
    c = WeibullCondition(nmax=200_000, duration=20_000.0, random_seed=25)
    c.params = dict(zip(c.param_names, [20.0, 1.5, 0.0, 5.0, 1.5, 0.0, 0.25, 3.0]))
    series = c.simulate_condition()
    assert abs(np.mean(series == _DOWN) - c.fraction_bad()) < 0.03
    f = c.duration_factors(0.3, 0.05)
    pi = np.array([1 - c.fraction_bad(), c.fraction_bad()])
    up, down = np.array(f["up"]) * 0.3, np.array(f["down"]) * 0.05
    assert np.isclose(np.sum(pi / (up + down)), 1 / 0.35)
    assert np.isclose(np.sum(pi * up / (up + down)), 0.3 / 0.35)


def test_two_conditions_preserve_rates():
    from duty_cycle.simulate_external import WeibullCondition
    rates = {}
    for n_cond in (0, 2):
        net = IndependentUpDownSegmentsNetworkSimulator(nmax=400 * 288, duration=400.0, truncate_output=False, random_seed=26)
        net.initialize_network(components={"A": WeibullVLMC}, components_coords={"A": (0.0, 0.0)})
        params = [0.3, 1.0, 0.0, 0.05, 1.0, 0.0]
        if n_cond:
            net.initialize_disturbances({"c1": WeibullCondition, "c2": WeibullCondition}, {"c1": ["A"], "c2": ["A"]})
            params += [20.0, 1.0, 0.0, 5.0, 1.0, 0.0, 0.2, 4.0] + [8.0, 1.0, 0.0, 3.0, 1.0, 0.0, 0.3, 3.0]
        losses, duty = [], []
        for _ in range(4):
            out = net.simulate_duty_cycle(params)
            losses.append(np.sum(np.diff(out["A"]) == -1) / 400.0)
            duty.append(np.mean(out["A"] == _UP))
        rates[n_cond] = (np.mean(losses), np.mean(duty))
    assert abs(rates[2][0] / rates[0][0] - 1) < 0.1, rates
    assert abs(rates[2][1] - rates[0][1]) < 0.02, rates


def test_condition_with_forced_losses_keeps_duty_factor():
    import functools
    from duty_cycle.simulate_external import WeibullCondition, CommonCauseDisturbance
    duty = {}
    for with_cond in (False, True):
        net = IndependentUpDownSegmentsNetworkSimulator(nmax=400 * 288, duration=400.0, truncate_output=False, random_seed=27)
        net.initialize_network(components={"A": WeibullVLMC}, components_coords={"A": {"latitude": 0.0, "longitude": 0.0}})
        dist = {"shock": functools.partial(CommonCauseDisturbance, hit_probability={"A": 1.0}, max_delay=0.0)}
        aff = {"shock": ["A"]}
        params = [0.3, 1.0, 0.0, 0.05, 1.0, 0.0] + [3.0]
        if with_cond:
            dist["c"] = WeibullCondition; aff["c"] = ["A"]
        net.initialize_disturbances(dist, aff)
        names = net.param_names
        vals = dict(zip([n for n in names if not n.endswith("^c")], params))
        vals.update({f"{k}^c": v for k, v in zip(WeibullCondition.param_names, [20.0, 1.0, 0.0, 5.0, 1.0, 0.0, 0.2, 5.0])})
        ds = []
        for i in range(6):
            net.set_rng(i)
            out = net.simulate_duty_cycle([vals[n] for n in names])
            ds.append(np.mean(out["A"] == _UP))
        duty[with_cond] = np.mean(ds)
    # Without accounting for the forced losses the duty factor rises by ~0.04
    assert abs(duty[True] - duty[False]) < 0.025, duty


def test_periodic_downtime():
    from duty_cycle.simulate_external import PeriodicDowntime
    p = PeriodicDowntime(nmax=60 * 24 * 60, duration=60.0, period_days=14.0, first_start_gps=1e9 + 2 * 86400,
                         length_hours=6.0, random_seed=28)
    p.start_gps = 1e9
    iv = p.forced_intervals(["A", "B"])["A"]
    starts = np.array([a for a, _, _ in iv])
    # Every 14 days from day 2, in one-minute steps, each 6 h long
    np.testing.assert_array_equal(starts, (2 + 14 * np.arange(5)) * 1440)
    assert all(b - a == 360 for a, b, _ in iv)
    j = PeriodicDowntime(nmax=60 * 24 * 60, duration=60.0, period_days=14.0, lognormal=(1.0, 0.3),
                         jitter_hours=12.0, skip_probability=0.5, random_seed=29)
    j.start_gps = 1e9
    assert 0 < len(j.forced_intervals(["A"])["A"]) <= 5


def test_scaled_durations_keep_dead_time():
    from duty_cycle.simulate import WeibullMixtureVLMC
    sim = WeibullMixtureVLMC(nmax=100000, ncomponents_up=1, ncomponents_down=1, random_seed=3)
    sim.dt = 1.0 / 1440
    sim.params = {"scale_up": 0.1, "shape_up_1": 1.0, "initial_deadtime_up": 0.0,
                  "scale_down": 0.02, "shape_down_1": 1.0, "initial_deadtime_down": 0.01}
    lengths = sim.sample_segment_lengths_scaled(_DOWN, 5000, 0.2)
    # The dead time (14.4 steps) is not scaled, only the part above it
    assert lengths.min() >= 14
    assert np.isclose(lengths.mean(), 14.4 + 0.2 * 28.8, rtol=0.05)


def test_earthquake_timing_model():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ
    eq = EQ(nmax=10, random_seed=1)
    # Loss-time density integrates to 1 over the window
    t_p, t_r = EQ.arrival_times_s(8000.0)
    t = np.linspace(t_p - 0.3 * (t_r - t_p), t_p + 1.5 * (t_r - t_p), 20001)
    for mag in (5.2, 6.5):
        f = eq.loss_time_density(t, mag, 8000.0)
        assert np.isclose(np.trapezoid(f, t), 1.0, atol=0.01)
    # Large events unlock mostly near the P arrival, small ones mostly with the surface waves
    big = np.array([eq.sample_phase(7.0, u) for u in eq.rng.random(4000)])
    small = np.array([eq.sample_phase(5.2, u) for u in eq.rng.random(4000)])
    assert np.mean(big < 0.4) > 0.75 and np.mean(small > 0.8) > 0.4
    # P arrival from the IASP91 table: ~10 min at 60 degrees
    assert 590 < EQ.arrival_times_s(60 * 111.195)[0] < 620


def test_earthquake_losses_share_timing_across_sites():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ
    eq = EQ(nmax=10, random_seed=2, response={"H1": (20.0, 0.0, 0.0), "L1": (20.0, 0.0, 0.0)}, separate_outages=False)
    eq.dt = 1.0 / 86400  # one-second steps, time unit of a day
    coords = {"H1": (46.455, -119.408), "L1": (30.563, -90.774)}
    pairs = []
    for _ in range(600):
        d = eq.event_effects(coords)
        pairs.append((d["H1"], d["L1"]))
    a, b = np.array(pairs, dtype=float).T
    # Both always lose lock (p ~ 1); their times correlate through the shared phase draw
    assert np.corrcoef(a, b)[0, 1] > 0.3


def test_forcing_does_not_restart_outages():
    from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator as Net

    class Fixed:
        """UP segments of 50 steps, DOWN segments of 40 steps."""
        def sample_segment_lengths(self, state, size):
            return np.full(size, 50 if state == _UP else 40)
        def simulate_segment_lengths(self, state, nmax):
            raise AssertionError("forcing expected")

    net = Net(nmax=300, truncate_output=False)
    # Natural: UP [0, 50), DOWN [50, 90), UP [90, 140), ...
    # Forced loss at 60 and a maintenance window [70, 80) while DOWN: no effect
    out = net._simulate_component_with_forcing(Fixed(), _UP, [60], [(70, 80, _DOWN)])
    assert np.all(out[50:90] == _DOWN) and np.all(out[90:140] == _UP)
    # A window [85, 120) restarting DOWN outlasts the outage: DOWN until 120, then a fresh 40-step relock
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [(85, 120, _DOWN)])
    assert np.all(out[50:160] == _DOWN) and np.all(out[160:210] == _UP)
    # While UP, a forced loss at 20 ends the lock; a break [100, 130) restarting UP holds it DOWN
    out = net._simulate_component_with_forcing(Fixed(), _UP, [20], [(100, 130, _UP)])
    assert np.all(out[:20] == _UP) and np.all(out[20:60] == _DOWN) and np.all(out[60:100] == _UP)
    assert np.all(out[100:130] == _DOWN) and np.all(out[130:180] == _UP)


def test_loss_intervals_only_act_while_up():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ, SharedOutages
    from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator as Net

    class Fixed:
        """UP segments of 50 steps, DOWN segments of 40 steps."""
        def sample_segment_lengths(self, state, size):
            return np.full(size, 50 if state == _UP else 40)

    net = Net(nmax=300, truncate_output=False)
    # An earthquake outage [60, 120) arriving during the natural outage [50, 90): no effect
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [], loss_intervals=[(60, 120, _UP)])
    assert np.all(out[50:90] == _DOWN) and np.all(out[90:140] == _UP)
    # ... whereas a shared outage arriving during it counts its length (60) from the outage's start (50)
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [], anchored_intervals=[(60, 120, _UP)])
    assert np.all(out[50:110] == _DOWN) and np.all(out[110:160] == _UP)
    # and one shorter than the outage under way changes nothing
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [], anchored_intervals=[(60, 80, _UP)])
    assert np.all(out[50:90] == _DOWN) and np.all(out[90:140] == _UP)
    # While UP, a shared outage [20, 70) holds it DOWN for its own length
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [], anchored_intervals=[(20, 70, _UP)])
    assert np.all(out[:20] == _UP) and np.all(out[20:70] == _DOWN) and np.all(out[70:120] == _UP)
    # While UP, an earthquake outage [20, 30) lasts its own length, then UP; maintenance [25, 45)
    # starting during it extends it
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [], loss_intervals=[(20, 30, _UP)])
    assert np.all(out[20:30] == _DOWN) and np.all(out[30:80] == _UP)
    out = net._simulate_component_with_forcing(Fixed(), _UP, [], [(25, 45, _UP)], loss_intervals=[(20, 30, _UP)])
    assert np.all(out[20:45] == _DOWN) and np.all(out[45:95] == _UP)
    assert EQ.extends_outages is False and getattr(SharedOutages, "extends_outages", True) is True


def test_earthquake_outage_lengths_from_fitted_model():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ
    model = {"intercept": {"pooled": np.log(2.0), "o4a": np.log(4.0)}, "slope": 0.5, "offsets": [0.0, 1.0],
             "sigmas": [0.3, 0.6], "weights": [0.8, 0.2], "per_run": True}
    eq = EQ(nmax=10, random_seed=3, outage_models={"X1": model}, response={"X1": (20.0, 0.0, 0.0)})
    x = np.log([eq.sample_outage_hours(7.0, "X1") for _ in range(20000)])
    # A model given directly uses its pooled level: mean ln h = ln 2 + 0.5 + 0.2 * 1.0
    assert np.mean(x) == pytest.approx(np.log(2.0) + 0.5 + 0.2, abs=0.02)
    assert np.std(x) == pytest.approx(np.sqrt(0.8 * 0.09 + 0.2 * 0.36 + 0.16), abs=0.02)
    # A detector on another's template: that detector's shipped model at the template run's level
    eq2 = EQ(nmax=10, random_seed=4, outage_roles={"E1": ("L1", "o1"), "E2": ("L1", "o3a")})
    m1 = np.median([eq2.sample_outage_hours(6.0, "E1") for _ in range(4000)])
    m2 = np.median([eq2.sample_outage_hours(6.0, "E2") for _ in range(4000)])
    assert m1 > m2   # L1 earthquake outages were longer in O1 than in O3a
    d = eq.event_effects({"X1": (46.455, -119.408)})
    delay, hold, restart = d["X1"]
    assert restart == _UP and hold >= 1


def test_earthquake_losses_correlated_across_sites():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ
    resp = {"H1": (0.0, 0.0, 0.0), "L1": (0.0, 0.0, 0.0)}   # p = 0.5 each
    for rho, lo, hi in ((0.0, 0.23, 0.27), (0.6, 0.33, 0.38)):
        eq = EQ(nmax=10, random_seed=5, response=resp, loss_correlation=rho)
        u = [eq._uniforms(["H1", "L1"]) for _ in range(20000)]
        both = np.mean([(a["H1"] < 0.5) and (a["L1"] < 0.5) for a in u])
        # P(both) = 1/4 + arcsin(rho) / (2 pi): 0.25 and 0.352
        assert lo < both < hi
    eq = EQ(nmax=10, random_seed=6)
    assert eq.loss_correlation == pytest.approx(EQ._load_outage_model()["loss_correlation"])


def test_weak_earthquake_gives_ordinary_relock():
    from duty_cycle.simulate_external import MagnitudeDependentTeleseismicActivity as EQ
    eq = EQ(nmax=10, random_seed=5, response={"H1": (-0.5, 0.0, 0.0)})  # p ~ 0.38, below the 0.5 threshold
    eq.dt = 60.0 / 86400
    effects = [eq.event_effects({"H1": (46.455, -119.408)}) for _ in range(300)]
    assert any("H1" in d for d in effects) and all(not isinstance(d.get("H1", 0), tuple) for d in effects)


def test_normalize_condition_factors_extreme_regimes():
    # A draw on which fsolve stalls (BAD 84% of the time, relocks x18): the fallback solves it
    from duty_cycle.simulate_external import normalize_condition_factors
    pi = [0.049, 0.844, 0.006, 0.101]
    g, h = [1.0, 0.163, 0.336, 0.055], [1.0, 18.026, 2.085, 37.587]
    mu, md, lam, dd = 0.4424304448145527, 0.10164534445663947, 0.9562982005141389, 0.010405083333333334
    cu, cd = normalize_condition_factors(pi, g, h, mu, md, external_rate=lam, dead_down=dd)
    pi, g, h = (np.asarray(x) for x in (pi, g, h))
    eff = 1 / (1 / mu + lam)
    up = 1 / (1 / (cu * g * mu) + lam)
    cycle = up + dd + cd * h * (md - dd)
    assert np.isclose(np.sum(pi / cycle), 1 / (eff + md), rtol=1e-6)
    assert np.isclose(np.sum(pi * up / cycle), eff / (eff + md), atol=1e-6)
