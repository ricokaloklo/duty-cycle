"""
Exact likelihood of the slow condition processes (NetworkGenerator(conditions=...)) given the
observed timelines, optionally jointly with the detectors' templates and work-hours clocks.

Model (as in the simulator): a network condition and one condition per detector, each alternating
GOOD/BAD; here the GOOD and BAD stretches are exponential (Weibull shape 1), so the conditions form
a Markov chain. A detector's UP (DOWN) segment that starts while its covering conditions are in
regime r has duration d = dead + f_r (d0 - dead), d0 from the detector's template, f_r = c * the
product of the up_factor_bad (down_factor_bad) of the conditions that are BAD, and (c_u, c_d)
normalized as in the simulator (simulate_external.normalize_condition_factors), so that the
long-run lock-loss rate and duty factor are the template's.

The conditions are independent of the segments, so with the segments' start times fixed by the
data the likelihood is a hidden Markov model over the joint condition state (2^(1 + D) states for D
detectors): the forward algorithm runs over all detectors' segment starts in time order, with the
condition transition between consecutive starts and each segment's likelihood in its detector's
regime. Censoring and interruptions (maintenance, planned breaks, scheduled exits, earthquake
outages) and the earthquake competing hazard are those of the template fits; condition_fit builds
them for the observing runs and runs the fits.

Optional work-hours clocks (work_hours=True): each detector's UP and DOWN durations run on an
operational clock whose rate depends on the local time (see duty_cycle.work_hours). The local time
is known, so this adds no hidden state: a segment has template duration
dead + tau(end) - tau(start + dead), with the clock rate at its end as Jacobian.
"""
import numpy as np
try:
    from numba import njit
except ImportError:  # pure-Python fallback (much slower)
    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)

from .durations import ShiftedWeibullMixture
from .simulate_external import normalize_condition_factors
from .work_hours import WORK_HOURS_KEYS, LocalTimeGrid, clock_at, rate_at

COND_PARAMS = ["mean_good_days", "mean_bad_days", "up_factor_bad", "down_factor_bad"]
PRIOR_BOUNDS = {"mean_good_days": (2.0, 200.0), "mean_bad_days": (0.5, 60.0), "up_factor_bad": (0.05, 1.0),
                "down_factor_bad": (1.0, 20.0)}
WORK_PRIOR_BOUNDS = {"start_hour": (4.0, 12.0), "end_hour": (13.0, 24.0), "up_work": (0.02, 20.0),
                     "up_weekend": (0.02, 20.0), "down_work": (0.02, 20.0), "down_weekend": (0.02, 20.0)}
WORK_GRID_S = 300.0


def segments_with_times(starts, ends, run_start, run_end, interruptions=None):
    """
    The segments of SegmentData.from_up_segments (same censoring and dropping rules), with their
    start and end times: dict of arrays t0, dur, end, up, censored (kept segments only), in the
    input units.
    """
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    seg_start, seg_end, seg_up = [], [], []
    if starts[0] > run_start:
        seg_start.append(run_start); seg_end.append(starts[0]); seg_up.append(False)
    for i in range(len(starts)):
        if i > 0:
            seg_start.append(ends[i - 1]); seg_end.append(starts[i]); seg_up.append(False)
        seg_start.append(starts[i]); seg_end.append(ends[i]); seg_up.append(True)
    if ends[-1] < run_end:
        seg_start.append(ends[-1]); seg_end.append(run_end); seg_up.append(False)
    seg_start, seg_end, seg_up = map(np.asarray, (seg_start, seg_end, seg_up))
    dur = seg_end - seg_start
    censored = np.zeros(len(dur), bool)
    censored[-1] = True
    keep = np.ones(len(dur), bool)
    keep[0] = False  # left-truncated
    if interruptions is not None and len(interruptions):
        for a, b in np.asarray(interruptions, float).reshape(-1, 2):
            censored |= seg_up & (seg_end >= a) & (seg_end <= b)
            overlapping_down = ~seg_up & (seg_start < b) & (seg_end > a)
            began_before = overlapping_down & (seg_start < a)
            dur = np.where(began_before, np.minimum(dur, a - seg_start), dur)
            censored |= began_before
            keep &= ~(overlapping_down & ~began_before)
    return {"t0": seg_start[keep], "dur": dur[keep], "end": seg_end[keep], "up": seg_up[keep], "censored": censored[keep]}


def mixture_from_row(row, state):
    """(weights, scales, shapes, dead) in hours of a template posterior row."""
    k = 1
    while f"shape_{state}_{k + 1}" in row:
        k += 1
    scales = row[f"scale_{state}"] * np.cumprod([1.0] + [row[f"scale_ratio_{state}_{i}"] for i in range(2, k + 1)])
    shapes = np.array([row[f"shape_{state}_{i}"] for i in range(1, k + 1)])
    fracs = np.array([row[f"weight_frac_{state}_{i}"] for i in range(1, k)])
    weights = np.r_[1.0, np.cumprod(1 - fracs)] * np.r_[fracs, 1.0]
    return weights, np.asarray(scales, float), shapes, float(row[f"initial_deadtime_{state}"])


class Detector:
    """Segments (hours) of one detector and its template, for the condition likelihood."""

    def __init__(self, name, up, down, template_row, external_rate_per_h=0.0, hazard_per_h=None):
        """
        up, down: outputs of segments_with_times (seconds) for the UP and DOWN windows;
        hazard_per_h: earthquake hazard [1/h] at the end of each complete UP segment (or None).
        """
        self.name = name
        self.t0 = np.r_[up["t0"][up["up"]], down["t0"][~down["up"]]] / 3600.0
        self.dur = np.r_[up["dur"][up["up"]], down["dur"][~down["up"]]] / 3600.0
        self.is_up = np.r_[np.ones(up["up"].sum(), bool), np.zeros((~down["up"]).sum(), bool)]
        self.cens = np.r_[up["censored"][up["up"]], down["censored"][~down["up"]]]
        h = np.zeros(len(self.dur))
        if hazard_per_h is not None:
            h[: up["up"].sum()] = hazard_per_h
        self.hazard = h
        self.set_template(template_row)
        self.external_rate = external_rate_per_h
        self.grid = None
        self.dur_eff, self.logjac = self.dur, np.zeros(len(self.dur))

    def set_work_grid(self, run_start, run_end, timezone):
        """Local-time grid of the run for the work-hours clocks."""
        self.grid = LocalTimeGrid(run_start, WORK_GRID_S, int(np.ceil((run_end - run_start) / WORK_GRID_S)), timezone)

    def set_work_hours(self, w):
        """Template durations on the work-hours clocks with parameters w (WORK_HOURS_KEYS)."""
        g = self.grid
        dur, jac = self.dur.copy(), np.zeros(len(self.dur))
        for is_up, mix, state in ((True, self.up_mix, "up"), (False, self.down_mix, "down")):
            rates = g.rates(w["start_hour"], w["end_hour"], w[f"{state}_work"], w[f"{state}_weekend"])
            tau = g.clock(rates)
            sel = (self.is_up == is_up) & (self.dur > mix[3])
            t0 = 3600.0 * (self.t0[sel] + mix[3])
            t1 = 3600.0 * (self.t0[sel] + self.dur[sel])
            dur[sel] = mix[3] + (clock_at(t1, g, tau) - clock_at(t0, g, tau)) * g.step_h
            done = sel & ~self.cens
            jac[done] = np.log(rate_at(3600.0 * (self.t0[done] + self.dur[done]), g, rates))
        self.dur_eff, self.logjac = dur, jac

    def set_template(self, row):
        """Template parameters (a posterior row, or the detector's part of a joint parameter set)."""
        self.up_mix = mixture_from_row(row, "up")
        self.down_mix = mixture_from_row(row, "down")
        self.mean_up = ShiftedWeibullMixture(*self.up_mix).mean()
        self.mean_down = ShiftedWeibullMixture(*self.down_mix).mean()

    def segment_loglik(self, f_up, f_down):
        """Log-likelihood of each segment with UP durations scaled by f_up and DOWN by f_down."""
        out = np.empty(len(self.dur))
        for is_up, mix, f in ((True, self.up_mix, f_up), (False, self.down_mix, f_down)):
            w, s, k, dead = mix
            dist = ShiftedWeibullMixture(w, s * f, k, dead)
            sel = self.is_up == is_up
            d, c, h, jac = self.dur_eff[sel], self.cens[sel], self.hazard[sel], self.logjac[sel]
            ll = np.empty(len(d))
            ll[c] = dist.logsf(d[c])
            dc, hc, jc = d[~c], h[~c], jac[~c]
            with np.errstate(divide="ignore"):
                ll[~c] = (np.logaddexp(dist.logpdf(dc) + jc, dist.logsf(dc) + np.log(hc)) if np.any(hc > 0)
                          else dist.logpdf(dc) + jc)
            out[sel] = ll
        return out


@njit(cache=True)
def _forward(dt, det, ll, a, b, cover, pb0):
    """
    Forward algorithm over the joint GOOD/BAD state (bit j: condition j BAD). dt[i]: hours since
    the previous event; det[i]: its detector; ll[i, r]: its log-likelihood in regime r, whose bit
    k is the state of condition cover[det, k] (-1: none); a[i, j], b[j]: GOOD->BAD and BAD->GOOD
    rates [1/h] over the gap before event i; pb0[j]: initial probability of BAD.
    """
    n_cond = len(b)
    n_states = 1 << n_cond
    alpha = np.ones(n_states)
    for s in range(n_states):
        for j in range(n_cond):
            alpha[s] *= pb0[j] if (s >> j) & 1 else 1.0 - pb0[j]
    logl = 0.0
    for i in range(len(dt)):
        for j in range(n_cond):
            lam = a[i, j] + b[j]
            e = np.exp(-lam * dt[i])
            p01 = a[i, j] * (1.0 - e) / lam
            p10 = b[j] * (1.0 - e) / lam
            bit = 1 << j
            for s in range(n_states):
                if s & bit:
                    continue
                x0, x1 = alpha[s], alpha[s | bit]
                alpha[s] = x0 * (1.0 - p01) + x1 * p10
                alpha[s | bit] = x0 * p01 + x1 * (1.0 - p10)
        m = -np.inf
        for r in range(ll.shape[1]):
            if ll[i, r] > m:
                m = ll[i, r]
        if not np.isfinite(m):
            return -np.inf
        d = det[i]
        tot = 0.0
        for s in range(n_states):
            r = 0
            for k in range(cover.shape[1]):
                c = cover[d, k]
                if c >= 0:
                    r += ((s >> c) & 1) << k
            alpha[s] *= np.exp(ll[i, r] - m)
            tot += alpha[s]
        if tot <= 0.0:
            return -np.inf
        logl += m + np.log(tot)
        for s in range(n_states):
            alpha[s] /= tot
    return logl


class ConditionLikelihood:
    """Log-likelihood of condition parameters {f"{cond}:{key}"} (cond: "net", "c_<det>"), optionally
    with the templates (f"{det}:{name}") and work-hours clocks (f"wh_{det}:{key}")."""

    def __init__(self, detectors, template_names=None, work_hours=False):
        """template_names: {detector: [template parameter names]} to fit the templates jointly; None
        keeps each detector's template fixed. work_hours: fit work-hours clocks (detectors need
        set_work_grid)."""
        self.detectors = list(detectors)
        self.template_names = template_names
        self.work_hours = work_hours
        names = [d.name for d in self.detectors]
        self.conds = ["net"] + [f"c_{n}" for n in names]
        cover = -np.ones((len(names), 2), np.int64)
        for k in range(len(names)):
            cover[k, 0], cover[k, 1] = 0, 1 + k
        self.cover = cover
        t0 = np.concatenate([d.t0 for d in self.detectors])
        which = np.concatenate([np.full(len(d.t0), k) for k, d in enumerate(self.detectors)])
        self.order = np.argsort(t0, kind="stable")
        self.det = which[self.order].astype(np.int64)
        self.dt = np.r_[0.0, np.diff(t0[self.order])]
        self.param_names = [f"{c}:{k}" for c in self.conds for k in COND_PARAMS]
        if work_hours:
            self.param_names += [f"wh_{n}:{k}" for n in names for k in WORK_HOURS_KEYS]
        if template_names is not None:
            self.param_names += [f"{d}:{n}" for d, names_ in template_names.items() for n in names_]

    def regime_loglik(self, p):
        """(n_events, 4) log-likelihoods per regime (bit 0: network BAD, bit 1: own BAD), in event order."""
        net = [p[f"net:{k}"] for k in COND_PARAMS]
        pb_net = net[1] / (net[0] + net[1])
        rows = []
        for d in self.detectors:
            own = [p[f"c_{d.name}:{k}"] for k in COND_PARAMS]
            pb_own = own[1] / (own[0] + own[1])
            fr, g, h = [], [], []
            for r in range(4):
                nb, ob = r & 1, (r >> 1) & 1
                fr.append((pb_net if nb else 1 - pb_net) * (pb_own if ob else 1 - pb_own))
                g.append((net[2] if nb else 1.0) * (own[2] if ob else 1.0))
                h.append((net[3] if nb else 1.0) * (own[3] if ob else 1.0))
            cu, cd = normalize_condition_factors(fr, g, h, d.mean_up, d.mean_down, d.external_rate,
                                                 d.up_mix[3], d.down_mix[3])
            rows.append(np.stack([d.segment_loglik(cu * g[r], cd * h[r]) for r in range(4)], axis=1))
        return np.concatenate(rows)[self.order]

    def __call__(self, p):
        """
        Log-likelihood of the timelines for the parameters p.

        Parameters
        ----------
        p : dict
            Parameter name -> value, the names of param_names.

        Returns
        -------
        log_likelihood : float
            -inf for parameters outside the model's domain.
        """
        try:
            for d in self.detectors:
                if self.template_names is not None:
                    d.set_template({n: p[f"{d.name}:{n}"] for n in self.template_names[d.name]})
                if self.work_hours:
                    d.set_work_hours({k: p[f"wh_{d.name}:{k}"] for k in WORK_HOURS_KEYS})
            ll = self.regime_loglik(p)
        except (RuntimeError, ValueError):
            return -np.inf
        a = np.empty((len(self.dt), len(self.conds)))
        b = np.empty(len(self.conds))
        pb0 = np.empty(len(self.conds))
        for j, c in enumerate(self.conds):
            good, bad = p[f"{c}:mean_good_days"], p[f"{c}:mean_bad_days"]
            a[:, j] = 1.0 / (24.0 * good)
            b[j] = 1.0 / (24.0 * bad)
            pb0[j] = bad / (good + bad)
        return _forward(self.dt, self.det, np.ascontiguousarray(ll), a, b, self.cover, pb0)
