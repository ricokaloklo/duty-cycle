"""
Exact likelihoods for detectors whose UP and DOWN segment lengths are independent.

For such a semi-Markov (alternating renewal) process, the probability of an observed
state time series factorizes over segments: each segment whose end was observed
contributes the probability (density) of its duration, and a segment still running when
the observation stopped contributes the probability of lasting at least that long
(right censoring). A segment already running when the observation started has an unknown
start, so it is dropped: the likelihood is then conditioned on the first observed change,
which is exact for a renewal process.

Two flavors are provided:

- discrete (pass dt): exactly the distribution of the step-wise simulator, where a
  segment lasts L steps with P(L > m) = S(m*dt);
- continuous (dt=None): the shifted Weibull density itself, appropriate for real data
  recorded at a much finer resolution than the segment durations.
"""
import numpy as np

from . import _UP, _DOWN
from .simulate import WeibullVLMC
from .utils import find_contiguous_up_and_down_segments


class SegmentData:
    """
    Durations of the UP and DOWN segments of one or more observations.

    Attributes
    ----------
    up, down : np.ndarray
        Durations of segments whose end was observed.
    up_censored, down_censored : np.ndarray
        Durations observed so far of segments still running at the end of an observation.
    up_external_hazard : np.ndarray
        For each complete UP segment, the hazard rate (per unit time) of an external,
        competing cause of lock loss (e.g. earthquakes) at the moment it ended; zeros by
        default. See segment_log_likelihood.
    """
    def __init__(self, up=(), down=(), up_censored=(), down_censored=(), up_external_hazard=None):
        """Arrays as in the class docstring (any array_like)."""
        self.up = np.asarray(up, dtype=float)
        self.down = np.asarray(down, dtype=float)
        self.up_censored = np.asarray(up_censored, dtype=float)
        self.down_censored = np.asarray(down_censored, dtype=float)
        if up_external_hazard is None:
            up_external_hazard = np.zeros(len(self.up))
        self.up_external_hazard = np.asarray(up_external_hazard, dtype=float)
        assert len(self.up_external_hazard) == len(self.up), "one external hazard per complete UP segment"

    def __repr__(self):
        """Counts of each kind of segment."""
        return (
            f"SegmentData(up={len(self.up)}, down={len(self.down)}, "
            f"up_censored={len(self.up_censored)}, down_censored={len(self.down_censored)})"
        )

    def __len__(self):
        """Total number of segments, censored ones included."""
        return len(self.up) + len(self.down) + len(self.up_censored) + len(self.down_censored)

    def scaled(self, factor):
        """Return a copy with all durations multiplied by factor (e.g. to change units)."""
        return SegmentData(
            self.up * factor, self.down * factor,
            self.up_censored * factor, self.down_censored * factor,
            up_external_hazard=self.up_external_hazard / factor,
        )

    @classmethod
    def concatenate(cls, datasets):
        """Pool independent observations."""
        datasets = list(datasets)
        return cls(
            np.concatenate([d.up for d in datasets]),
            np.concatenate([d.down for d in datasets]),
            np.concatenate([d.up_censored for d in datasets]),
            np.concatenate([d.down_censored for d in datasets]),
            up_external_hazard=np.concatenate([d.up_external_hazard for d in datasets]),
        )

    @classmethod
    def from_state_bit_timeseries(cls, bit_ts, dt, first_segment="complete", last_segment="censored"):
        """
        Extract segment durations from a state time series.

        Parameters
        ----------
        bit_ts : array_like
            Time series of _UP/_DOWN states.
        dt : float
            Time step; a segment of L steps lasts L*dt.
        first_segment : str, optional
            "complete" if the first segment started at step 0 (as in the simulators, which
            start a fresh segment), or "drop" if it may have started before the observation.
        last_segment : str, optional
            "censored" if the observation stopped while the last segment was running (the
            default, and the case for truncate_output=False), "complete" if the series was
            cut right before a change (truncate_output=True), or "drop".

        Returns
        -------
        data : SegmentData
        """
        assert first_segment in ("complete", "drop")
        assert last_segment in ("censored", "complete", "drop")
        up_segs, down_segs = find_contiguous_up_and_down_segments(bit_ts)
        segments = sorted(
            [(s, e, True) for s, e in up_segs] + [(s, e, False) for s, e in down_segs]
        )
        durations = [(e - s + 1) * dt for s, e, _ in segments]
        is_up = [u for _, _, u in segments]

        last = None
        if len(segments) > 0:
            last = (durations.pop(), is_up.pop())
        first_dropped = first_segment == "drop"
        if first_dropped and len(durations) > 0:
            durations, is_up = durations[1:], is_up[1:]

        durations = np.asarray(durations, dtype=float)
        is_up = np.asarray(is_up, dtype=bool)
        data = cls(up=durations[is_up], down=durations[~is_up])

        # The last segment is also the first one when there is no change at all
        if last is not None and not (first_dropped and len(segments) == 1):
            duration, up = last
            if last_segment == "complete":
                data = cls.concatenate([data, cls(up=[duration] if up else [], down=[] if up else [duration])])
            elif last_segment == "censored":
                data = cls.concatenate([data, cls(up_censored=[duration] if up else [], down_censored=[] if up else [duration])])
        return data

    @classmethod
    def from_up_segments(cls, starts, ends, run_start=None, run_end=None, min_gap=0.0, interruptions=None,
                         censor_windows=None, external_hazard=None):
        """
        Extract segment durations from a list of UP segments, e.g. GWOSC timelines.

        UP segments are [start, end); the gaps between them are DOWN segments. The first
        segment is always dropped because it may have started before the observation, and
        the last one is right-censored at run_end.

        Parameters
        ----------
        starts, ends : array_like
            Start and end times of the UP segments, sorted and non-overlapping.
        run_start, run_end : float or None, optional
            Boundaries of the observation. If None, the first start and last end are used.
        min_gap : float, optional
            Gaps shorter than this are bridged (the adjacent UP segments are merged),
            e.g. to ignore short data-quality dropouts. By default 0 (keep all gaps).
        interruptions : array_like of shape (n, 2) or None, optional
            Windows [a, b] of externally scheduled downtime (e.g. maintenance). An UP
            segment ending inside a window was ended by it, so it is right-censored; a DOWN
            segment overlapping a window is dropped, since its length is set by the
            interruption rather than by the DOWN duration distribution.
            A DOWN segment that began before the window is kept as right-censored at the
            start of the window.
        censor_windows : array_like of shape (n, 2) or None, optional
            Windows [a, b] in which an UP segment ending is attributed to another cause
            (a competing risk, e.g. a shock shared with another detector): such UP
            segments are right-censored, while the following DOWN segment is kept.
        external_hazard : callable or None, optional
            Function of time returning the hazard rate (per unit of the input times) of a
            competing external cause of lock loss, e.g. earthquakes; evaluated at the end
            of every complete UP segment.

        Returns
        -------
        data : SegmentData
        """
        starts = np.asarray(starts, dtype=float)
        ends = np.asarray(ends, dtype=float)
        if min_gap > 0 and len(starts) > 1:
            keep_gap = starts[1:] - ends[:-1] >= min_gap
            starts = np.r_[starts[0], starts[1:][keep_gap]]
            ends = np.r_[ends[:-1][keep_gap], ends[-1]]
        if run_start is None:
            run_start = starts[0]
        if run_end is None:
            run_end = ends[-1]

        # All segments from run_start to run_end, as (start, end, is_up)
        seg_start = [run_start] if starts[0] > run_start else []
        seg_end = [starts[0]] if starts[0] > run_start else []
        seg_up = [False] if starts[0] > run_start else []
        for i in range(len(starts)):
            if i > 0:
                seg_start.append(ends[i - 1]); seg_end.append(starts[i]); seg_up.append(False)
            seg_start.append(starts[i]); seg_end.append(ends[i]); seg_up.append(True)
        if ends[-1] < run_end:
            seg_start.append(ends[-1]); seg_end.append(run_end); seg_up.append(False)
        seg_start, seg_end, seg_up = map(np.asarray, (seg_start, seg_end, seg_up))
        durations = seg_end - seg_start

        censored = np.zeros(len(durations), dtype=bool)
        censored[-1] = True
        keep = np.ones(len(durations), dtype=bool)
        keep[0] = False  # left-truncated
        if interruptions is not None and len(interruptions) > 0:
            windows = np.asarray(interruptions, dtype=float).reshape(-1, 2)
            for a, b in windows:
                ended_inside = seg_up & (seg_end >= a) & (seg_end <= b)
                censored |= ended_inside
                overlapping_down = ~seg_up & (seg_start < b) & (seg_end > a)
                # A DOWN segment already running when the interruption began lasted at
                # least until then: keep that part, right-censored
                began_before = overlapping_down & (seg_start < a)
                durations = np.where(began_before, np.minimum(durations, a - seg_start), durations)
                censored |= began_before
                keep &= ~(overlapping_down & ~began_before)

        if censor_windows is not None and len(censor_windows) > 0:
            for a, b in np.asarray(censor_windows, dtype=float).reshape(-1, 2):
                censored |= seg_up & (seg_end >= a) & (seg_end <= b)

        if len(durations) < 2:
            # A single segment spanning the whole run: nothing but a censored, left-truncated duration
            return cls()
        complete, cens = keep & ~censored, keep & censored
        up_ends = seg_end[complete & seg_up]
        return cls(
            up=durations[complete & seg_up], down=durations[complete & ~seg_up],
            up_censored=durations[cens & seg_up], down_censored=durations[cens & ~seg_up],
            up_external_hazard=None if external_hazard is None else np.asarray(external_hazard(up_ends), dtype=float),
        )


def shifted_weibull_logsf(t, scale, shape, t_dead):
    """log of the survival function S(t) = exp(-((t - t_dead)_+ / scale)^shape)."""
    z = np.clip(np.asarray(t, dtype=float) - t_dead, 0.0, None) / scale
    return -z**shape


def shifted_weibull_logpdf(t, scale, shape, t_dead):
    """log of the shifted Weibull density; -inf for t <= t_dead."""
    z = (np.asarray(t, dtype=float) - t_dead) / scale
    out = np.full(z.shape, -np.inf)
    positive = z > 0
    zp = z[positive]
    out[positive] = np.log(shape / scale) + (shape - 1.0) * np.log(zp) - zp**shape
    return out


def discrete_logpmf_from_logsf(logsf, nsteps, dt):
    """
    log P(L = m) = log(S((m-1)dt) - S(m dt)) for segment lengths m >= 1 in steps.

    Parameters
    ----------
    logsf : callable
        log survival function of the continuous duration.
    nsteps : array_like of int
        Segment lengths in steps.
    dt : float
        Time step.
    """
    nsteps = np.asarray(nsteps, dtype=float)
    a = logsf((nsteps - 1.0) * dt)
    b = logsf(nsteps * dt)
    with np.errstate(divide="ignore"):
        return a + np.log(-np.expm1(b - a))


def _durations_to_steps(durations, dt):
    """Durations as whole numbers of steps of length dt (asserting they are multiples of dt)."""
    steps = np.rint(durations / dt)
    assert np.allclose(steps * dt, durations, rtol=1e-6, atol=1e-9 * dt), "durations must be multiples of dt"
    return steps


def segment_log_likelihood(durations, censored_durations, logsf, logpdf, dt=None, external_hazard=None):
    """
    Log-likelihood of independent segment durations of one state.

    With an external, competing cause of segment ends (hazard rate h_ext(t), independent of
    the segment's age), a complete segment of duration d ending at time t contributes
    S(d) (h(d) + h_ext(t)) = f(d) + S(d) h_ext(t), and a censored one S(d) exp(-int h_ext);
    the latter factor does not depend on the duration model and is omitted.

    Parameters
    ----------
    durations : array_like
        Durations of complete segments.
    censored_durations : array_like
        Durations of right-censored segments.
    logsf, logpdf : callable
        log survival function and log density of the duration distribution.
    dt : float or None, optional
        If given, use the discrete distribution of segment lengths in steps of dt.
    external_hazard : array_like or None, optional
        h_ext at the end of each complete segment (continuous likelihood only).

    Returns
    -------
    log_likelihood : float
    """
    if external_hazard is not None and np.any(np.asarray(external_hazard) > 0):
        if dt is not None:
            raise NotImplementedError("external hazards are only supported by the continuous likelihood")
        with np.errstate(divide="ignore"):
            terms = np.logaddexp(logpdf(durations), logsf(durations) + np.log(external_hazard))
        return np.sum(terms) + np.sum(logsf(censored_durations))
    if dt is None:
        return np.sum(logpdf(durations)) + np.sum(logsf(censored_durations))
    steps = _durations_to_steps(np.asarray(durations, dtype=float), dt)
    censored_steps = _durations_to_steps(np.asarray(censored_durations, dtype=float), dt)
    # Censored after m steps means L >= m, i.e. P(L > m-1) = S((m-1) dt)
    return (
        np.sum(discrete_logpmf_from_logsf(logsf, steps, dt))
        + np.sum(logsf((censored_steps - 1.0) * dt))
    )


def independent_segments_log_likelihood(model, params, data, dt=None):
    """
    Exact log-likelihood of a model with independent UP and DOWN segment durations.

    Parameters
    ----------
    model : IndependentUpDownSegments
        A simulator providing duration_distribution(state), e.g. WeibullVLMC or
        WeibullMixtureVLMC. Its params attribute is overwritten.
    params : dict or array_like
        Parameters, keyed (or ordered) as model.param_names.
    data : SegmentData
        Observed segment durations, in the same time unit as the parameters.
    dt : float or None, optional
        Time step for the exact discrete likelihood of the simulator; None for the
        continuous likelihood.

    Returns
    -------
    log_likelihood : float
        -inf for invalid parameters.
    """
    if not isinstance(params, dict):
        params = dict(zip(model.param_names, params))
    model.params = params
    total = 0.0
    for state, complete, censored, h_ext in (
        (_UP, data.up, data.up_censored, data.up_external_hazard),
        (_DOWN, data.down, data.down_censored, None),
    ):
        try:
            dist = model.duration_distribution(state)
        except ValueError:
            return -np.inf
        total += segment_log_likelihood(complete, censored, dist.logsf, dist.logpdf, dt=dt, external_hazard=h_ext)
    return float(total)


def weibull_vlmc_log_likelihood(params, data, dt=None):
    """
    Exact log-likelihood of the WeibullVLMC model.

    Parameters
    ----------
    params : dict or array_like
        Parameters, keyed (or ordered) as WeibullVLMC.param_names.
    data : SegmentData
        Observed segment durations, in the same time unit as the parameters.
    dt : float or None, optional
        Time step of the simulator for the exact discrete likelihood; None for the
        continuous shifted-Weibull likelihood.

    Returns
    -------
    log_likelihood : float
    """
    return independent_segments_log_likelihood(_WEIBULL_VLMC, params, data, dt=dt)


_WEIBULL_VLMC = WeibullVLMC(nmax=1)


def make_bilby_likelihood(data, dt=None, model=None):
    """
    Wrap independent_segments_log_likelihood as a bilby.Likelihood.

    Parameters
    ----------
    data : SegmentData
    dt : float or None, optional
        See independent_segments_log_likelihood.
    model : IndependentUpDownSegments or None, optional
        The model; by default WeibullVLMC.

    Returns
    -------
    likelihood : bilby.Likelihood
    """
    import bilby

    if model is None:
        model = WeibullVLMC(nmax=1)

    class IndependentSegmentsLikelihood(bilby.Likelihood):
        """bilby wrapper of independent_segments_log_likelihood for the given model and data."""
        def __init__(self):
            """Parameters: those of the model."""
            super().__init__(parameters={name: None for name in model.param_names})
            self.data = data
            self.dt = dt
            self.model = model

        def log_likelihood(self):
            """The log-likelihood at the current parameters."""
            return independent_segments_log_likelihood(self.model, dict(self.parameters), self.data, dt=self.dt)

    return IndependentSegmentsLikelihood()
