"""
Single-detector simulators of UP/DOWN state time series.

A simulator covers nmax time steps of length dt = duration / nmax (in whatever time unit its
parameters use; the generator works in days). Segments of UP and DOWN states alternate, and their
lengths are drawn independently (IndependentUpDownSegments): either step by step from the
per-step transition probabilities (the reference implementation) or, much faster and from the same
distribution, as whole segments.

- MemorylessMarkovChain: constant per-step transition probabilities (geometric lengths);
- WeibullVLMC: shifted Weibull durations per state;
- WeibullMixtureVLMC: mixtures of shifted Weibull durations per state, optionally with a fitted
  tail for the rare longest segments (the model of the shipped templates).
"""
import numpy as np

from . import _UP, _DOWN, _UNDEF
from .durations import ShiftedWeibullMixture
from .utils import (
    find_contiguous_up_and_down_segments,
    convert_start_end_indices_to_duration,
)

def _durations_to_lengths(durations, dt, nmax):
    """Segment lengths in steps, L = max(1, ceil(X/dt)), capped at nmax+1 to avoid overflow."""
    steps = np.ceil(np.minimum(np.asarray(durations) / dt, nmax + 1))
    return np.maximum(steps, 1).astype(np.int64)

def _sample_below(dist, upper, size, rng, max_rounds=100):
    """Draw from dist conditioned on X <= upper (rejection sampling)."""
    out = np.empty(0)
    for _ in range(max_rounds):
        x = dist.sample(max(2 * size, 16), rng)
        out = np.r_[out, x[x <= upper]]
        if len(out) >= size:
            return out[:size]
    raise RuntimeError("could not sample below the tail threshold; is the threshold too low?")

class Simulator:
    """
    Base class of the simulators: time grid, random number generator and parameters.

    Subclasses set param_names and param_labels (one name and LaTeX label per parameter, in
    the order of the parameter vectors they take) and implement simulate_duty_cycle.
    """
    param_names = []
    param_labels = []
    truncate_output: bool = True
    default_initial_state: int = _UP

    def __init__(self, nmax, random_seed=None, truncate_output=None, duration=1.0):
        """
        Parameters
        ----------
        nmax : int
            The maximum number of time steps to simulate.
        random_seed : int, np.random.Generator or None, optional
            Seed (or generator) for this simulator's random number generator.
            If None, the generator is seeded from fresh OS entropy.
        truncate_output : bool, optional
            Whether to truncate the output to the last UP/DOWN state change.
        duration : float, optional
            The total duration covered by the nmax time steps, in whatever time unit the
            parameters are expressed in. By default 1.0, i.e. parameters are in units of
            the total duration T and dt = 1/nmax.
        """
        assert type(nmax) is int and nmax > 0, "nmax must be a positive integer"
        assert duration > 0, "duration must be positive"
        self.nmax = nmax
        self.dt = duration/nmax
        self.params = None
        if truncate_output is not None:
            # Override truncate_output only if provided
            self.truncate_output = truncate_output

        self.set_rng(random_seed)

    @property
    def duration(self):
        """Total duration covered by the nmax time steps (nmax * dt)."""
        return self.dt * self.nmax

    @property
    def rng(self):
        """The np.random.Generator this simulator draws from."""
        # Objects pickled before the generator was introduced do not have _rng
        if getattr(self, "_rng", None) is None:
            self._rng = np.random.default_rng()
        return self._rng

    @rng.setter
    def rng(self, value):
        """Set the generator (see set_rng to seed one)."""
        self._rng = value

    def set_rng(self, seed_or_rng=None):
        """
        Set the random number generator.

        Use this in every worker process when simulating in parallel: a forked worker
        otherwise inherits an exact copy of the parent's generator state.

        Parameters
        ----------
        seed_or_rng : int, np.random.SeedSequence, np.random.Generator or None
        """
        if isinstance(seed_or_rng, np.random.Generator):
            self.rng = seed_or_rng
        else:
            self.rng = np.random.default_rng(seed_or_rng)

    def unpack_params(self, simulation_params):
        """
        Unpack the simulation parameters into a dictionary.

        Parameters
        ----------
        simulation_params : array-like
            The parameters of the duty cycle model.

        Returns
        -------
        params_dict : dict
            A dictionary mapping parameter names to their values.
        """
        return dict(zip(self.param_names, simulation_params))

    def simulate_duty_cycle(self, simulation_params):
        """
        Simulate the state time series of a detector.

        Parameters
        ----------
        simulation_params : array-like
            The parameters of the duty cycle model.

        Returns
        -------
        output : array-like
            The simulated state time series.
        """
        raise NotImplementedError

    def simulate_state_time_series(self, *args, **kwargs):
        """Alias of simulate_duty_cycle."""
        return self.simulate_duty_cycle(*args, **kwargs)

    def simulate_cont_up_down_times(self, simulation_params, nsample=1000):
        """
        Simulate the contiguous up and down times of a detector.

        Parameters
        ----------
        simulation_params : array-like
            The parameters of the duty cycle model.
        nsample : int, optional
            The minimum number of samples to simulate.

        Returns
        -------
        cont_up_times : array-like
            The simulated contiguous up times.
        cont_down_times : array-like
            The simulated contiguous down times.
        """
        cont_up_times = []
        cont_down_times = []

        while len(cont_up_times) < nsample or len(cont_down_times) < nsample:
            simulated_bit_ts = self.simulate_state_time_series(simulation_params)
            cont_up_time_idxs, cont_down_time_idxs = find_contiguous_up_and_down_segments(simulated_bit_ts)

            cont_up_times += [convert_start_end_indices_to_duration(*idxs, dt=self.dt) for idxs in cont_up_time_idxs]
            cont_down_times += [convert_start_end_indices_to_duration(*idxs, dt=self.dt) for idxs in cont_down_time_idxs]

        return cont_up_times, cont_down_times

class IndependentUpDownSegments(Simulator):
    """
    Alternating UP/DOWN segments whose lengths are drawn independently.

    Subclasses define the per-step transition probabilities (transition_prob_utd and
    transition_prob_dtu, used by the step-wise simulation) and, equivalently, the
    distribution of segment lengths in steps (sample_segment_lengths, used by the
    much faster segment-wise simulation). A segment started at step i has length L
    when the state first changes at step i+L.

    Subclasses implement transition_prob_utd and transition_prob_dtu (the probability of leaving
    the UP or DOWN state at step idx, for a segment that started at idx_lastchange),
    sample_segment_lengths, and _check_params (validation of self.params before a simulation).
    """
    def realize_cont_up_timescale(self):
        """Per-segment timescale drawn when an UP segment starts, for models that need one (none
        of the models here: NaN)."""
        return np.nan

    def realize_cont_down_timescale(self):
        """Per-segment timescale drawn when a DOWN segment starts, for models that need one (none
        of the models here: NaN)."""
        return np.nan

    def _check_params(self):
        """Validate self.params before a simulation (raise on invalid values)."""

    def simulate_duty_cycle(self, simulation_params, initial_state=None, idx_lastchange=0, cont_up_time=None,
                            cont_down_time=None, method="segment"):
        """
        Simulate the state time series of one detector.

        Parameters
        ----------
        simulation_params : array-like
            Parameter values in the order of param_names.
        initial_state : int or None, optional
            _UP or _DOWN at step 0; by default default_initial_state.
        idx_lastchange : int, optional
            First step of the segment under way at step 0 (0 or negative), to resume a
            simulation; resuming always runs step by step.
        cont_up_time, cont_down_time : float or None, optional
            Timescale of the segment under way, for models that draw one per segment.
        method : str, optional
            "segment" (default) draws whole segments; "stepwise" runs the step-by-step
            reference simulation.

        Returns
        -------
        output : np.ndarray of int
            State per step (truncated to the last change if truncate_output).
        """
        if initial_state is None:
            initial_state = self.default_initial_state
        self.params = self.unpack_params(simulation_params)
        self._check_params()
        return self._dispatch_simulation(method, initial_state, idx_lastchange, cont_up_time, cont_down_time)

    def sample_segment_lengths(self, state, size):
        """
        Draw lengths, in number of time steps, of segments in the given state.

        Parameters
        ----------
        state : int
            _UP or _DOWN.
        size : int
            Number of lengths to draw.

        Returns
        -------
        lengths : np.ndarray of int
            Lengths, all >= 1.
        """
        raise NotImplementedError

    def _simulate_step(
        self,
        output,
        dt,
        idx,
        idx_lastchange,
        cont_up_time,
        cont_down_time,
    ):
        """
        State at step idx given the state at idx - 1 (one step of the step-wise simulation).

        Returns
        -------
        state, idx_lastchange, cont_up_time, cont_down_time
            The new state and the updated bookkeeping of the segment under way.
        """
        _state = _UNDEF
        # Draw a random number ~U(0,1)
        u = self.rng.random()
        if output[idx-1] == _UP:
            # In the previous time step, the detector was UP

            # Compute p_cont_up
            # NOTE idx_lastchange is the first index of the current segment
            if cont_up_time < 0:
                p_cont_up = 0
            else:
                p_cont_up = 1 - self.transition_prob_utd(idx, idx_lastchange, dt, cont_up_time)
            if u < p_cont_up:
                # In this time step, the detector remains UP
                _state = _UP
            else:
                # In this time step, the detector is no longer UP
                _state = _DOWN
                idx_lastchange = idx # This is the first index that the detector is DOWN
                cont_down_time = self.realize_cont_down_timescale()
        else:
            # In the previous time step, the detector is DOWN

            # Compute p_cont_down
            # NOTE idx_lastchange is the first index of the current segment
            if cont_down_time < 0:
                p_cont_down = 0
            else:
                p_cont_down = 1 - self.transition_prob_dtu(idx, idx_lastchange, dt, cont_down_time)
            if u < p_cont_down:
                # In this time step, the detector remains DOWN
                _state = _DOWN
            else:
                # In this time step, the detector is no longer DOWN
                _state = _UP
                idx_lastchange = idx
                cont_up_time = self.realize_cont_up_timescale()

        return _state, idx_lastchange, cont_up_time, cont_down_time

    def sample_segment_lengths_scaled(self, state, size, scale):
        """
        Draw segment lengths whose durations are multiplied by scale (e.g. by a condition process).

        Models with a continuous duration distribution scale the durations before discretizing,
        leaving their dead time (e.g. the shortest possible relock) unscaled; others scale the
        lengths in steps.
        """
        if scale == 1.0:
            return self.sample_segment_lengths(state, size)
        if hasattr(self, "sample_durations"):
            dead = getattr(self.duration_distribution(state), "t_dead", 0.0) if hasattr(self, "duration_distribution") else 0.0
            durations = self.sample_durations(state, size)
            return _durations_to_lengths(dead + (durations - dead) * scale, self.dt, self.nmax)
        lengths = self.sample_segment_lengths(state, size)
        return np.maximum(np.round(lengths * scale), 1).astype(np.int64)

    def _truncate(self, output):
        """Output cut at the last state change if truncate_output, else unchanged."""
        if self.truncate_output:
            # Truncate the output to the last UP/DN state change
            last_change_idx = np.where(np.diff(output) != 0)[0]
            if len(last_change_idx) > 0:
                last_change_idx = last_change_idx[-1] + 1
                output = output[:last_change_idx]
        return output

    def _simulate(
            self,
            initial_state=None,
            idx_lastchange=0,
            cont_up_time=None,
            cont_down_time=None
        ):
        """
        Simulate the up and down segments of the duty cycle step by step.

        This is the reference implementation; _simulate_segments draws from the same
        distribution much faster.

        Parameters
        ----------
        initial_state : int, optional
            The initial state of the detector. Either _UP or _DOWN.
        idx_lastchange : int, optional
            The first index of the segment the detector is in at index 0 (0 or negative).
        cont_up_time : float or None, optional
            The contiguous up time to use. If None, a new contiguous up time is drawn.
        cont_down_time : float or None, optional
            The contiguous down time to use. If None, a new contiguous down time is drawn.

        Returns
        -------
        output : array-like
            The simulated duty cycle.
        """
        if initial_state is None:
            initial_state = self.default_initial_state

        output = np.ones(self.nmax, dtype=int)*_UNDEF
        output[0] = initial_state

        if initial_state == _UP:
            if cont_up_time is None:
                cont_up_time = self.realize_cont_up_timescale()
        elif initial_state == _DOWN:
            if cont_down_time is None:
                cont_down_time = self.realize_cont_down_timescale()
        else:
            raise ValueError("previous_state must be either _UP or _DOWN")

        dt = self.dt # Time step

        # NOTE We generate the simulated duty cycle sequentially
        for idx in range(1, self.nmax):
            output[idx], idx_lastchange, cont_up_time, cont_down_time = self._simulate_step(
                output,
                dt,
                idx,
                idx_lastchange,
                cont_up_time,
                cont_down_time,
            )

        return self._truncate(output)

    def simulate_segment_lengths(self, initial_state, nsteps):
        """
        Draw alternating segments until they cover nsteps time steps.

        Parameters
        ----------
        initial_state : int
            State of the first segment, which starts fresh at step 0.
        nsteps : int
            Number of time steps to cover.

        Returns
        -------
        states : np.ndarray of int
            State of each segment.
        lengths : np.ndarray of int
            Length of each segment in steps; the last one is cut so that sum(lengths) == nsteps.
        """
        other_state = _DOWN if initial_state == _UP else _UP
        first, second = [], []
        total = 0
        npair = 8
        while total < nsteps:
            # Extend (never redraw) so that the result is not conditioned on the batch size
            a = self.sample_segment_lengths(initial_state, npair)
            b = self.sample_segment_lengths(other_state, npair)
            first.append(a)
            second.append(b)
            total += a.sum() + b.sum()
            npair *= 2
        first = np.concatenate(first)
        second = np.concatenate(second)
        lengths = np.empty(2*len(first), dtype=np.int64)
        lengths[0::2] = first
        lengths[1::2] = second
        states = np.empty(len(lengths), dtype=int)
        states[0::2] = initial_state
        states[1::2] = other_state

        ends = np.cumsum(lengths)
        nseg = np.searchsorted(ends, nsteps) + 1  # Number of segments needed to reach nsteps
        lengths = lengths[:nseg]
        states = states[:nseg]
        lengths[-1] -= ends[nseg-1] - nsteps
        return states, lengths

    def _simulate_segments(self, initial_state=None):
        """Simulate the duty cycle by drawing whole segments. See _simulate for the step-wise version."""
        if initial_state is None:
            initial_state = self.default_initial_state
        if initial_state not in (_UP, _DOWN):
            raise ValueError("initial_state must be either _UP or _DOWN")
        states, lengths = self.simulate_segment_lengths(initial_state, self.nmax)
        output = np.repeat(states, lengths)
        return self._truncate(output)

    def _dispatch_simulation(self, method, initial_state, idx_lastchange, cont_up_time, cont_down_time):
        """Run the segment-wise simulation, or the step-wise one for method="stepwise" or a resumed segment."""
        assert method in ("segment", "stepwise"), "method must be 'segment' or 'stepwise'"
        resuming = idx_lastchange != 0 or cont_up_time is not None or cont_down_time is not None
        if method == "segment" and not resuming:
            return self._simulate_segments(initial_state=initial_state)
        return self._simulate(
            initial_state=initial_state,
            idx_lastchange=idx_lastchange,
            cont_up_time=cont_up_time,
            cont_down_time=cont_down_time,
        )

class MemorylessMarkovChain(IndependentUpDownSegments):
    """
    Memoryless Markov chain simulation for duty cycles.

    The model is defined by two parameters:

    - p_utd: probability of transitioning from UP to DOWN in each time step;
    - p_dtu: probability of transitioning from DOWN to UP in each time step.

    The transitions are memoryless: the probability of transitioning does not depend on how long
    the system has been in the current state, so segment lengths are geometric.
    """
    param_names = [
        "p_utd",
        "p_dtu",
    ]
    param_labels = [
        r"$p_{\rm up\;to\;down}$",
        r"$p_{\rm down\;to\;up}$",
    ]

    def transition_prob_utd(self, idx, idx_lastchange, dt, cont_up_time):
        """Probability of leaving UP in a step: p_utd."""
        return self.params["p_utd"]

    def transition_prob_dtu(self, idx, idx_lastchange, dt, cont_down_time):
        """Probability of leaving DOWN in a step: p_dtu."""
        return self.params["p_dtu"]

    def sample_segment_lengths(self, state, size):
        """Geometric segment lengths on {1, 2, ...} (constant per-step hazard)."""
        if state == _UP:
            p = self.transition_prob_utd(None, None, self.dt, None)
        else:
            p = self.transition_prob_dtu(None, None, self.dt, None)
        if p <= 0:
            return np.full(size, self.nmax + 1, dtype=np.int64)
        return self.rng.geometric(min(p, 1.0), size=size).astype(np.int64)

class WeibullVLMC(IndependentUpDownSegments):
    """
    Variable-length Markov chain whose UP and DOWN durations follow shifted Weibull distributions.

    The model is defined by six parameters:

    - scale_up: Scale parameter for the Weibull distribution of contiguous up times.
    - shape_up: Shape parameter for the Weibull distribution of contiguous up times.
    - initial_deadtime_up: Initial dead time after transitioning to UP state during which no further transitions can occur.
    - scale_down: Scale parameter for the Weibull distribution of contiguous down times.
    - shape_down: Shape parameter for the Weibull distribution of contiguous down times.
    - initial_deadtime_down: Initial dead time after transitioning to DOWN state during which no further transitions can occur.

    The transitions depend on the time since the last state change, with probabilities defined by the discrete Weibull distribution.
    When shape=1, the distribution reduces to the exponential distribution, corresponding to a memoryless process.

    Segment lengths L (in steps) satisfy P(L > m) = S(m*dt), where
    S(t) = exp(-((t - t_dead)_+ / scale)^shape) is the survival function of a Weibull
    distribution shifted by the dead time. Equivalently L = max(1, ceil(X/dt)) with X
    drawn from that shifted Weibull distribution.
    """
    param_names = [
        "scale_up",
        "shape_up",
        "initial_deadtime_up",
        "scale_down",
        "shape_down",
        "initial_deadtime_down",
    ]
    param_labels = [
        r"$\lambda_{\rm up}$",
        r"$k_{\rm up}$",
        r"$t_{\rm dead,up}$",
        r"$\lambda_{\rm down}$",
        r"$k_{\rm down}$",
        r"$t_{\rm dead,down}$",
    ]

    def transition_prob_utd(self, idx, idx_lastchange, dt, cont_up_time):
        """Probability of leaving UP at step idx: the discrete Weibull hazard of the segment's age."""
        n = idx - idx_lastchange
        t_dead = self.params["initial_deadtime_up"]
        lam = self.params["scale_up"]
        k = self.params["shape_up"]
        a = max(n*dt - t_dead, 0.0) / lam
        b = max((n-1)*dt - t_dead, 0.0) / lam
        return 1 - np.exp(-a**k + b**k)

    def transition_prob_dtu(self, idx, idx_lastchange, dt, cont_down_time):
        """Probability of leaving DOWN at step idx: the discrete Weibull hazard of the segment's age."""
        n = idx - idx_lastchange
        t_dead = self.params["initial_deadtime_down"]
        lam = self.params["scale_down"]
        k = self.params["shape_down"]
        a = max(n*dt - t_dead, 0.0) / lam
        b = max((n-1)*dt - t_dead, 0.0) / lam
        return 1 - np.exp(-a**k + b**k)

    def duration_distribution(self, state):
        """The continuous distribution of segment durations in the given state."""
        suffix = "up" if state == _UP else "down"
        return ShiftedWeibullMixture(
            [1.0],
            [self.params[f"scale_{suffix}"]],
            [self.params[f"shape_{suffix}"]],
            self.params[f"initial_deadtime_{suffix}"],
        )

    def sample_durations(self, state, size):
        """Draw continuous durations (in the simulation time unit) of segments in the given state."""
        return self.duration_distribution(state).sample(size, self.rng)

    def sample_segment_lengths(self, state, size):
        """Draw segment lengths in steps, L = max(1, ceil(X / dt))."""
        return _durations_to_lengths(self.sample_durations(state, size), self.dt, self.nmax)

    def _check_params(self):
        """Positive scales and shapes, non-negative dead times."""
        assert self.params["scale_up"] > 0, "scale_up must be positive"
        assert self.params["shape_up"] > 0, "shape_up must be positive"
        assert self.params["initial_deadtime_up"] >= 0, "initial_deadtime_up must be non-negative"
        assert self.params["scale_down"] > 0, "scale_down must be positive"
        assert self.params["shape_down"] > 0, "shape_down must be positive"
        assert self.params["initial_deadtime_down"] >= 0, "initial_deadtime_down must be non-negative"

class WeibullMixtureVLMC(IndependentUpDownSegments):
    """
    Like WeibullVLMC, but each state's durations follow a mixture of Weibull distributions.

    Real lock and downtime durations mix very different populations (e.g. seconds-long
    data dropouts, hour-long relocks and multi-day outages), which a single Weibull
    distribution cannot describe. With K components for a state, its parameters are

    - scale_<state>: scale of the first (shortest) component;
    - scale_ratio_<state>_<i> (i = 2..K): scale of component i over that of component i-1,
      which must be >= 1 to order the components and avoid label switching;
    - shape_<state>_<i> (i = 1..K): Weibull shapes;
    - weight_frac_<state>_<i> (i = 1..K-1): stick-breaking fractions, so that
      w_1 = f_1, w_2 = (1 - f_1) f_2, ..., w_K = prod_i (1 - f_i);
    - initial_deadtime_<state>: dead time shared by all components.

    Use functools.partial(WeibullMixtureVLMC, ncomponents_up=..., ncomponents_down=...) to
    pass it as a component of a NetworkSimulator.

    Optionally, the rare longest segments can come from a fitted tail instead of the mixture:
    tails={"down": {"threshold": u, "probability": p, "excess_genpareto": {"shape": xi,
    "scale": s}}} draws a DOWN duration u + (generalized Pareto excess) with probability p, and
    otherwise from the mixture conditioned on being <= u. Durations (u, s) are in the simulation
    time unit. Tails only affect the segment-wise simulation, not the transition probabilities.
    """
    def __init__(self, nmax, ncomponents_up=2, ncomponents_down=2, tails=None, **kwargs):
        """
        Parameters
        ----------
        nmax : int
            Number of time steps.
        ncomponents_up, ncomponents_down : int, optional
            Number of Weibull components of the UP and DOWN durations.
        tails : dict or None, optional
            Fitted tails, see the class docstring.
        **kwargs
            Passed to Simulator (random_seed, truncate_output, duration).
        """
        super().__init__(nmax, **kwargs)
        self.tails = dict(tails) if tails is not None else {}
        for state, tail in self.tails.items():
            assert state in ("up", "down"), "tails keys must be 'up' or 'down'"
            if "values" in tail:
                raise ValueError("tails: observed values are no longer resampled; give a fitted 'excess_genpareto'")
            assert tail["excess_genpareto"]["scale"] > 0, "tail scale must be positive"
            assert 0 <= tail["probability"] < 1, "tail probability must be in [0, 1)"
        self.ncomponents = {"up": int(ncomponents_up), "down": int(ncomponents_down)}
        assert min(self.ncomponents.values()) >= 1, "need at least one component per state"
        self.param_names, self.param_labels = [], []
        for state in ("up", "down"):
            names, labels = self._state_param_names(state, self.ncomponents[state])
            self.param_names += names
            self.param_labels += labels

    @staticmethod
    def _state_param_names(state, ncomp):
        """Parameter names and LaTeX labels of one state with ncomp components."""
        names = [f"scale_{state}", f"shape_{state}_1"]
        labels = [rf"$\lambda_{{\rm {state},1}}$", rf"$k_{{\rm {state},1}}$"]
        for i in range(2, ncomp + 1):
            names += [f"scale_ratio_{state}_{i}", f"shape_{state}_{i}", f"weight_frac_{state}_{i-1}"]
            labels += [
                rf"$\lambda_{{\rm {state},{i}}}/\lambda_{{\rm {state},{i-1}}}$",
                rf"$k_{{\rm {state},{i}}}$",
                rf"$f_{{\rm {state},{i-1}}}$",
            ]
        names.append(f"initial_deadtime_{state}")
        labels.append(rf"$t_{{\rm dead,{state}}}$")
        return names, labels

    def duration_distribution(self, state):
        """The continuous distribution of segment durations in the given state."""
        s = "up" if state == _UP else "down"
        p = self.params
        ncomp = self.ncomponents[s]
        ratios = [1.0] + [p[f"scale_ratio_{s}_{i}"] for i in range(2, ncomp + 1)]
        if any(r < 1 for r in ratios):
            raise ValueError("scale ratios must be >= 1")
        scales = p[f"scale_{s}"] * np.cumprod(ratios)
        shapes = [p[f"shape_{s}_{i}"] for i in range(1, ncomp + 1)]
        fracs = np.array([p[f"weight_frac_{s}_{i}"] for i in range(1, ncomp)], dtype=float)
        if np.any(fracs < 0) or np.any(fracs > 1):
            raise ValueError("weight fractions must lie in [0, 1]")
        remaining = np.r_[1.0, np.cumprod(1.0 - fracs)]
        weights = remaining * np.r_[fracs, 1.0]
        return ShiftedWeibullMixture(weights, scales, shapes, p[f"initial_deadtime_{s}"])

    def sample_durations(self, state, size):
        """Draw continuous durations, from the fitted tail with its probability if one is set for this state."""
        dist = self.duration_distribution(state)
        tail = self.tails.get("up" if state == _UP else "down")
        if tail is None:
            return dist.sample(size, self.rng)
        u = tail["threshold"]
        in_tail = self.rng.random(size) < tail["probability"]
        out = np.empty(size)
        g = tail["excess_genpareto"]
        v = self.rng.random(in_tail.sum())
        xi, sc = g["shape"], g["scale"]
        out[in_tail] = u + (sc * np.expm1(-xi * np.log1p(-v)) / xi if abs(xi) > 1e-9 else -sc * np.log1p(-v))
        # The body: the mixture conditioned on <= u (rejection sampling)
        nbody = size - in_tail.sum()
        if nbody > 0:
            out[~in_tail] = _sample_below(dist, u, nbody, self.rng)
        return out

    def sample_segment_lengths(self, state, size):
        """Draw segment lengths in steps, L = max(1, ceil(X / dt))."""
        return _durations_to_lengths(self.sample_durations(state, size), self.dt, self.nmax)

    def _hazard(self, state, n, dt):
        """Probability that a segment of the given state ends in its n-th step, given it lasted n - 1."""
        dist = self.duration_distribution(state)
        a, b = dist.logsf((n - 1) * dt), dist.logsf(n * dt)
        return -np.expm1(b - a) if np.isfinite(a) else 1.0

    def transition_prob_utd(self, idx, idx_lastchange, dt, cont_up_time):
        """Probability of leaving UP at step idx (the hazard of the mixture; tails not included)."""
        return self._hazard(_UP, idx - idx_lastchange, dt)

    def transition_prob_dtu(self, idx, idx_lastchange, dt, cont_down_time):
        """Probability of leaving DOWN at step idx (the hazard of the mixture; tails not included)."""
        return self._hazard(_DOWN, idx - idx_lastchange, dt)

    def _check_params(self):
        """Valid mixtures in both states (ordered scales, weight fractions in [0, 1])."""
        self.duration_distribution(_UP)
        self.duration_distribution(_DOWN)
