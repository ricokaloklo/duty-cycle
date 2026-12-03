"""
Networks of detectors (components) subject to external processes (disturbances).

A network simulator holds one single-detector simulator per detector and one per disturbance
(earthquakes, maintenance, planned breaks, scheduled exits, shared outages, conditions, ...), and
simulates them together on a common time grid. Disturbances act on the detectors they cover:
forced lock losses, outages of their own length, scheduled intervals held DOWN, or (conditions)
duration multipliers. The parameter vector of the network concatenates those of its members,
each name suffixed with sep_char and the member's name (e.g. "scale_up^H1").
"""
import numpy as np

from . import _UP, _DOWN, _UNDEF
from .simulate import Simulator
from .simulate_external import GlobalExternalDisturbance, ScheduledDowntime, WeibullCondition, joint_condition_factors

class NetworkSimulator(Simulator):
    """
    Base class of network simulators: the members (components and disturbances) and their
    parameters. Subclasses implement simulate_duty_cycle.
    """
    sep_char: str = '^'

    @staticmethod
    def _get_full_param_name(param_name, component_name, sep_char):
        """Network-level name of a member's parameter, e.g. "scale_up^H1"."""
        return f"{param_name}{sep_char}{component_name}"

    @staticmethod
    def _get_full_param_label(param_label, component_name, sep_char):
        """Network-level LaTeX label of a member's parameter (the member's name as a superscript)."""
        return param_label[:-1] + f"^{{\\rm {component_name}}}" + param_label[-1]

    def register_params(self, simulator_dict):
        """Append the parameters of the given members ({name: simulator}) to the network's."""
        for name, component in simulator_dict.items():
            for param_name, param_label in zip(component.param_names, component.param_labels):
                self.param_names.append(self._get_full_param_name(param_name, name, self.sep_char))
                self.param_labels.append(self._get_full_param_label(param_label, name, self.sep_char))

    def __init__(self, **params):
        """Keyword arguments as for Simulator (nmax, duration, random_seed, truncate_output); members
        are added with initialize_network and initialize_disturbances."""
        super(NetworkSimulator, self).__init__(**params)
        self.param_names = []
        self.param_labels = []
        self.components = {}
        self.components_coords = {}
        self.disturbances = {}
        self.disturbed_components = {}

    def set_rng(self, seed_or_rng=None):
        """Set the random number generator, shared by all components and disturbances."""
        super().set_rng(seed_or_rng)
        for member in list(getattr(self, "components", {}).values()) + list(getattr(self, "disturbances", {}).values()):
            member.rng = self.rng

    def initialize_network(self, components, components_coords=None, sep_char='^'):
        """
        Initialize a network of components for simulation.

        Parameters
        ----------
        components : dict
            A dictionary where keys are component names and values are simulator types.
        components_coords : dict, optional
            A dictionary where keys are component names and values are
            tuples of (latitude, longitude) for each component. Used for computing time delays
            for global disturbances. By default None.
        sep_char : str, optional
            A separator character used in naming components, by default '^'.
        """
        self.components = {name: simulator(nmax=self.nmax, duration=self.duration) for name, simulator in components.items()}
        for component in self.components.values():
            component.rng = self.rng
        self.components_coords = components_coords if components_coords is not None else {}
        self.sep_char = sep_char
        self.register_params(self.components)

    def initialize_disturbances(self, disturbances, disturbed_components):
        """
        Initialize external disturbances affecting the network.

        Parameters
        ----------
        disturbances : dict
            A dictionary where keys are disturbance names and values are disturbance simulator types.
        disturbed_components : dict
            A dictionary where keys are disturbance names and values are lists of component names affected by the disturbance.
        """
        self.disturbances = {name: simulator(nmax=self.nmax, duration=self.duration) for name, simulator in disturbances.items()}
        for disturbance in self.disturbances.values():
            disturbance.rng = self.rng
        self.register_params(self.disturbances)
        # Check if the disturbed components exist in the components
        for disturbance_name, component_names in disturbed_components.items():
            for component_name in component_names:
                if component_name not in self.components:
                    raise ValueError(f"Component '{component_name}' affected by disturbance '{disturbance_name}' is not in the network components.")
        self.disturbed_components = disturbed_components

    def unpack_params(self, simulation_params):
        """
        Unpack simulation parameters for all components and disturbances in the network.

        Parameters
        ----------
        simulation_params : array-like
            An array or list of simulation parameters.

        Returns
        -------
        None
        """
        if type(simulation_params) is list:
            simulation_params = np.array(simulation_params)

        # Loop over components and disturbances to unpack parameters
        for name, component in list(self.components.items()) + list(self.disturbances.items()):
            indices_to_extract = []
            for _, param_name in enumerate(component.param_names):
                full_param_name = self._get_full_param_name(param_name, name, self.sep_char)
                if full_param_name in self.param_names:
                    index = self.param_names.index(full_param_name)
                    indices_to_extract.append(index)
            component.params = component.unpack_params(simulation_params[indices_to_extract])

    def simulate_duty_cycle(self, simulation_params):
        """
        Simulate the duty cycle of the network.
        
        Parameters
        ----------
        simulation_params : dict
            A dictionary of parameters for the simulation.
        
        Returns
        -------
        output : dict
            A dictionary containing the simulation results.
        """
        raise NotImplementedError

class IndependentUpDownSegmentsNetworkSimulator(NetworkSimulator):
    """
    Network of IndependentUpDownSegments detectors coupled only through the disturbances.

    The segment-wise simulation (the default) first draws the disturbances, then each detector's
    segments subject to their forcing (_simulate_component_with_forcing). The step-wise reference
    simulation supports forced losses only (no scheduled intervals, outages of their own length or
    conditions).
    """
    def _simulate_step_for_disturbances(
            self,
            output,
            dt,
            idx,
            idx_lastchange_dict,
            cont_up_time_dict,
            cont_down_time_dict,
    ):
        """Step idx of every disturbance, and the forced losses it sets in the detectors' output."""
        # Simulate each disturbance independently
        for name, disturbance in self.disturbances.items():
            output[name][idx], idx_lastchange_dict[name], cont_up_time_dict[name], cont_down_time_dict[name] = \
                disturbance._simulate_step(
                    output[name],
                    dt,
                    idx,
                    idx_lastchange_dict[name],
                    cont_up_time_dict[name],
                    cont_down_time_dict[name],
                )
        
        # Update the states of the components affected by disturbances
        for disturbance_name, component_names in self.disturbed_components.items():
            if output[disturbance_name][idx] == _DOWN:
                continue # Disturbance is not active at this time step

            # Check if the disturbance is GlobalExternalDisturbance
            if isinstance(self.disturbances[disturbance_name], GlobalExternalDisturbance):
                # Which components the event knocks down, and after how many steps
                time_delay_steps = self.disturbances[disturbance_name].event_effects(
                    {comp_name: (self.components_coords[comp_name]["latitude"], self.components_coords[comp_name]["longitude"]) for comp_name in component_names},
                )
                if any(isinstance(v, tuple) for v in time_delay_steps.values()):
                    raise NotImplementedError("Shared outages are only supported by the segment-wise simulation")
                for component_name in time_delay_steps:
                    # Check for index out-of-bounds error
                    if idx + time_delay_steps[component_name] < self.nmax:
                        output[component_name][idx + time_delay_steps[component_name]] = _DOWN
            # Otherwise, apply disturbance immediately
            else:
                for component_name in component_names:
                    output[component_name][idx] = _DOWN

        return output, idx_lastchange_dict, cont_up_time_dict, cont_down_time_dict

    def _simulate_step_for_components(
            self,
            output,
            dt,
            idx,
            idx_lastchange_dict,
            cont_up_time_dict,
            cont_down_time_dict,
    ):
        """Step idx of every detector: its own step, or the start of an outage forced at this step."""
        # If the current state is _UNDEF, then use the _simulate_step method
        for name, component in self.components.items():
            if output[name][idx] == _UNDEF:
                output[name][idx], idx_lastchange_dict[name], cont_up_time_dict[name], cont_down_time_dict[name] = \
                    component._simulate_step(
                        output[name],
                        dt,
                        idx,
                        idx_lastchange_dict[name],
                        cont_up_time_dict[name],
                        cont_down_time_dict[name],
                    )
            elif output[name][idx] == _DOWN and output[name][idx - 1] == _DOWN:
                # Forced while already DOWN: no effect, the outage goes on as it would have
                output[name][idx], idx_lastchange_dict[name], cont_up_time_dict[name], cont_down_time_dict[name] = \
                    component._simulate_step(
                        output[name],
                        dt,
                        idx,
                        idx_lastchange_dict[name],
                        cont_up_time_dict[name],
                        cont_down_time_dict[name],
                    )
            elif output[name][idx] == _DOWN:
                # Forced down by a disturbance while UP: a new outage starts
                idx_lastchange_dict[name] = idx
                cont_down_time_dict[name] = component.realize_cont_down_timescale()
            else:
                raise ValueError("The current state was set ahead of time unexpectedly.")
            
        return output, idx_lastchange_dict, cont_up_time_dict, cont_down_time_dict

    def _simulate(
            self,
            initial_state_dict,
            idx_lastchange_dict,
            cont_up_time_dict,
            cont_down_time_dict,
    ):
        """Step-wise reference simulation of the network (dicts of per-member initial conditions)."""
        output = {
            name: np.ones(self.nmax, dtype=int)*_UNDEF for name in list(self.components.keys()) + list(self.disturbances.keys())
        }

        for name, component in list(self.components.items()) + list(self.disturbances.items()):
            # Initialize the output of each component with initial_state_dict
            if initial_state_dict[name] is None:
                initial_state_dict[name] = component.default_initial_state
            output[name][0] = initial_state_dict[name]

            # Draw the timescale of the first segment, for models that use one
            if initial_state_dict[name] == _UP:
                if cont_up_time_dict[name] is None:
                    cont_up_time_dict[name] = component.realize_cont_up_timescale()
            elif initial_state_dict[name] == _DOWN:
                if cont_down_time_dict[name] is None:
                    cont_down_time_dict[name] = component.realize_cont_down_timescale()
            else:
                raise ValueError("previous_state must be either _UP or _DOWN for {name}".format(name=name))

        dt = self.dt # Time step

        # NOTE We generate the simulated duty cycle sequentially
        for idx in range(1, self.nmax):
            # Simulate the disturbances first
            output, idx_lastchange_dict, cont_up_time_dict, cont_down_time_dict = \
                self._simulate_step_for_disturbances(
                    output,
                    dt,
                    idx,
                    idx_lastchange_dict,
                    cont_up_time_dict,
                    cont_down_time_dict,
                )
            # Then simulate the components
            output, idx_lastchange_dict, cont_up_time_dict, cont_down_time_dict = \
                self._simulate_step_for_components(
                    output,
                    dt,
                    idx,
                    idx_lastchange_dict,
                    cont_up_time_dict,
                    cont_down_time_dict,
                )

        return output

    def _forced_down_steps(self, disturbance_outputs):
        """
        Steps at which each component is forced DOWN by the disturbances.

        Parameters
        ----------
        disturbance_outputs : dict
            Disturbance name -> state time series (_UP marks a triggered disturbance).

        Returns
        -------
        forced : dict
            Component name -> sorted unique array of steps.
        """
        forced = {name: [] for name in self.components}
        self._event_intervals = {name: [] for name in self.components}
        self._loss_intervals = {name: [] for name in self.components}
        for disturbance_name, series in disturbance_outputs.items():
            component_names = self.disturbed_components.get(disturbance_name, [])
            if len(component_names) == 0:
                continue
            # As in the step-wise simulation, step 0 holds the initial state and never triggers
            event_idxs = np.flatnonzero(series[1:] == _UP) + 1
            disturbance = self.disturbances[disturbance_name]
            if isinstance(disturbance, GlobalExternalDisturbance):
                component_coords = {
                    name: (self.components_coords[name]["latitude"], self.components_coords[name]["longitude"])
                    for name in component_names
                }
                for idx in event_idxs:
                    effects = disturbance.event_effects(component_coords)
                    # Outages of their own length: those of disturbances with extends_outages = False
                    # (earthquakes) only happen to a locked detector, the others (shared outages) also
                    # extend an outage under way (see _simulate_component_with_forcing)
                    store = self._event_intervals if getattr(disturbance, "extends_outages", True) else self._loss_intervals
                    for name, effect in effects.items():
                        if isinstance(effect, (tuple, list)):
                            # Outages of their own length (one tuple, or a list of them): held DOWN, then restart
                            for delay, hold, restart in ([effect] if isinstance(effect, tuple) else effect):
                                if idx + delay < self.nmax:
                                    store[name].append((idx + delay, idx + delay + hold, restart))
                        elif idx + effect < self.nmax:
                            forced[name].append(idx + effect)
            else:
                for name in component_names:
                    forced[name].extend(event_idxs.tolist())
        return {name: np.unique(np.asarray(steps, dtype=np.int64)) for name, steps in forced.items()}

    def _simulate_component_with_forcing(self, component, initial_state, forced_steps, forced_intervals=(),
                                         duration_scales=None, loss_intervals=(), anchored_intervals=(), clocks=None):
        """
        Draw the segments of one component, subject to external forcing.

        While the component is UP, a forced step (e.g. a weak earthquake) ends the lock and
        starts a new DOWN segment, and a forced interval (start, end, restart_state)
        (maintenance, a planned break, a scheduled exit) holds it DOWN over [start, end) and
        then starts a fresh segment in restart_state. While it is DOWN, forcing does not restart
        the outage: a forced step has no effect (the detector is already unlocked), and a forced
        interval only matters if it ends after the outage would, in which case the component
        stays DOWN until the interval's end and then restarts in restart_state. Long outages
        therefore run through maintenance windows, as observed (the fits censor an outage at the
        start of such a window). Intervals that overlap are merged, the latest end winning.

        loss_intervals and anchored_intervals (start, end, restart_state) are outages of their
        own length that start with a lock loss; while the component is UP both act alike: an
        outage of that length, then restart_state. They differ while it is DOWN, following how
        the corresponding outages were measured (by the outage they start):
        - loss_intervals (earthquake outages) have no effect: an earthquake during an outage is
          part of it, and the fitted DOWN durations include such outages at full length;
        - anchored_intervals (shared outages) are counted from the start of the outage under way,
          which ends no earlier than outage start + their length: an outage overlapping an
          episode is part of the episode, whose observed lengths run from the detector's own loss.
        Once started, these outages are extended by forced intervals that outlast them.

        duration_scales, if given, is {"up": array, "down": array} of per-step multipliers
        (from condition processes) applied to segments starting at that step.

        clocks, if given, is {"up": tau, "down": tau}: operational clocks (work_hours) on which
        the durations run, tau[k] being the operational time in steps at the start of step k
        (length nmax + 1, rate 1 beyond). The dead time runs on real time.
        """
        big = np.iinfo(np.int64).max
        steps = np.unique(np.asarray(forced_steps, dtype=np.int64))
        clean = lambda x: sorted((int(a), int(b), int(st)) for a, b, st in x if int(b) > int(a))
        intervals, losses, anchored = clean(forced_intervals), clean(loss_intervals), clean(anchored_intervals)
        if (len(steps) == 0 and not intervals and not losses and not anchored and duration_scales is None
                and clocks is None):
            states, lengths = component.simulate_segment_lengths(initial_state, self.nmax)
            return np.repeat(states, lengths)
        starts = np.array([a for a, _, _ in intervals], dtype=np.int64)
        own = sorted(losses + anchored)  # outages of their own length, when UP
        own_starts = np.array([a for a, _, _ in own], dtype=np.int64)
        anchored_starts = np.array([a for a, _, _ in anchored], dtype=np.int64)

        def merged(k):
            """End and restart state of interval k merged with those starting before its end."""
            hold_end, restart = intervals[k][1], intervals[k][2]
            k += 1
            while k < len(intervals) and intervals[k][0] < hold_end:
                if intervals[k][1] >= hold_end:
                    hold_end, restart = intervals[k][1], intervals[k][2]
                k += 1
            return hold_end, restart, k

        output = np.empty(self.nmax, dtype=int)
        t, state = 0, initial_state
        outage_start = 0
        preset = None  # (end, restart) of an outage of its own length
        while t < self.nmax:
            if preset is not None:
                (end, down_restart), preset = preset, None
            else:
                down_restart = _UP
                scale = 1.0 if duration_scales is None else duration_scales["up" if state == _UP else "down"][t]
                if clocks is not None:
                    end = self._clock_end(component, state, t, scale, clocks["up" if state == _UP else "down"])
                elif duration_scales is None:
                    end = t + int(component.sample_segment_lengths(state, 1)[0])
                else:
                    end = t + int(component.sample_segment_lengths_scaled(state, 1, scale)[0])
            k = int(np.searchsorted(starts, t, side="left"))  # first interval starting at or after t
            if state == _UP:
                i = int(np.searchsorted(steps, t, side="left"))
                f_step = steps[i] if i < len(steps) else big
                f_int = intervals[k][0] if k < len(intervals) else big
                j = int(np.searchsorted(own_starts, t, side="left"))
                f_own = own[j][0] if j < len(own) else big
                f = min(f_step, f_int, f_own)
                if f > end:
                    output[t:min(end, self.nmax)] = _UP
                    t, state, outage_start = end, _DOWN, end
                    continue
                output[t:min(f, self.nmax)] = _UP
                outage_start = f
                if f_int == f:
                    hold_end, restart, _ = merged(k)
                    output[f:min(hold_end, self.nmax)] = _DOWN
                    t, state = hold_end, restart
                elif f_own == f:
                    t, state = f, _DOWN
                    preset = (own[j][1], own[j][2])
                else:
                    t, state = f, _DOWN  # a fresh outage starts at the forced loss
                continue
            # DOWN: intervals that outlast the outage extend it, anchored ones from its start
            hold_end, restart = end, down_restart
            changed = True
            while changed:
                changed = False
                while k < len(intervals) and intervals[k][0] < hold_end:
                    b, st, k = merged(k)
                    if b > hold_end:
                        hold_end, restart, changed = b, st, True
                lo = int(np.searchsorted(anchored_starts, t, side="left"))
                hi = int(np.searchsorted(anchored_starts, hold_end, side="left"))
                for a_, b_, st_ in anchored[lo:hi]:
                    if outage_start + (b_ - a_) > hold_end:
                        hold_end, restart, changed = outage_start + (b_ - a_), st_, True
            output[t:min(hold_end, self.nmax)] = _DOWN
            t, state = hold_end, restart
        return output

    def _clock_end(self, component, state, t, scale, tau):
        """End step of a segment starting at step t whose duration (scaled, dead time on real time)
        runs on the operational clock tau."""
        dead = getattr(component.duration_distribution(state), "t_dead", 0.0)
        x = float(component.sample_durations(state, 1)[0])
        excess = max(x - dead, 0.0) * scale / component.dt  # in operational steps
        start = t + dead / component.dt
        n = len(tau) - 1
        target = (np.interp(start, np.arange(n + 1.0), tau) if start <= n else tau[-1] + start - n) + excess
        end = np.interp(target, tau, np.arange(n + 1.0)) if target <= tau[-1] else n + target - tau[-1]
        return t + int(min(max(np.ceil(end - t - 1e-9), 1), self.nmax + 1))

    def _simulate_segments(self, initial_state_dict):
        """Event-driven equivalent of _simulate: draws whole segments instead of single steps."""
        output = {}
        intervals = {name: [] for name in self.components}
        covering = {}  # component -> [(condition, series)]
        for name, disturbance in self.disturbances.items():
            if isinstance(disturbance, WeibullCondition):
                series = disturbance.simulate_condition()
                output[name] = series
                for component_name in self.disturbed_components.get(name, []):
                    covering.setdefault(component_name, []).append((disturbance, series))
                continue
            if isinstance(disturbance, ScheduledDowntime):
                series = np.full(self.nmax, _DOWN)
                for component_name, windows in disturbance.forced_intervals(self.disturbed_components.get(name, [])).items():
                    intervals[component_name] += windows
                    for a, b, _ in windows:
                        series[a:b] = _UP
                output[name] = series
                continue
            initial_state = initial_state_dict[name]
            if initial_state is None:
                initial_state = disturbance.default_initial_state
            states, lengths = disturbance.simulate_segment_lengths(initial_state, self.nmax)
            output[name] = np.repeat(states, lengths)

        # Each component's scheduled intervals (maintenance, breaks, exits), e.g. to tell its
        # stochastic outages from scheduled ones afterwards
        self._scheduled_intervals = {name: list(v) for name, v in intervals.items()}
        forced = self._forced_down_steps(
            {name: series for name, series in output.items()
             if not isinstance(self.disturbances[name], (ScheduledDowntime, WeibullCondition))}
        )

        scales = {}
        for component_name, conds in covering.items():
            component = self.components[component_name]
            # Forced losses (shocks, earthquakes, shared outages) cut locks independently of the condition
            nforced = (len(forced[component_name]) + len(self._event_intervals[component_name])
                       + len(self._loss_intervals[component_name]))
            dist_up, dist_down = component.duration_distribution(_UP), component.duration_distribution(_DOWN)
            up_scale, down_scale = joint_condition_factors(
                [c for c, _ in conds], [sr for _, sr in conds], dist_up.mean(), dist_down.mean(),
                external_rate=nforced / self.duration,
                dead_up=getattr(dist_up, "t_dead", 0.0), dead_down=getattr(dist_down, "t_dead", 0.0),
            )
            scales[component_name] = {"up": up_scale, "down": down_scale}

        for name, component in self.components.items():
            initial_state = initial_state_dict[name]
            if initial_state is None:
                initial_state = component.default_initial_state
            if initial_state not in (_UP, _DOWN):
                raise ValueError(f"initial state must be either _UP or _DOWN for {name}")
            output[name] = self._simulate_component_with_forcing(
                component, initial_state, forced[name], intervals[name], duration_scales=scales.get(name),
                loss_intervals=self._loss_intervals[name], anchored_intervals=self._event_intervals[name],
                clocks=getattr(self, "clocks", {}).get(name),
            )

        # Keep the same key order as the step-wise simulation
        return {name: output[name] for name in list(self.components) + list(self.disturbances)}

    def simulate_duty_cycle(self, simulation_params, initial_state_dict=None, idx_lastchange_dict=0, cont_up_time_dict=None, cont_down_time_dict=None, method="segment"):
        """
        Simulate the duty cycle of the network, with components having independent up/down segments.

        Parameters
        ----------
        simulation_params : array-like
            An array or list of simulation parameters.
        initial_state_dict : int or dict, optional
            A dictionary containing the initial state for each component, by default None.
        idx_lastchange_dict : int or dict, optional
            A dictionary containing the index of the last change for each component, by default 0.
        cont_up_time_dict : float, None, or dict, optional
            A dictionary containing the continuous up times for each component, by default None.
        cont_down_time_dict : float, None, or dict, optional
            A dictionary containing the continuous down times for each component, by default None.
        method : str, optional
            "segment" (default) draws whole segments, which is much faster; "stepwise" runs the
            original step-by-step reference simulation. Resuming from a non-default
            idx_lastchange_dict or cont_*_time_dict always uses "stepwise".

        Returns
        -------
        output : dict
            A dictionary containing the simulation results.
        """
        self.unpack_params(simulation_params)

        # Each argument is either one value for every member or a dict with one per member
        members = list(self.components) + list(self.disturbances)
        given = {"initial_state_dict": initial_state_dict, "idx_lastchange_dict": idx_lastchange_dict,
                 "cont_up_time_dict": cont_up_time_dict, "cont_down_time_dict": cont_down_time_dict}
        kwargs_dict = {key: {name: (value[name] if isinstance(value, dict) else value) for name in members}
                       for key, value in given.items()}

        assert method in ("segment", "stepwise"), "method must be 'segment' or 'stepwise'"
        resuming = (
            any(v != 0 for v in kwargs_dict['idx_lastchange_dict'].values())
            or any(v is not None for v in kwargs_dict['cont_up_time_dict'].values())
            or any(v is not None for v in kwargs_dict['cont_down_time_dict'].values())
        )
        if method == "segment" and not resuming:
            return self._simulate_segments(kwargs_dict['initial_state_dict'])
        if any(isinstance(d, (ScheduledDowntime, WeibullCondition)) for d in self.disturbances.values()):
            raise NotImplementedError("Scheduled downtime and condition processes are only supported by the segment-wise simulation")
        return self._simulate(**kwargs_dict)
