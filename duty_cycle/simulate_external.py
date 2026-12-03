"""
External processes that act on the detectors of a network (the disturbances).

- Random events as Poisson processes (PoissonProcessExternalDisturbance): earthquakes from a
  catalog (TeleseismicActivity, MagnitudeDependentTeleseismicActivity), shocks shared by several
  detectors (CommonCauseDisturbance) and storm episodes keeping two detectors down together
  (SharedOutages). Their event_effects decide which detectors an event takes down, when, and for
  how long.
- Downtime at known times (ScheduledDowntime): planned breaks (PlannedBreaks), weekly maintenance
  (ScheduledMaintenance) and periodic gaps (PeriodicDowntime), held DOWN over their intervals.
- Slow good/bad stretches (WeibullCondition) that rescale the durations of the detectors they
  cover, with their normalization (normalize_condition_factors, joint_condition_factors).

The rates and distributions of the shipped processes are fitted to O1-O4b (see the
documentation's model page); nothing is resampled from observed events.
"""
import json
import pathlib

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth

from . import _UP, _DOWN
from .simulate import MemorylessMarkovChain, Simulator, WeibullVLMC
from .utils import load_earthquake_catalog, read_json

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"


class LocalExternalDisturbance:
    """Marker class of disturbances that act on each detector without a travel time."""


class GlobalExternalDisturbance:
    """Marker class of disturbances whose events reach detectors at different times or with
    different effects (decided by event_effects from the detectors' coordinates)."""


class PoissonProcessExternalDisturbance(MemorylessMarkovChain):
    """
    If an external disturbance is a Poisson process, then
    it can be modeled as a memoryless Markov chain of Bernoulli trials.

    When the state is _UP, it means that the disturbance has been triggered,
    while _DOWN means no disturbance.
    
    Therefore, the transition probability from _DOWN to _UP
    = rate * dt, where rate is the rate of the Poisson process per unit time
    (per T when duration=1, so that rate * dt = rate / nmax),
    and dt is the time step of the simulation.

    The transition probability from _UP to _DOWN = 1, since we assume
    that the disturbance only lasts for one time step.
    """
    param_names = ["rate"]
    param_labels = [r"$r$"]
    truncate_output: bool = False
    default_initial_state: int = _DOWN

    def transition_prob_utd(self, idx, idx_lastchange, dt, cont_up_time):
        """An event lasts one step: probability 1 of returning to no event."""
        return 1.0

    def transition_prob_dtu(self, idx, idx_lastchange, dt, cont_down_time):
        """Probability of an event in a step: rate * dt."""
        return self.params["rate"] * self.dt

class TeleseismicActivity(PoissonProcessExternalDisturbance, GlobalExternalDisturbance):
    """
    Earthquakes drawn from a catalog, each knocking every covered detector down when the surface
    waves arrive (traveling at wave_speed_km_per_dt). MagnitudeDependentTeleseismicActivity is
    the fitted model; this one is the simplest version.
    """
    wave_speed_km_per_dt = np.nan

    def __init__(self, **kwargs):
        """
        Parameters
        ----------
        catalog_path : str or None, optional
            USGS CSV catalog (columns time, latitude, longitude, mag); by default the bundled
            2025 M>=5 catalog.
        **kwargs
            Passed to the Poisson-process simulator (nmax, duration, random_seed, ...).
        """
        if "catalog_path" in kwargs:
            catalog_path = kwargs.pop("catalog_path")
        else:
            catalog_path = None
        super().__init__(**kwargs)

        # Load the earthquake catalog
        if catalog_path is None:
            self.earthquake_catalog = load_earthquake_catalog()
        else:
            self.earthquake_catalog = pd.read_csv(catalog_path)
        self._cache_origin_coords()

    def _cache_origin_coords(self):
        """Keep the catalog's coordinates and magnitudes as arrays for fast sampling."""
        self._origin_lats = self.earthquake_catalog["latitude"].to_numpy()
        self._origin_lons = self.earthquake_catalog["longitude"].to_numpy()
        self._origin_mags = self.earthquake_catalog["mag"].to_numpy() if "mag" in self.earthquake_catalog else None

    def sample_event(self):
        """
        Draw one catalog event (origin and, if available, magnitude) uniformly at random.

        Returns
        -------
        event : dict
            Keys "latitude", "longitude" and "mag" (NaN if the catalog has no magnitudes).
        """
        if getattr(self, "_origin_lats", None) is None:
            self._cache_origin_coords()
        i = self.rng.integers(len(self._origin_lats))
        mag = self._origin_mags[i] if self._origin_mags is not None else np.nan
        return {"latitude": self._origin_lats[i], "longitude": self._origin_lons[i], "mag": mag}

    def event_effects(self, components_coords):
        """
        Draw one disturbance event and decide which components it knocks down, and when.

        Every component is knocked down when the surface wave arrives.

        Parameters
        ----------
        components_coords : dict
            Component name -> (latitude, longitude).

        Returns
        -------
        delays : dict
            Component name -> delay in steps, for the components knocked down.
        """
        event = self.sample_event()
        return self.compute_time_delay_steps((event["latitude"], event["longitude"]), components_coords)

    def sample_origin_coords_from_file(self):
        """
        Draw a random sample of origin coordinates of teleseismic disturbances
        from a pandas DataFrame containing historical earthquake data.

        Parameters
        ----------
        None

        Returns
        -------
        origin : dict
            A sample with keys "latitude" and "longitude".
        """
        if getattr(self, "_origin_lats", None) is None:
            self._cache_origin_coords()
        i = self.rng.integers(len(self._origin_lats))
        return {"latitude": self._origin_lats[i], "longitude": self._origin_lons[i]}

    def compute_time_delay_steps(self, origin_coords, components_coords, speed=None):
        """
        Compute the time delay in number of steps for each component
        based on their geographical coordinates.

        We assume that the seismic wave is a surface wave propagating
        at a constant speed.

        Parameters
        ----------
        origin_coords : tuple
            A tuple of (latitude, longitude) for the origin of the disturbance.
        components_coords : dict
            A dictionary where keys are component names and values are
            tuples of (latitude, longitude) for each component.
        speed : float or None, optional
            The speed of the seismic wave in km per unit time (the unit of
            duration, e.g. km/day if the duration is in days). If None, use
            the default wave speed defined in the class, by default None.

        Returns
        -------
        time_delays : dict
            A dictionary where keys are component names and values are
            the time delay in number of steps for each component.
        """
        if speed is None:
            speed = self.wave_speed_km_per_dt

        time_delays = {}
        for name, coords in components_coords.items():
            distance, _, _ = gps2dist_azimuth(
                origin_coords[0], origin_coords[1],
                coords[0], coords[1]
            )
            time_delay = distance / (speed * 1000) # in whatever unit of dt
            time_delay_steps = int(np.round(time_delay / self.dt))
            time_delays[name] = time_delay_steps
        return time_delays


class MagnitudeDependentTeleseismicActivity(TeleseismicActivity):
    """
    Earthquakes that knock each detector down with a magnitude- and distance-dependent probability.

    Events occur as a Poisson process with the given rate (per unit time) and are drawn
    uniformly from the catalog, so the joint distribution of epicenters and magnitudes is
    that of the catalog (by default all M>=5 events of 2025, about 5.8 per day). An
    event of magnitude M at great-circle distance d from a detector makes it lose lock with
    probability

        p = sigmoid(a + b_mag * (M - 6) + c_logdist * log10(d / 10^4 km)).

    The loss happens at the phase phi = (t - t_P) / (t_R - t_P) between the first P arrival
    t_P (IASP91 travel times) and the surface-wave arrival t_R (3.5 km/s): large events
    (M >= 6.3) mostly unlock the detectors within minutes of the P arrival, smaller ones mostly
    with the surface waves. phi is drawn from the observed (background-subtracted) distribution
    of the event's magnitude bin (`timing`), with the detectors' draws correlated through a
    Gaussian copula (`timing_correlation`), so that a strong event tends to unlock several sites
    at the same phase, as observed. Whether the detectors of one event lose lock is coupled
    through a Gaussian copula with one correlation (loss_correlation, fitted: the same event hits
    the sites harder or more gently than its magnitude and distance say), on top of the
    within-site coupling (site_correlation). The outage that follows an event with loss
    probability above outage_min_probability is an earthquake outage, longer than an ordinary
    relock and longer for larger events, with a fitted length distribution (see
    sample_outage_hours and data/earthquake_outage_model.json); nothing is resampled from
    observed outages.

    The default responses and timing were fitted to O1-O4b lock losses (timelines with gaps
    under 15 min bridged, decided outages excluded) in a window from 2 min before t_P to an hour
    after t_R, against time-shifted catalogs as background; see the duty-cycle project notes.
    Detectors without a fitted response (e.g. future sites) must be given one explicitly.
    """
    # Fitted (a, b_mag, c_logdist) per detector, all runs pooled
    default_response = {
        "H1": (-0.98, 4.49, -6.88),
        "L1": (0.60, 5.32, -5.26),
        "V1": (-2.17, 9.09, -8.85),
    }
    reference_distance_km = 1e4
    reference_magnitude = 6.0
    surface_wave_km_s = 3.5
    # Timing of the losses: background-subtracted counts per (magnitude bin, phase bin)
    timing = {
        "magnitude_bins": [5.0, 5.5, 6.0, 6.3, 10.0],
        "phase_bins": [-0.3, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5],
        "counts": [
            [0.0, 13.75, 11.5, 7.5, 5.4, 10.49, 11.39, 0.0, 46.79, 48.12],
            [1.63, 13.11, 9.5, 5.1, 8.5, 13.79, 19.5, 21.0, 83.48, 32.52],
            [5.61, 14.06, 7.78, 6.95, 22.22, 14.45, 7.06, 26.78, 30.28, 8.07],
            [19.78, 73.39, 43.46, 23.21, 45.63, 9.8, 5.19, 13.99, 7.77, 2.09],
        ],
    }
    timing_correlation = 0.38
    time_unit_seconds = 86400.0
    # An earthquake outage is a lock loss: it only happens to a locked detector, and an earthquake
    # during an outage does not lengthen it (the fitted relock durations already include that)
    extends_outages = False
    _p_table = None
    _outage_model = None

    def __init__(self, response=None, sites=None, site_correlation=0.0, loss_correlation=None, separate_outages=True,
                 outage_models=None, outage_roles=None, outage_min_probability=0.5, outage_table=None, **kwargs):
        """
        Parameters
        ----------
        response : dict or None, optional
            Detector -> (a, b_mag, c_logdist) of the loss probability, added to (or replacing)
            default_response.
        sites, site_correlation : dict, float, optional
            Detector -> site name, and the copula correlation of the losses of detectors at the
            same site (0: independent, 1: nested).
        loss_correlation : float or None, optional
            Copula correlation of the losses of all detectors of an event; by default the fitted
            one (data/earthquake_outage_model.json).
        separate_outages : bool, optional
            Give strong events (loss probability above outage_min_probability) an earthquake
            outage of their own length; False makes every loss an ordinary relock.
        outage_models, outage_roles, outage_table : optional
            Earthquake-outage length models, see the comments below and outage_model.
        outage_min_probability : float, optional
            Loss probability above which a loss starts an earthquake outage.
        **kwargs
            Passed to TeleseismicActivity (catalog_path, nmax, duration, ...).
        """
        super().__init__(**kwargs)
        self.response = dict(self.default_response)
        if response is not None:
            self.response.update(response)
        # Earthquake outages last longer than ordinary relocks (the ground keeps moving), and
        # longer for larger events. A loss induced by an event whose loss probability exceeds
        # outage_min_probability (as in the fits, which leave these outages out of the relock
        # distribution) starts an earthquake outage, after which the detector is UP; its length
        # comes from the fitted model (data/earthquake_outage_model.json) of the detector, or of
        # outage_roles[name] = (detector, run) (e.g. a detector running on another's template:
        # that detector's model at that run's level), or outage_models[name] (a model dict as in
        # the file); detectors without one use the model of all detectors pooled. outage_table
        # replaces the whole file (e.g. a model fitted on part of a run). Weaker events, and
        # separate_outages=False, give an ordinary relock.
        self.outage_table = outage_table if outage_table is not None else self._load_outage_model()
        self.separate_outages = separate_outages
        self.outage_min_probability = outage_min_probability
        self.outage_models = dict(outage_models or {})
        self.outage_roles = dict(outage_roles or {})
        # Detectors at the same site feel the same shaking: their losses are coupled through a
        # Gaussian copula with correlation site_correlation (0: independent, 1: nested); all the
        # detectors of an event with loss_correlation (default: fitted, data file)
        self.sites = dict(sites) if sites is not None else {}
        assert 0.0 <= site_correlation <= 1.0, "site_correlation must be in [0, 1]"
        self.site_correlation = site_correlation
        if loss_correlation is None:
            loss_correlation = self.outage_table.get("loss_correlation", 0.0)
        assert 0.0 <= loss_correlation <= 1.0, "loss_correlation must be in [0, 1]"
        self.loss_correlation = loss_correlation
        if self._origin_mags is None:
            raise ValueError("MagnitudeDependentTeleseismicActivity needs a catalog with a 'mag' column")

    def loss_probability(self, mag, distance_km, component_name):
        """Probability that an event of magnitude mag at distance_km knocks component_name down."""
        if component_name not in self.response:
            raise KeyError(
                f"No earthquake response for {component_name}; pass response={{'{component_name}': (a, b_mag, c_logdist)}}"
            )
        a, b, c = self.response[component_name]
        distance_km = np.maximum(distance_km, 1.0)
        z = a + b * (mag - self.reference_magnitude) + c * np.log10(distance_km / self.reference_distance_km)
        return 1.0 / (1.0 + np.exp(-z))

    def _uniforms(self, names):
        """One uniform per detector: Gaussian copula with correlation loss_correlation between all
        detectors of the event, and site_correlation (if larger) within a site."""
        from scipy.special import ndtr
        rho_e = self.loss_correlation
        rho_s = max(self.site_correlation, rho_e)
        event_z = self.rng.standard_normal()
        site_z = {}
        u = {}
        for name in names:
            site = self.sites.get(name, name)
            if site not in site_z:
                site_z[site] = self.rng.standard_normal()
            u[name] = ndtr(np.sqrt(rho_e) * event_z + np.sqrt(rho_s - rho_e) * site_z[site]
                           + np.sqrt(1.0 - rho_s) * self.rng.standard_normal())
        return u

    @classmethod
    def arrival_times_s(cls, distance_km):
        """Seconds after the origin of the first P arrival and of the surface waves."""
        if cls._p_table is None:
            t = read_json(DATA_DIR / "p_first_arrival_iasp91.json")
            cls._p_table = (np.asarray(t["distance_deg"]), np.asarray(t["first_arrival_s"]))
        distance_km = np.asarray(distance_km, dtype=float)
        t_p = np.interp(distance_km / 111.195, *cls._p_table)
        t_r = distance_km / cls.surface_wave_km_s
        return t_p, np.maximum(t_r, t_p + 1.0)

    @classmethod
    def _load_outage_model(cls):
        """The shipped earthquake-outage model (data/earthquake_outage_model.json), loaded once."""
        if cls._outage_model is None:
            path = DATA_DIR / "earthquake_outage_model.json"
            if path.exists():
                with open(path) as f:
                    cls._outage_model = json.load(f)
            else:
                cls._outage_model = {"detectors": {}, "pooled": None}
        return cls._outage_model

    def outage_model(self, component_name):
        """(model, run) of the earthquake-outage length of component_name, or (None, None)."""
        if component_name in self.outage_models:
            return self.outage_models[component_name], "pooled"
        table = self.outage_table
        det, run = self.outage_roles.get(component_name, (component_name, "pooled"))
        model = table["detectors"].get(det, table.get("pooled"))
        return model, (run if model is not None and model.get("per_run") else "pooled")

    def sample_outage_hours(self, mag, component_name):
        """
        Length [h] of an earthquake outage of component_name for an event of magnitude mag, or None
        (no model): ln(hours) = level + slope (M - 6) + offset_k + sigma_k * N(0, 1), component k
        with probability weight_k (the level of the detector's run if the model has one per run).
        """
        model, run = self.outage_model(component_name)
        if model is None:
            return None
        level = model["intercept"].get(run, model["intercept"]["pooled"])
        k = self.rng.choice(len(model["weights"]), p=model["weights"])
        y = level + model["slope"] * (mag - 6.0) + model["offsets"][k] + model["sigmas"][k] * self.rng.standard_normal()
        return float(np.exp(y))

    def _phase_table(self, mag):
        """Phase bin edges and bin probabilities for an event of magnitude mag."""
        mb = self.timing["magnitude_bins"]
        k = int(np.clip(np.searchsorted(mb, mag, side="right") - 1, 0, len(mb) - 2))
        w = np.asarray(self.timing["counts"][k], dtype=float)
        return np.asarray(self.timing["phase_bins"], dtype=float), w / w.sum()

    def sample_phase(self, mag, u):
        """Phase phi for magnitude mag from a uniform u (inverse CDF; uniform within bins)."""
        edges, p = self._phase_table(mag)
        cdf = np.r_[0.0, np.cumsum(p)]
        k = int(np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, len(p) - 1))
        frac = (u - cdf[k]) / p[k] if p[k] > 0 else 0.5
        return edges[k] + frac * (edges[k + 1] - edges[k])

    def loss_time_density(self, seconds_after_origin, mag, distance_km):
        """Density [1/s] of the loss time after the origin, given that the event causes a loss
        (arguments broadcast together)."""
        t_p, t_r = self.arrival_times_s(distance_km)
        phi = (np.asarray(seconds_after_origin, dtype=float) - t_p) / (t_r - t_p)
        mb = np.asarray(self.timing["magnitude_bins"], dtype=float)
        edges = np.asarray(self.timing["phase_bins"], dtype=float)
        w = np.asarray(self.timing["counts"], dtype=float)
        dens = w / w.sum(axis=1, keepdims=True) / np.diff(edges)
        km = np.clip(np.searchsorted(mb, mag, side="right") - 1, 0, len(mb) - 2)
        kp = np.searchsorted(edges, phi, side="right") - 1
        inside = (kp >= 0) & (kp < len(edges) - 1)
        km, kp = np.broadcast_arrays(km, np.clip(kp, 0, len(edges) - 2))
        return np.where(inside, dens[km, kp], 0.0) / (t_r - t_p)

    def loss_time_cdf(self, seconds_after_origin, mag, distance_km):
        """CDF of the loss time after the origin, given that the event causes a loss (the
        integral of loss_time_density; arguments broadcast together)."""
        t_p, t_r = self.arrival_times_s(distance_km)
        phi = (np.asarray(seconds_after_origin, dtype=float) - t_p) / (t_r - t_p)
        mb = np.asarray(self.timing["magnitude_bins"], dtype=float)
        edges = np.asarray(self.timing["phase_bins"], dtype=float)
        w = np.asarray(self.timing["counts"], dtype=float)
        w = w / w.sum(axis=1, keepdims=True)
        cum = np.concatenate([np.zeros((len(w), 1)), np.cumsum(w, axis=1)], axis=1)
        km = np.clip(np.searchsorted(mb, mag, side="right") - 1, 0, len(mb) - 2)
        kp = np.clip(np.searchsorted(edges, phi, side="right") - 1, 0, len(edges) - 2)
        km, kp = np.broadcast_arrays(km, kp)
        frac = np.clip((phi - edges[kp]) / np.diff(edges)[kp], 0, 1)
        val = cum[km, kp] + frac * w[km, kp]
        return np.where(phi <= edges[0], 0.0, np.where(phi >= edges[-1], 1.0, val))

    def event_effects(self, components_coords):
        """
        Draw one earthquake and decide, per detector, whether and when it loses lock and how long
        the outage lasts.

        Parameters
        ----------
        components_coords : dict
            Detector -> (latitude, longitude).

        Returns
        -------
        effects : dict
            Detector -> delay in steps (an ordinary lock loss), or (delay, hold, _UP) for an
            earthquake outage of hold steps, for the detectors that lose lock.
        """
        from scipy.special import ndtr
        event = self.sample_event()
        delays = {}
        uniforms = self._uniforms(list(components_coords))
        rho = self.timing_correlation
        shared = self.rng.standard_normal()
        for name, coords in components_coords.items():
            distance_m, _, _ = gps2dist_azimuth(event["latitude"], event["longitude"], coords[0], coords[1])
            distance_km = distance_m / 1000
            p_loss = self.loss_probability(event["mag"], distance_km, name)
            if uniforms[name] < p_loss:
                u = ndtr(np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * self.rng.standard_normal())
                phi = self.sample_phase(event["mag"], u)
                t_p, t_r = self.arrival_times_s(distance_km)
                seconds = t_p + phi * (t_r - t_p)
                delay = max(int(np.round(seconds / self.time_unit_seconds / self.dt)), 0)
                strong = self.separate_outages and p_loss > self.outage_min_probability
                hours = self.sample_outage_hours(event["mag"], name) if strong else None
                if hours is None:
                    delays[name] = delay
                else:
                    # An earthquake outage: held DOWN for the drawn length, then UP
                    hold = max(int(np.round(hours * 3600 / self.time_unit_seconds / self.dt)), 1)
                    delays[name] = (delay, hold, _UP)
        return delays


class ScheduledDowntime(Simulator):
    """
    Base class for downtime at known times (maintenance, planned breaks).

    Subclasses implement forced_intervals(component_names), returning for each component a
    list of (start_step, end_step, restart_state): the component is held DOWN over
    [start_step, end_step) and then starts a fresh segment in restart_state. They need an
    absolute start time: set start_gps (GPS time of step 0) and time_unit_seconds (the
    length of one unit of the simulation duration, by default a day) before simulating.
    """
    param_names = []
    param_labels = []
    truncate_output = False
    default_initial_state = _DOWN

    def __init__(self, nmax, start_gps=None, time_unit_seconds=86400.0, **kwargs):
        """
        Parameters
        ----------
        nmax : int
            Number of time steps.
        start_gps : float or None, optional
            GPS time of step 0 (needed before simulating).
        time_unit_seconds : float, optional
            Length of one unit of the simulation duration, by default a day.
        **kwargs
            Passed to Simulator (duration, random_seed, ...).
        """
        super().__init__(nmax, **kwargs)
        self.start_gps = start_gps
        self.time_unit_seconds = time_unit_seconds

    def simulate_duty_cycle(self, simulation_params=()):
        """Not available: scheduled downtime only acts through a NetworkSimulator."""
        raise NotImplementedError(f"{type(self).__name__} only acts through a NetworkSimulator")

    def _steps(self, gps_start, gps_end):
        """Convert GPS start/end times to clipped (start_step, end_step), or None if outside."""
        if self.start_gps is None:
            raise ValueError(f"Set start_gps (GPS time of step 0) before simulating {type(self).__name__}")
        step_seconds = self.dt * self.time_unit_seconds
        a = int(np.floor((gps_start - self.start_gps) / step_seconds))
        b = int(np.ceil((gps_end - self.start_gps) / step_seconds))
        if b <= 0 or a >= self.nmax:
            return None
        return max(a, 0), min(b, self.nmax)

    def forced_intervals(self, component_names):
        """
        Intervals held DOWN, per component.

        Parameters
        ----------
        component_names : iterable of str

        Returns
        -------
        intervals : dict
            Component name -> list of (start_step, end_step, restart_state).
        """
        raise NotImplementedError


class PlannedBreaks(ScheduledDowntime):
    """
    Planned breaks: known intervals during which detectors are not observing.

    Parameters
    ----------
    breaks : list of dict
        Each break is either {"start_gps": ..., "end_gps": ..., "detectors": [names] or None
        (all components), "restart": "down" or "up"} or, as in data/planned_breaks.json,
        {"detectors": {name: [start_gps, end_gps], ...}, "restart": ...} with per-detector
        times. "restart" is the state when the break ends: "down" (default) means the
        detector still has to relock, "up" that the end time is when it was observing again.
    """
    def __init__(self, nmax, breaks=(), **kwargs):
        """breaks as in the class docstring; other arguments as for ScheduledDowntime."""
        super().__init__(nmax, **kwargs)
        self.breaks = list(breaks)

    def forced_intervals(self, component_names):
        """The breaks of each component as (start_step, end_step, restart_state), clipped to the run."""
        intervals = {name: [] for name in component_names}
        for brk in self.breaks:
            restart = {"up": _UP, "down": _DOWN}[brk.get("restart", "down")]
            detectors = brk.get("detectors")
            if isinstance(detectors, dict):
                per_detector = {name: tuple(span) for name, span in detectors.items()}
            else:
                names = component_names if detectors is None else detectors
                per_detector = {name: (brk["start_gps"], brk["end_gps"]) for name in names}
            for name, (gps_start, gps_end) in per_detector.items():
                if name not in intervals:
                    continue
                steps = self._steps(gps_start, gps_end)
                if steps is not None:
                    intervals[name].append((*steps, restart))
        return intervals


class ScheduledMaintenance(ScheduledDowntime):
    """
    Weekly scheduled downtime at fixed local times, e.g. the Tuesday maintenance at LIGO.

    Every week, at the scheduled local time of each site, the detector is forced DOWN for an
    outage (scheduled maintenance plus relocking); a fresh UP segment starts when it ends. The
    schedule needs an absolute start time: set start_gps (GPS time of step 0) and
    time_unit_seconds (the length of one unit of the simulation duration, by default a day)
    before simulating.

    The default entries carry a fitted model (data/maintenance_model.json, fitted to O1-O4b
    outages that began within (-1.5, +1) h of the scheduled time): "skip_probability" (weeks
    without maintenance), "start_offset_h" ([mean, sd] of a normal offset of the outage start from
    the scheduled time) and "duration_ln_h" (ln hours of the outage from its start until UP again:
    a mixture of normals, {"intercept": {"pooled": ..., run: ...}, "offsets", "sigmas",
    "weights", "per_run"}); "run" picks the level of that run where the model has one per run.
    An entry may instead give "lognormal_mu" and "lognormal_sigma" (ln hours from the scheduled
    start). Nothing is resampled from observed outages. Entries with the same "site" share their
    drawn windows (collocated detectors are maintained together), and "restart" ("up" by default,
    or "down") is the state when the window ends.
    """
    _model = None
    default_schedule = {
        "H1": dict(timezone="America/Los_Angeles", weekday=1, hour=7.75),
        "L1": dict(timezone="America/Chicago", weekday=1, hour=9.0),
        "V1": dict(timezone="Europe/Rome", weekday=1, hour=7.25),
    }

    @classmethod
    def fitted_model(cls):
        """Detector -> fitted maintenance model (data/maintenance_model.json), loaded once."""
        if cls._model is None:
            path = DATA_DIR / "maintenance_model.json"
            if path.exists():
                with open(path) as f:
                    cls._model = json.load(f)["detectors"]
            else:
                cls._model = {}
        return cls._model

    @classmethod
    def default_entry(cls, detector, run=None):
        """The default schedule entry of a detector with its fitted model (at run's level)."""
        entry = dict(cls.default_schedule[detector])
        entry.update(cls.fitted_model().get(detector, {}))
        if run is not None:
            entry["run"] = run
        return entry

    def __init__(self, nmax, schedule=None, **kwargs):
        """
        Parameters
        ----------
        nmax : int
            Number of time steps.
        schedule : dict or None, optional
            Detector -> schedule entry (see the class docstring), added to or replacing the
            defaults of H1, L1 and V1 (default_entry).
        **kwargs
            Passed to ScheduledDowntime (start_gps, time_unit_seconds, duration, ...).
        """
        super().__init__(nmax, **kwargs)
        self.schedule = {d: self.default_entry(d) for d in self.default_schedule}
        if schedule is not None:
            self.schedule.update(schedule)
        for name, entry in self.schedule.items():
            if entry is not None and "lengths_hours" in entry:
                raise ValueError(f"Maintenance of {name}: observed lengths ('lengths_hours') are no longer resampled; "
                                 "give a fitted model ('duration_ln_h') or 'lognormal_mu' and 'lognormal_sigma'")

    def _draw(self, s, starts_gps):
        """(start times, lengths [s]) of one detector's weekly outages from the schedule's starts."""
        n = len(starts_gps)
        if "duration_ln_h" in s:
            m = s["duration_ln_h"]
            run = s.get("run") if m.get("per_run") else "pooled"
            level = m["intercept"].get(run, m["intercept"]["pooled"])
            k = self.rng.choice(len(m["weights"]), size=n, p=m["weights"])
            y = level + np.asarray(m["offsets"])[k] + np.asarray(m["sigmas"])[k] * self.rng.standard_normal(n)
            mu, sd = s.get("start_offset_h", (0.0, 0.0))
            return starts_gps + 3600 * (mu + sd * self.rng.standard_normal(n)), 3600 * np.exp(y)
        return starts_gps, 3600 * np.exp(s["lognormal_mu"] + s["lognormal_sigma"] * self.rng.standard_normal(n))

    def forced_intervals(self, component_names):
        """
        Draw the maintenance outages of each component.

        Parameters
        ----------
        component_names : iterable of str

        Returns
        -------
        intervals : dict
            Component name -> list of (start_step, end_step) during which it is forced DOWN.
        """
        from .utils import weekly_local_times_gps
        if self.start_gps is None:
            raise ValueError("Set start_gps (GPS time of step 0) before simulating ScheduledMaintenance")
        step_seconds = self.dt * self.time_unit_seconds
        gps_end = self.start_gps + self.nmax * step_seconds
        intervals = {}
        shared_draws = {}
        for name in component_names:
            if name not in self.schedule:
                raise KeyError(f"No maintenance schedule for {name}; pass schedule={{'{name}': dict(...)}}")
            s = self.schedule[name]
            site = s.get("site")
            if site is not None and site in shared_draws:
                # Detectors at the same site share the maintenance windows
                starts_gps, lengths_s = shared_draws[site]
            else:
                # Include a window that started up to a day before step 0 and may still be running
                starts_gps = weekly_local_times_gps(s["timezone"], s["weekday"], s["hour"], self.start_gps - 86400, gps_end)
                starts_gps, lengths_s = self._draw(s, starts_gps)
                skip = self.rng.random(len(starts_gps)) < s.get("skip_probability", 0.0)
                starts_gps, lengths_s = starts_gps[~skip], lengths_s[~skip]
                if site is not None:
                    shared_draws[site] = (starts_gps, lengths_s)
            restart = {"up": _UP, "down": _DOWN}[s.get("restart", "up")]
            start_steps = np.floor((starts_gps - self.start_gps) / step_seconds).astype(np.int64)
            end_steps = np.ceil((starts_gps + lengths_s - self.start_gps) / step_seconds).astype(np.int64)
            # The outage lengths include relocking, so the detector is UP when they end; with
            # restart "down" (e.g. a window shared by a site) it relocks afterwards
            intervals[name] = [
                (max(int(a), 0), min(int(b), self.nmax), restart)
                for a, b in zip(start_steps, end_steps) if b > 0 and a < self.nmax
            ]
        return intervals


class CommonCauseDisturbance(PoissonProcessExternalDisturbance, GlobalExternalDisturbance):
    """
    Shocks that knock several detectors down at about the same time, for reasons other
    than earthquakes (e.g. shared infrastructure).

    Events occur as a Poisson process with the given rate per unit time. Each event knocks
    each affected component down with probability hit_probability[name], after a delay
    drawn uniformly from [0, max_delay] (in units of time).

    Not part of the default model: in O1-O4b the coincident lock losses that neither earthquakes
    nor log-confirmed scheduled exits explain are as frequent as independent losses give. The
    optional shared outage (shared_outage_probability) draws its length from the given
    shared_outage_durations (opt-in, e.g. for collocated detectors).
    """
    default_hit_probability = {"H1": 1.0, "L1": 1.0}

    def __init__(self, hit_probability=None, max_delay=600.0 / 86400, shared_outage_probability=0.0,
                 shared_outage_durations=None, **kwargs):
        """
        Parameters
        ----------
        hit_probability : dict or None, optional
            Detector -> probability that an event knocks it down (default: H1 and L1, 1).
        max_delay : float, optional
            Largest delay of a detector's loss after the event, in units of time (default 10 min
            in days).
        shared_outage_probability : float, optional
            Probability that the detectors hit by an event share one outage and relock together.
        shared_outage_durations : array_like or None, optional
            Lengths (units of time) the shared outages are drawn from; needed when
            shared_outage_probability > 0.
        **kwargs
            Passed to the Poisson-process simulator.
        """
        super().__init__(**kwargs)
        self.hit_probability = dict(self.default_hit_probability)
        if hit_probability is not None:
            self.hit_probability.update(hit_probability)
        self.max_delay = max_delay
        # With this probability the detectors hit by an event share one outage, drawn from
        # shared_outage_durations (in units of time), and relock together; otherwise each
        # starts a DOWN segment of its own
        self.shared_outage_probability = shared_outage_probability
        self.shared_outage_durations = (
            np.asarray(shared_outage_durations, dtype=float) if shared_outage_durations is not None else None
        )
        if shared_outage_probability > 0 and self.shared_outage_durations is None:
            raise ValueError("shared_outage_durations are needed when shared_outage_probability > 0")

    def event_effects(self, components_coords):
        """
        Decide which detectors one shock knocks down, and when.

        Parameters
        ----------
        components_coords : dict
            Detector -> (latitude, longitude) (not used: shocks have no travel time).

        Returns
        -------
        effects : dict
            Component name -> delay in steps (a fresh DOWN segment starts), or
            (delay_steps, hold_steps, restart_state) when the outage is shared.
        """
        hit = [name for name in components_coords if self.rng.random() < self.hit_probability.get(name, 0.0)]
        delays = {name: int(np.round(self.rng.uniform(0, self.max_delay) / self.dt)) for name in hit}
        if len(hit) > 1 and self.rng.random() < self.shared_outage_probability:
            hold = max(int(np.round(self.rng.choice(self.shared_outage_durations) / self.dt)), 1)
            return {name: (delay, hold, _UP) for name, delay in delays.items()}
        return delays



class SharedOutages(PoissonProcessExternalDisturbance, GlobalExternalDisturbance):
    """
    Shared outages: episodes in which two detectors are out together for hours to days for a
    common environmental cause (e.g. high microseism from ocean storms keeping both LIGO sites
    from relocking). Episodes occur as a Poisson process (the "rate" parameter, per unit time);
    each is drawn from a fitted model (data/shared_outages.json, realdata shared_fit.py): which
    detector goes down first, the lead of the second, the overlap of their outages beyond
    min_overlap_h, which ends last and how long its outage goes on after the overlap, the times
    lognormal. Nothing is resampled from observed episodes. An outage already under way becomes
    part of the episode: it lasts at least the episode's outage length counted from its own start.

    Parameters
    ----------
    model : dict
        {"first_p": {role: p}, "last_p": {role: p}, "lead_ln_h", "overlap_ln_h", "tail_ln_h":
        [mu, sigma] of ln hours} for a pair of roles.
    roles : dict
        Component name -> role (one of the model's two detectors).
    min_overlap_h : float, optional
    """
    def __init__(self, model=None, roles=None, min_overlap_h=4.0, time_unit_seconds=86400.0, **kwargs):
        """model, roles and min_overlap_h as in the class docstring; time_unit_seconds is the length of
        one unit of the simulation duration (a day by default); other arguments as for the
        Poisson-process simulator."""
        super().__init__(**kwargs)
        self.time_unit_seconds = time_unit_seconds
        self.model = model
        self.roles = dict(roles or {})
        self.min_overlap_h = float(min_overlap_h)

    def draw_episode(self):
        """{role: (offset_h, length_h)} of one episode."""
        m = self.model
        pair = list(m["first_p"])
        first = pair[self.rng.choice(2, p=[m["first_p"][r] for r in pair])]
        second = pair[0] if first == pair[1] else pair[1]
        lognorm = lambda k: float(np.exp(m[k][0] + m[k][1] * self.rng.standard_normal()))  # noqa: E731
        lead, overlap, tail = lognorm("lead_ln_h"), self.min_overlap_h + lognorm("overlap_ln_h"), lognorm("tail_ln_h")
        last = pair[self.rng.choice(2, p=[m["last_p"][r] for r in pair])]
        return {first: (0.0, lead + overlap + (tail if last == first else 0.0)),
                second: (lead, overlap + (tail if last == second else 0.0))}

    def event_effects(self, components_coords):
        """
        Draw one episode and give each covered detector its outage.

        Returns
        -------
        effects : dict
            Detector -> [(delay_steps, hold_steps, _UP)] for the detectors whose role the episode
            covers.
        """
        if not self.model:
            return {}
        episode = self.draw_episode()
        step_h = self.dt * self.time_unit_seconds / 3600
        effects = {}
        for name in components_coords:
            role = self.roles.get(name)
            if role in episode:
                offset, length = episode[role]
                effects[name] = [(int(round(offset / step_h)), max(int(round(length / step_h)), 1), _UP)]
        return effects


def normalize_condition_factors(fractions, up_factors, down_factors, mean_up, mean_down, external_rate=0.0,
                                dead_up=0.0, dead_down=0.0):
    """
    Normalization constants (c_u, c_d) of condition-dependent duration factors.

    In regime j (a combination of GOOD/BAD conditions, occupying a fraction fractions[j] of
    the time), UP and DOWN durations are multiplied by c_u up_factors[j] and c_d
    down_factors[j]. The constants keep the detector's long-run lock-loss rate and duty
    factor as without conditions, treating the regimes as long compared with single
    segments. external_rate is the rate of forced lock losses (e.g. shocks, earthquakes),
    which do not depend on the condition but cut locks short and start relocks that the
    condition does scale; lock durations are treated as exponential for this. dead_up and
    dead_down are dead times (e.g. the shortest possible relock) that the factors do not
    scale: a duration d becomes dead + factor (d - dead).
    """
    from scipy.optimize import fsolve
    pi, g, h = (np.asarray(x, dtype=float) for x in (fractions, up_factors, down_factors))
    assert np.all(g > 0) and np.all(h > 0), "duration factors must be positive"
    lam = float(external_rate)
    effective_up = 1.0 / (1.0 / mean_up + lam)
    rate, duty = 1.0 / (effective_up + mean_down), effective_up / (effective_up + mean_down)

    def equations(log_c):
        """Residuals of the loss rate (log ratio) and the duty factor for c_u, c_d = exp(log_c)."""
        cu, cd = np.exp(log_c)
        up = 1.0 / (1.0 / (dead_up + cu * g * (mean_up - dead_up)) + lam)
        cycle = up + dead_down + cd * h * (mean_down - dead_down)
        return [np.log(np.sum(pi / cycle) / rate), np.sum(pi * up / cycle) - duty]

    if np.max(np.abs(equations([0.0, 0.0]))) < 1e-12:
        return 1.0, 1.0  # e.g. all factors 1
    log_c, _, ok, message = fsolve(equations, [0.0, 0.0], xtol=1e-10, full_output=True)
    if ok != 1 and np.max(np.abs(equations(log_c))) > 1e-8:
        # fsolve can stall for extreme regimes (e.g. BAD most of the time with much longer
        # relocks); a bounded least-squares search from a few starts is more robust
        from scipy.optimize import least_squares
        for x0 in ([0.0, 0.0], [2.0, -2.0], [-2.0, 2.0], [5.0, -5.0]):
            fit = least_squares(equations, x0, bounds=([-20.0, -20.0], [20.0, 20.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
            if np.max(np.abs(equations(fit.x))) < 1e-8:
                log_c = fit.x
                break
        else:
            raise RuntimeError(f"Could not normalize the condition factors: {message}")
    cu, cd = np.exp(log_c)
    return cu, cd


def joint_condition_factors(conditions, series, mean_up, mean_down, external_rate=0.0, dead_up=0.0, dead_down=0.0):
    """
    Per-step UP and DOWN duration multipliers for a detector covered by several conditions.

    The conditions are independent, so the joint regimes are all GOOD/BAD combinations, with
    time fractions given by the products of the individual fractions; the factors of the
    conditions in BAD multiply, and the result is normalized jointly
    (normalize_condition_factors).

    Parameters
    ----------
    conditions : list of WeibullCondition
    series : list of np.ndarray
        Each condition's state per step (_UP = GOOD, _DOWN = BAD).
    mean_up, mean_down : float
        The detector's mean UP and DOWN durations.
    external_rate : float, optional
        Rate of forced lock losses, see normalize_condition_factors.
    dead_up, dead_down : float, optional
        Dead times that the factors do not scale, see normalize_condition_factors.

    Returns
    -------
    up_scale, down_scale : np.ndarray
    """
    import itertools
    fractions, g, h = [], [], []
    for combo in itertools.product((0, 1), repeat=len(conditions)):
        f, gu, hd = 1.0, 1.0, 1.0
        for bad, c in zip(combo, conditions):
            pb = c.fraction_bad()
            f *= pb if bad else 1.0 - pb
            if bad:
                gu *= c.params["up_factor_bad"]
                hd *= c.params["down_factor_bad"]
        fractions.append(f); g.append(gu); h.append(hd)
    cu, cd = normalize_condition_factors(fractions, g, h, mean_up, mean_down, external_rate, dead_up, dead_down)
    up_scale = np.full(len(series[0]), cu)
    down_scale = np.full(len(series[0]), cd)
    for c, sr in zip(conditions, series):
        bad = sr == _DOWN
        up_scale[bad] *= c.params["up_factor_bad"]
        down_scale[bad] *= c.params["down_factor_bad"]
    return up_scale, down_scale


class WeibullCondition(WeibullVLMC):
    """
    A slow condition process shared by several detectors (e.g. a site, or a whole network).

    The condition alternates between GOOD chunks (the UP state of this process) and BAD chunks
    (its DOWN state), whose durations follow shifted Weibull distributions exactly as in
    WeibullVLMC (scale_up/shape_up for GOOD, scale_down/shape_down for BAD), on a slow
    timescale (days to weeks). While it is BAD, the UP durations of the detectors it covers
    are multiplied by up_factor_bad (< 1: shorter locks) and their DOWN durations by
    down_factor_bad (> 1: longer relocks), relative to GOOD.

    The factors are normalized per detector so that its long-run lock-loss rate and duty
    factor are those of its own model (normalize_condition_factors); a detector covered by
    several conditions (e.g. its own, its site's and the network's) is normalized jointly
    over all their combinations (joint_condition_factors). This treats the chunks as long
    compared with single segments. The condition then changes when the
    downtime happens (clustered in bad stretches, shared by the covered detectors) rather
    than how much there is. Only the segment-wise network simulation supports it.
    """
    param_names = WeibullVLMC.param_names + ["up_factor_bad", "down_factor_bad"]
    param_labels = [
        r"$\lambda_{\rm good}$", r"$k_{\rm good}$", r"$t_{\rm dead,good}$",
        r"$\lambda_{\rm bad}$", r"$k_{\rm bad}$", r"$t_{\rm dead,bad}$",
        r"$r_{\rm up}$", r"$r_{\rm down}$",
    ]
    truncate_output = False

    def fraction_bad(self):
        """Long-run fraction of time in BAD: mean BAD length / (mean GOOD + mean BAD)."""
        good = self.duration_distribution(_UP).mean()
        bad = self.duration_distribution(_DOWN).mean()
        return bad / (good + bad)

    def duration_factors(self, mean_up, mean_down):
        """
        Duration multipliers for a detector with the given mean UP and DOWN durations, when this
        is the only condition covering it (see joint_condition_factors for several).

        Returns
        -------
        factors : dict
            {"up": (factor in GOOD, factor in BAD), "down": (factor in GOOD, factor in BAD)}.
        """
        cu, cd = normalize_condition_factors(
            [1.0 - self.fraction_bad(), self.fraction_bad()],
            [1.0, self.params["up_factor_bad"]], [1.0, self.params["down_factor_bad"]], mean_up, mean_down,
        )
        return {"up": (cu, cu * self.params["up_factor_bad"]), "down": (cd, cd * self.params["down_factor_bad"])}

    def simulate_condition(self):
        """GOOD (_UP) / BAD (_DOWN) state per step, starting in the stationary mix."""
        initial = _DOWN if self.rng.random() < self.fraction_bad() else _UP
        states, lengths = self.simulate_segment_lengths(initial, self.nmax)
        return np.repeat(states, lengths)


class PeriodicDowntime(ScheduledDowntime):
    """
    Downtime repeating with a fixed period in absolute time (no weekdays or time zones), e.g.
    the scheduled data gaps of a space-based detector for antenna re-pointing.

    Parameters
    ----------
    period_days : float
        Time between the starts of consecutive gaps, in days.
    first_start_gps : float or None, optional
        GPS time of one gap start (the phase of the schedule); by default start_gps.
    length_hours : float, optional
        Gap length in hours, if fixed.
    lognormal : tuple or None, optional
        (mu, sigma) of log(length in hours), for lognormally distributed lengths.
    jitter_hours : float, optional
        Each gap start is shifted by a uniform random offset in [-jitter, +jitter] hours.
    restart : str, optional
        "up" (default): observing resumes when the gap ends; "down": the detector still has to
        recover, with a DOWN segment of its own.
    skip_probability : float, optional
        Probability that a scheduled gap does not happen.
    """
    def __init__(self, nmax, period_days=14.0, first_start_gps=None, length_hours=3.0,
                 lognormal=None, jitter_hours=0.0, restart="up", skip_probability=0.0, **kwargs):
        """Arguments as in the class docstring; others as for ScheduledDowntime."""
        super().__init__(nmax, **kwargs)
        self.period_days = period_days
        self.first_start_gps = first_start_gps
        self.length_hours = length_hours
        self.lognormal = lognormal
        self.jitter_hours = jitter_hours
        self.restart = restart
        self.skip_probability = skip_probability

    def _draw_lengths_hours(self, n):
        """n gap lengths in hours: lognormal if given, else fixed."""
        if self.lognormal is not None:
            mu, sigma = self.lognormal
            return np.exp(mu + sigma * self.rng.standard_normal(n))
        return np.full(n, float(self.length_hours))

    def forced_intervals(self, component_names):
        """The gaps as (start_step, end_step, restart_state), the same for every component."""
        if self.start_gps is None:
            raise ValueError("Set start_gps (GPS time of step 0) before simulating PeriodicDowntime")
        period = self.period_days * 86400.0
        gps_end = self.start_gps + self.nmax * self.dt * self.time_unit_seconds
        anchor = self.start_gps if self.first_start_gps is None else self.first_start_gps
        k0 = int(np.floor((self.start_gps - anchor) / period)) - 1
        k1 = int(np.ceil((gps_end - anchor) / period)) + 1
        starts = anchor + period * np.arange(k0, k1 + 1)
        starts = starts + 3600.0 * self.rng.uniform(-self.jitter_hours, self.jitter_hours, len(starts))
        lengths = 3600.0 * self._draw_lengths_hours(len(starts))
        keep = self.rng.random(len(starts)) >= self.skip_probability
        restart = {"up": _UP, "down": _DOWN}[self.restart]
        intervals = []
        for a, length in zip(starts[keep], lengths[keep]):
            steps = self._steps(a, a + length)
            if steps is not None:
                intervals.append((*steps, restart))
        # The schedule is common to all components (e.g. one spacecraft constellation)
        return {name: list(intervals) for name in component_names}
