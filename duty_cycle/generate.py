"""
Generate realistic duty-cycle time series of a detector network.

The generator combines, for each detector,

- a renewal model of UP and DOWN durations (WeibullMixtureVLMC) whose parameters are
  drawn from the posterior of a fit to a real GWOSC timeline (a "template"),
- earthquakes that knock detectors down with a magnitude- and distance-dependent
  probability at the arrival of the surface waves,
- scheduled weekly maintenance at fixed local times,
- scheduled exits (replayed, drawn from a profile, or triggered by another detector's outage),
- optionally common-cause shocks hitting several detectors together,
- and optionally slow condition processes (GOOD/BAD stretches of days to weeks shared by
  several detectors, see simulate_external.WeibullCondition).

Templates are fits to past (run, detector) timelines shipped in data/fits/. To generate
new instances of a past run, use each detector's own template and the run's start time;
for a future detector, borrow a template and give the site's coordinates, earthquake
response and maintenance schedule.

Example
-------
>>> gen = NetworkGenerator(
...     {"H1": "o4a_H1", "L1": "o4a_L1"}, start_gps=1368195220, duration_days=30, dt_seconds=60,
... )
>>> realization = gen.sample(seed=1)           # dict: name -> state array (+ disturbances)
>>> segments = gen.sample_segments(seed=1)     # dict: name -> (n, 2) GPS [start, end) UP segments
"""
import functools
import os
import pathlib
import warnings

import numpy as np
import pandas as pd

from . import _UP
from .simulate import WeibullMixtureVLMC
from .work_hours import DETECTOR_TIMEZONES, WORK_HOURS_KEYS, LocalTimeGrid
from .simulate_external import (
    CommonCauseDisturbance,
    MagnitudeDependentTeleseismicActivity,
    PlannedBreaks,
    ScheduledMaintenance,
    SharedOutages,
    WeibullCondition,
)
from .simulate_network import IndependentUpDownSegmentsNetworkSimulator
from .schedule import (
    ExitShape,
    ScheduleProfile,
    add_triggered_exits,
    load_scheduled_exits,
    load_triggered_exits,
    stochastic_outages,
)
from .utils import convert_state_bit_timeseries_to_up_segments, detector_coordinates, load_planned_breaks, read_json

FIT_DIR = pathlib.Path(__file__).resolve().parent / "data" / "fits"
CATALOG_DIR = pathlib.Path(__file__).resolve().parent / "data" / "earthquake_catalogs"
# M>=5 events per day in the bundled 2025 USGS catalog
DEFAULT_EARTHQUAKE_RATE_PER_DAY = 2131 / 365.0
# Lock losses of different detectors within 10 min of each other occur well beyond chance in
# O1-O4b. Separated by origin, the excess is earthquakes and scheduled exits confirmed in the
# logbooks (exits taken together, and exits taken while the other detector was down anyway, which
# simulations trigger from the other detector's simulated outages; duty_cycle.schedule). Coincident
# losses of unknown origin are as frequent as independent losses give, so there are no random
# shared shocks by default.


def available_templates():
    """Names ("<run>_<detector>") of the fitted templates shipped with the package."""
    index = read_json(FIT_DIR / "index.json")
    return sorted(index)


def load_template(name):
    """
    Load a fitted template.

    Parameters
    ----------
    name : str
        "<run>_<detector>", e.g. "o4a_H1".

    Returns
    -------
    template : dict
        {"ncomponents_up": int, "ncomponents_down": int, "posterior": pd.DataFrame}, with
        posterior samples of the WeibullMixtureVLMC parameters; durations in hours.
    """
    index = read_json(FIT_DIR / "index.json")
    if name not in index:
        raise KeyError(f"Unknown template {name}; available: {sorted(index)}")
    meta = index[name]
    return {
        "ncomponents_up": meta["ncomponents_up"],
        "ncomponents_down": meta["ncomponents_down"],
        "posterior": pd.read_csv(FIT_DIR / meta["file"]),
        # Fitted tails of the durations: threshold, probability, excess distribution (hours)
        "tails": meta.get("tails", {}),
    }


SHARED_OUTAGES_FILE = pathlib.Path(__file__).resolve().parent / "data" / "shared_outages.json"


def available_shared_outage_presets():
    """Names of the shared-outage presets: past runs (e.g. "o4a") and "ligo" (all runs pooled)."""
    return sorted(read_json(SHARED_OUTAGES_FILE)["presets"]) if SHARED_OUTAGES_FILE.exists() else []


def load_shared_outages(name):
    """A shared-outage preset: {"rate_per_day", "episode_model", "min_overlap_h", "detectors"}."""
    d = read_json(SHARED_OUTAGES_FILE)
    if name not in d["presets"]:
        raise KeyError(f"Unknown shared-outage preset {name}; available: {sorted(d['presets'])}")
    return {**d["presets"][name], "episode_model": d["episode_model"], "min_overlap_h": d["min_overlap_h"],
            "detectors": d["detectors"]}


CONDITION_DIR = pathlib.Path(__file__).resolve().parent / "data" / "conditions"


def available_condition_presets():
    """Names of the condition presets shipped with the package (e.g. "o4a", "o4b")."""
    path = CONDITION_DIR / "index.json"
    return sorted(read_json(path)) if path.exists() else []


def load_condition_preset(name):
    """
    Load a condition preset.

    Returns
    -------
    preset : dict
        {"conditions": {condition: [detectors]}, "samples": pd.DataFrame with columns
        "<condition>:<key>" (posterior samples), "templates": {detector: template name},
        "notes": str, "fit_config": dict}. Presets fitted jointly with the templates also have the
        template parameters of every sample, in columns "<detector>:<parameter>" ("templates" names
        the template each detector was fitted with), and fits with work-hours clocks their
        parameters in columns "wh_<detector>:<key>". fit_config holds the settings of the fit
        (condition_fit.fit_config); presets without it were fitted with the shared outages in the
        data, without work hours and with the "sum" earthquake hazard.
    """
    index = read_json(CONDITION_DIR / "index.json")
    if name not in index:
        raise KeyError(f"Unknown condition preset {name}; available: {sorted(index)}")
    meta = index[name]
    # Presets exported before fit_config was recorded: shared outages in the data, no work hours, "sum" hazard
    config = {"shared_outages_in_data": True, "work_hours": False, "earthquake_hazard_form": "sum",
              **meta.get("fit_config", {})}
    return {"conditions": meta["conditions"], "samples": pd.read_csv(CONDITION_DIR / meta["file"]),
            "templates": meta.get("templates", {}), "notes": meta.get("notes", ""), "fit_config": config}


def _catalog_rate_per_day(path):
    """Mean rate of a catalog's events per day over its span."""
    times = pd.to_datetime(pd.read_csv(path)["time"], utc=True)
    return len(times) / ((times.max() - times.min()).total_seconds() / 86400)


def _tails_in_days(tails_hours):
    """A template's tails (hours, as in data/fits/index.json) in the simulation time unit (days)."""
    return {
        state: {"threshold": t["threshold"] / 24.0, "probability": t["probability"],
                "excess_genpareto": {"shape": t["excess_genpareto"]["shape"],
                                     "scale": t["excess_genpareto"]["scale_h"] / 24.0}}
        for state, t in tails_hours.items()
    }


class NetworkGenerator:
    """
    Generator of realistic network duty-cycle time series.

    Parameters
    ----------
    templates : dict
        Detector name -> template name ("<run>_<detector>") for its UP/DOWN durations.
    start_gps : float
        GPS time of the first step; sets the local times of the weekly maintenance.
    duration_days : float
        Length of each realization in days.
    dt_seconds : float, optional
        Time step in seconds. By default 60.
    coordinates : dict or None, optional
        Detector name -> {"latitude": ..., "longitude": ...}, for detectors not in
        utils.detector_coordinates (or to override them).
    earthquakes : bool, optional
        Include earthquake-induced lock losses. By default True.
    earthquake_response : dict or None, optional
        Detector name -> (a, b_mag, c_logdist) for MagnitudeDependentTeleseismicActivity;
        required for detectors without a default response (anything but H1, L1, V1).
    earthquake_outage_model : dict or None, optional
        A fitted earthquake-outage model replacing data/earthquake_outage_model.json (outage
        lengths and the loss correlation between sites; e.g. one fitted on part of a run). The
        lengths of a detector on its own template use its model at that run's level; one on
        another's template (e.g. "E1": "o4a_L1") uses that detector's model at that run's level.
    earthquake_rate_per_day : float or None, optional
        Rate of catalog events; by default the number of events over the catalog's span
        (5.84 per day for the bundled 2025 M>=5 catalog).
    earthquake_catalog : str or None, optional
        Path to a USGS CSV catalog (columns time, latitude, longitude, mag) to draw events
        from, or the name of a past run (e.g. "o4b") for its shipped M>=5 catalog
        (data/earthquake_catalogs), for faithful instances of it; by default the bundled 2025
        M>=5 catalog.
    maintenance : bool, optional
        Include scheduled weekly maintenance. By default True.
    maintenance_schedule : dict or None, optional
        Detector name -> dict(timezone, weekday, hour, and either a fitted model (skip_probability,
        start_offset_h, duration_ln_h; see simulate_external.ScheduledMaintenance) or
        lognormal_mu and lognormal_sigma), for detectors without a default schedule or to replace
        one; a detector mapped to None has no maintenance. H1, L1 and V1 use their fitted models
        (data/maintenance_model.json), at their template run's level when running on their own
        template (e.g. "H1": "o4a_H1").
    planned_breaks : str, list of dict or None, optional
        Planned breaks (detectors held DOWN over known intervals): the name of a past run
        (e.g. "o2") for its known breaks, or a list of breaks as described in
        simulate_external.PlannedBreaks, e.g.
        [{"start_gps": ..., "end_gps": ..., "detectors": None, "restart": "down"}].
    use_empirical_tails : bool, optional
        Draw the rare longest outages (over 12 h) from the fitted tail (by default True): the
        template's probability of such an outage and a generalized Pareto excess fitted to all
        templates; the fitted mixtures underestimate the multi-day outages that dominate week-to-week
        variability.
    common_cause : dict, list of dict or None, optional
        {"rate_per_day": float, "hit_probability": {name: p}}, or a list of such processes
        (e.g. one per pair of detectors): random shocks that take down several detectors at
        once. None (the default) or {} for none: beyond chance, the coincident lock losses of past
        runs are earthquakes and scheduled exits confirmed in the logbooks (see scheduled_exits).
    shared_outages : str, dict or None, optional
        Shared outages: hours- to days-long outages that several detectors suffer together for a
        common environmental cause (e.g. high microseism from ocean storms keeping both LIGO sites
        down; simulate_external.SharedOutages). The name of a preset (see
        available_shared_outage_presets: a past run, e.g. "o4a", or "ligo" for O1-O4b pooled),
        or {"rate_per_day", "episode_model", "min_overlap_h", "detectors": [roles] or {name: role}};
        a preset's roles (H1, L1) apply to the network's detectors of the same name unless
        "detectors" maps them, e.g. {"E1": "H1", "E2": "L1"}. Episodes occur at the preset's rate
        (constant over a run) and are drawn from the fitted episode model. None (the default) for
        none.
    scheduled_exits : str, list of dict, dict or None, optional
        Scheduled exits from observing (calibration, commissioning blocks, ...; see
        duty_cycle.schedule), which are decided rather than random: the name of a past run
        (e.g. "o4b") for its own exits, a list of breaks as for planned_breaks (replayed as
        given), or {"profile": name or schedule.ScheduleProfile, "detectors": {name: profile
        detector}, "triggered": True} to draw new exits for every realization (e.g. for future
        runs; "detectors" defaults to the network's detectors that the profile knows). With a
        run's name or a profile, the triggered exits (taken because another detector was in a
        stochastic outage anyway) are drawn from the simulated outages of the other detectors at the
        run's or profile's rates with lengths from the fitted event shape
        (schedule.add_triggered_exits) instead of replayed; the other exits are replayed at
        their real times (a past run) or drawn from the fitted profile (ScheduleProfile). "triggered": False leaves
        the triggered exits out of a profile.
    conditions : str, dict or None, optional
        The name of a preset (see available_condition_presets; e.g. "o4b": a
        condition for the whole network and one per detector, with parameters drawn from their
        posterior for every realization; detectors of the preset that are not in the network are
        dropped). The presets were fitted jointly with the templates (exact likelihood), so a
        detector that uses the preset's own template (e.g. "o4b_H1" with "o4b") takes its
        template parameters from the same posterior sample as the conditions; other detectors
        draw from their template's posterior as usual, and, if the preset was fitted with work-hours
        clocks, their work-hours parameters too (unless work_hours gives them). A preset fitted with
        the shared outages in the data cannot be combined with shared_outages (they would be
        counted twice); one fitted with them censored warns without shared_outages. Or
        condition name -> {"detectors": [...], "scale_good_days", "scale_bad_days", "shape",
        "up_factor_bad", "down_factor_bad"}: slow GOOD/BAD processes, each covering the listed
        detectors (e.g. one for the whole network and one per detector). GOOD and BAD stretches
        have Weibull durations with the given scales (days) and common shape; while BAD, the
        covered detectors' UP durations are multiplied by up_factor_bad and their DOWN durations
        by down_factor_bad, relative to GOOD, with the overall factors normalized so that each
        detector keeps its template's duty factor and lock-loss rate. The parameter values can
        be left out here and given to draw_parameters instead (e.g. posterior draws).
    work_hours : dict or None, optional
        Detector name -> {"timezone" (default: work_hours.DETECTOR_TIMEZONES), "start_hour",
        "end_hour", "up_work", "up_weekend", "down_work", "down_weekend"}: the detector's lock
        and relock durations run on a clock whose rate is 1 on weekday nights, ``*_work`` during
        weekday working hours [start_hour, end_hour) local time and ``*_weekend`` on weekends,
        normalized to mean 1 over the span (see duty_cycle.work_hours). Values can be left out
        here and given to draw_parameters instead. None (the default): durations run on real time.
    """
    def __init__(
        self,
        templates,
        start_gps,
        duration_days,
        dt_seconds=60.0,
        coordinates=None,
        earthquakes=True,
        earthquake_response=None,
        earthquake_outage_model=None,
        earthquake_rate_per_day=None,
        earthquake_catalog=None,
        maintenance=True,
        maintenance_schedule=None,
        common_cause=None,
        use_empirical_tails=True,
        planned_breaks=None,
        conditions=None,
        scheduled_exits=None,
        shared_outages=None,
        work_hours=None,
    ):
        """Arguments as in the class docstring."""
        self.detectors = list(templates)
        self.template_names = dict(templates)
        self.templates = {name: load_template(t) for name, t in templates.items()}
        self.start_gps = float(start_gps)
        self.dt_seconds = float(dt_seconds)
        self.nmax = int(round(duration_days * 86400 / dt_seconds))
        self.coordinates = dict(detector_coordinates)
        if coordinates is not None:
            self.coordinates.update(coordinates)
        if earthquake_catalog is not None and not os.path.exists(earthquake_catalog) \
                and (CATALOG_DIR / f"{earthquake_catalog.lower()}_M5.csv").exists():
            earthquake_catalog = str(CATALOG_DIR / f"{earthquake_catalog.lower()}_M5.csv")
        if earthquake_rate_per_day is None:
            earthquake_rate_per_day = (
                DEFAULT_EARTHQUAKE_RATE_PER_DAY if earthquake_catalog is None
                else _catalog_rate_per_day(earthquake_catalog)
            )
        self.earthquake_rate_per_day = earthquake_rate_per_day

        if common_cause is None:
            common_cause = {}
        if isinstance(common_cause, dict):
            common_cause = [common_cause] if common_cause else []
        self.common_cause = {
            ("common_cause" if len(common_cause) == 1 else f"common_cause_{i + 1}"): c
            for i, c in enumerate(common_cause)
        }

        net = IndependentUpDownSegmentsNetworkSimulator(
            nmax=self.nmax, duration=self.nmax * self.dt_seconds / 86400, truncate_output=False,
        )
        net.initialize_network(
            components={
                name: functools.partial(
                    WeibullMixtureVLMC,
                    ncomponents_up=t["ncomponents_up"],
                    ncomponents_down=t["ncomponents_down"],
                    tails=_tails_in_days(t["tails"]) if use_empirical_tails else None,
                )
                for name, t in self.templates.items()
            },
            components_coords=self.coordinates,
        )
        disturbances, disturbed = {}, {}
        if earthquakes:
            kwargs = {"response": earthquake_response}
            if earthquake_outage_model is not None:
                kwargs["outage_table"] = earthquake_outage_model
            # Earthquake-outage lengths: the fitted model of each template's detector, at its run's level
            kwargs["outage_roles"] = {name: (template.rsplit("_", 1)[1], template.rsplit("_", 1)[0])
                                      for name, template in templates.items() if "_" in template}
            if earthquake_catalog is not None:
                kwargs["catalog_path"] = earthquake_catalog
            disturbances["earthquakes"] = functools.partial(MagnitudeDependentTeleseismicActivity, **kwargs)
            disturbed["earthquakes"] = self.detectors
        # Maintenance: the fitted model of each detector, at its template run's level when the
        # detector runs on its own template
        schedule = {}
        for name in ScheduledMaintenance.default_schedule:
            template = templates.get(name, "")
            run = template.rsplit("_", 1)[0] if template.endswith(f"_{name}") else None
            schedule[name] = ScheduledMaintenance.default_entry(name, run)
        if maintenance_schedule is not None:
            schedule.update(maintenance_schedule)
        maintained = [d for d in self.detectors if schedule.get(d) is not None]
        if maintenance and maintained:
            disturbances["maintenance"] = functools.partial(
                ScheduledMaintenance, schedule={d: schedule[d] for d in maintained}
            )
            disturbed["maintenance"] = maintained
        if isinstance(planned_breaks, str):
            planned_breaks = load_planned_breaks(planned_breaks)
        if planned_breaks:
            disturbances["planned_breaks"] = functools.partial(PlannedBreaks, breaks=planned_breaks)
            disturbed["planned_breaks"] = self.detectors
        self.schedule_profile, self.schedule_roles = None, None
        # Triggered exits: groups (schedule.load_triggered_exits), and network detector -> profile detector
        self.triggered_exits, self.triggered_roles, self.triggered_shape = [], {}, None
        self.last_triggered_exits = []  # (name, start_gps, end_gps) of the last sample's triggered exits
        if scheduled_exits is not None:
            fixed = []
            if isinstance(scheduled_exits, str):
                fixed = load_scheduled_exits(scheduled_exits, triggered=False)
                trig = load_triggered_exits(scheduled_exits)
                if trig["groups"]:
                    self.triggered_exits = trig["groups"]
                    self.triggered_shape = ExitShape.from_dict(trig["shape"])
                    self.triggered_roles = {d: d for d in self.detectors}
            elif isinstance(scheduled_exits, (ScheduleProfile, dict)):
                spec = scheduled_exits if isinstance(scheduled_exits, dict) else {"profile": scheduled_exits}
                if "align" in spec:
                    raise ValueError("scheduled_exits: 'align' was replaced by triggered exits ('triggered')")
                profile = spec["profile"]
                self.schedule_profile = profile if isinstance(profile, ScheduleProfile) else ScheduleProfile.load(profile)
                self.schedule_roles = spec.get("detectors") or {
                    d: d for d in self.detectors if d in self.schedule_profile.detectors}
                unknown = set(self.schedule_roles) - set(self.detectors)
                if unknown:
                    raise ValueError(f"scheduled_exits maps unknown detectors {sorted(unknown)}")
                if spec.get("triggered", True):
                    self.triggered_exits = list(self.schedule_profile.triggered)
                    self.triggered_shape = self.schedule_profile.shape
                    self.triggered_roles = {n: r for n, r in self.schedule_roles.items() if r is not None}
            else:
                fixed = list(scheduled_exits)
            disturbances["scheduled_exits"] = functools.partial(PlannedBreaks, breaks=fixed)
            disturbed["scheduled_exits"] = self.detectors
        self.shared_outages = None
        if shared_outages is not None:
            spec = load_shared_outages(shared_outages) if isinstance(shared_outages, str) else dict(shared_outages)
            roles = spec.get("detectors") or []
            roles = dict(roles) if isinstance(roles, dict) else {d: d for d in roles if d in self.detectors}
            unknown = set(roles) - set(self.detectors)
            if unknown:
                raise ValueError(f"shared_outages maps unknown detectors {sorted(unknown)}")
            if "episodes" in spec or "month_weights" in spec:
                raise ValueError("shared_outages: observed episodes are no longer resampled; give a fitted "
                                 "'episode_model' (see data/shared_outages.json)")
            if roles and spec.get("episode_model"):
                self.shared_outages = {"rate": spec["rate_per_day"]}
                disturbances["shared_outages"] = functools.partial(
                    SharedOutages, model=spec["episode_model"], roles=roles,
                    min_overlap_h=spec.get("min_overlap_h", 4.0))
                disturbed["shared_outages"] = list(roles)
        for name, c in self.common_cause.items():
            disturbances[name] = functools.partial(CommonCauseDisturbance, hit_probability=c["hit_probability"])
            disturbed[name] = [d for d in c["hit_probability"] if d in self.detectors]
        self.work_hours, self.work_grids = {}, {}
        for name, spec in (work_hours or {}).items():
            if name not in self.detectors:
                raise ValueError(f"work_hours given for unknown detector {name}")
            spec = dict(spec)
            tz = spec.pop("timezone", None) or DETECTOR_TIMEZONES.get(name)
            if tz is None:
                raise ValueError(f"No time zone known for {name}; give work_hours[{name!r}]['timezone']")
            self.work_hours[name] = spec
            self.work_grids[name] = LocalTimeGrid(self.start_gps, self.dt_seconds, self.nmax, tz)
        self.condition_samples = None
        # Detectors whose template (and work-hours) parameters come from the condition preset's joint samples
        self.joint_template_detectors = []
        self.preset_work_hours = []
        if isinstance(conditions, str):
            preset = load_condition_preset(conditions)
            self.condition_samples = preset["samples"]
            self.joint_template_detectors = [
                name for name, t in preset["templates"].items()
                if self.template_names.get(name) == t
                and any(c.startswith(f"{name}:") for c in self.condition_samples.columns)
            ]
            config = preset["fit_config"]
            if config["shared_outages_in_data"] and self.shared_outages is not None:
                raise ValueError(f"The condition preset {conditions} was fitted with the shared outages in the data; "
                                 "use it without shared_outages")
            if not config["shared_outages_in_data"] and self.shared_outages is None:
                warnings.warn(f"The condition preset {conditions} was fitted with the shared outages censored; "
                              "without shared_outages the realizations lack them")
            # Work-hours clocks of the preset's own sample, for the detectors on its templates
            self.preset_work_hours = [
                name for name in self.joint_template_detectors
                if all(f"wh_{name}:{k}" in self.condition_samples.columns for k in WORK_HOURS_KEYS)
            ]
            for name in self.preset_work_hours:
                if name not in self.work_hours:
                    self.work_hours[name] = {}
                    self.work_grids[name] = LocalTimeGrid(self.start_gps, self.dt_seconds, self.nmax,
                                                          DETECTOR_TIMEZONES[name])
            conditions = {
                name: {"detectors": [d for d in members if d in self.detectors]}
                for name, members in preset["conditions"].items()
                if any(d in self.detectors for d in members)
            }
        self.conditions = {name: dict(c) for name, c in (conditions or {}).items()}
        for name, condition in self.conditions.items():
            if name in disturbances:
                raise ValueError(f"Condition name {name} clashes with a disturbance")
            unknown = set(condition["detectors"]) - set(self.detectors)
            if unknown:
                raise ValueError(f"Condition {name} covers unknown detectors {sorted(unknown)}")
            disturbances[name] = WeibullCondition
            disturbed[name] = list(condition["detectors"])
        net.initialize_disturbances(disturbances, disturbed)
        if earthquakes:
            # Durations are in days: 3.5 km/s surface waves
            net.disturbances["earthquakes"].wave_speed_km_per_dt = 3.5 * 86400
        for name in ("maintenance", "planned_breaks", "scheduled_exits"):
            if name in net.disturbances:
                net.disturbances[name].start_gps = self.start_gps
        self.network = net

    CONDITION_KEYS = ("scale_good_days", "scale_bad_days", "shape", "up_factor_bad", "down_factor_bad")

    def draw_parameters(self, rng, conditions=None, work_hours=None):
        """
        Draw a parameter vector: posterior samples for the detectors, fixed rates for disturbances.

        Parameters
        ----------
        rng : np.random.Generator
        conditions : dict or None, optional
            Condition name -> {key: value} overriding the condition parameters given at
            construction or drawn from a preset (keys as in the conditions argument of the
            constructor).
        work_hours : dict or None, optional
            Detector name -> {key: value} overriding the work-hours parameters (sets the
            simulator's clocks for the next simulation).
        """
        row = None
        if self.condition_samples is not None and self.conditions:
            row = self.condition_samples.iloc[rng.integers(len(self.condition_samples))]
        clocks = {}
        for name, spec in self.work_hours.items():
            w = dict(spec)
            if row is not None and name in self.preset_work_hours:
                w = {**{k: float(row[f"wh_{name}:{k}"]) for k in WORK_HOURS_KEYS}, **w}
            w.update((work_hours or {}).get(name, {}))
            missing = [k for k in WORK_HOURS_KEYS if k not in w]
            if missing:
                raise ValueError(f"work_hours of {name} have no value for {missing}")
            g = self.work_grids[name]
            clocks[name] = {
                state: g.clock(g.rates(w["start_hour"], w["end_hour"], w[f"{state}_work"], w[f"{state}_weekend"]))
                for state in ("up", "down")
            }
        self.network.clocks = clocks
        values = {}
        for name, t in self.templates.items():
            if row is not None and name in self.joint_template_detectors:
                # Joint preset: the template parameters of the same posterior sample as the conditions
                trow = pd.Series({c.split(":", 1)[1]: row[c] for c in row.index if c.startswith(f"{name}:")})
            else:
                trow = t["posterior"].iloc[rng.integers(len(t["posterior"]))]
            for param, value in trow.items():
                if param.startswith(("scale_up", "scale_down", "initial_deadtime")):
                    value = value / 24.0  # hours -> days
                values[f"{param}^{name}"] = value
        values["rate^earthquakes"] = self.earthquake_rate_per_day
        for name, c in self.common_cause.items():
            values[f"rate^{name}"] = c["rate_per_day"]
        if self.shared_outages is not None:
            values["rate^shared_outages"] = self.shared_outages["rate"]
        for name, condition in self.conditions.items():
            c = dict(condition)
            if row is not None:
                c.update({k: float(row[f"{name}:{k}"]) for k in self.CONDITION_KEYS})
            c.update((conditions or {}).get(name, {}))
            missing = [k for k in self.CONDITION_KEYS if k not in c]
            if missing:
                raise ValueError(f"Condition {name} has no value for {missing}")
            values.update({
                f"scale_up^{name}": c["scale_good_days"], f"shape_up^{name}": c["shape"],
                f"initial_deadtime_up^{name}": 0.0,
                f"scale_down^{name}": c["scale_bad_days"], f"shape_down^{name}": c["shape"],
                f"initial_deadtime_down^{name}": 0.0,
                f"up_factor_bad^{name}": c["up_factor_bad"], f"down_factor_bad^{name}": c["down_factor_bad"],
            })
        return [values[n] for n in self.network.param_names]

    def sample(self, seed=None, conditions=None, work_hours=None):
        """
        Simulate one realization.

        Parameters
        ----------
        seed : int, np.random.SeedSequence or None, optional
        conditions : dict or None, optional
            Overrides of the condition parameters, see draw_parameters.
        work_hours : dict or None, optional
            Overrides of the work-hours parameters, see draw_parameters.

        Returns
        -------
        realization : dict
            Detector (and disturbance) name -> state array of length nmax, one step per dt_seconds.
        """
        rng = np.random.default_rng(seed)
        self.network.set_rng(rng)
        if self.schedule_profile is not None:
            self.network.disturbances["scheduled_exits"].breaks = self.schedule_profile.draw(
                self.schedule_roles, self.start_gps, self.nmax * self.dt_seconds / 86400, rng)
        out = self.network.simulate_duty_cycle(self.draw_parameters(rng, conditions, work_hours))
        self.last_triggered_exits = []
        if self.triggered_exits:
            # Exits taken while another detector is in a stochastic outage (not one that starts in its
            # maintenance, a planned break or a scheduled exit), drawn from the simulated outages
            scheduled = getattr(self.network, "_scheduled_intervals", {})
            stochastic = {d: stochastic_outages(out[d] != _UP, scheduled.get(d, [])) for d in self.detectors}
            added = add_triggered_exits(out, stochastic, self.triggered_exits, self.triggered_shape,
                                        self.triggered_roles, self.dt_seconds / 86400, rng)
            for name, i, j in added:
                out["scheduled_exits"][i:j] = _UP
            self.last_triggered_exits = [(name, self.start_gps + i * self.dt_seconds, self.start_gps + j * self.dt_seconds)
                                         for name, i, j in added]
        return out

    def sample_segments(self, seed=None, conditions=None, work_hours=None):
        """
        Simulate one realization as GWOSC-style UP segment lists (arguments as in sample).

        Returns
        -------
        segments : dict
            Detector name -> array of shape (n, 2) with GPS [start, end) of each UP segment.
        """
        realization = self.sample(seed, conditions, work_hours)
        return {
            name: convert_state_bit_timeseries_to_up_segments(realization[name], self.dt_seconds, self.start_gps)
            for name in self.detectors
        }
