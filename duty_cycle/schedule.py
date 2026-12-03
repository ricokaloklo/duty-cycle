"""
Scheduled exits from observing: planned activities (calibration measurements, commissioning
blocks, ...) that take detectors out of observing at a scheduled time, often at several
sites at once. They are decided by people rather than random, so they are not part of the
stochastic lock model: the template fits treat them as interruptions, and simulations add
them as fixed outages. The exits of past runs are lock ends that the logbooks confirm, event by
event, as intentional drops from observing (data/scheduled_exits.json).

Some exits are taken because another detector is down anyway ("triggered" exits): exit events
(one detector, or several leaving together within 10 min) that start while a detector outside the
event is in a stochastic outage (a lock loss or an earthquake outage, not maintenance, a planned
break or its own exit). Their timing follows the other detector's outages, which are random, so
simulations draw them anew: for each group of detectors that left together, while all of them
are observing and another detector is in a stochastic outage, the group leaves observing at a
constant rate (events per day of such time), with lengths and offsets from the fitted event shape
(data/triggered_exits.json; add_triggered_exits).

Event shape (ExitShape, fitted by maximum likelihood): per detector, exit lengths from a mixture of
one or two lognormals; the lengths of detectors leaving together are correlated through a Gaussian
copula (one coefficient); the detectors after the first leave after an exponential delay.

- find_scheduled_exits detects them in a timeline: lock ends within a tolerance of the
  half hour (UTC), outside the weekly maintenance windows; find_coordinated_exits finds
  lock ends at several sites within ten minutes of each other (candidates only).
- load_scheduled_exits gives those of a past run, e.g. for new instances of that run (all
  of them, or without the triggered ones, which load_triggered_exits describes).
- ScheduleProfile is a fitted generative model of the exits for future runs: weekly slots
  (recurring appointments at a weekday and local time, with a distribution over which detectors
  leave in a given week, none if it does not take place, and their own lengths), a
  background of other exits (Poisson rate, weekday and hour distributions, detector sets), the
  event shape, and the triggered-exit rates. Nothing is copied from observed events.
"""
import json
import pathlib

import numpy as np

from .utils import datetime_to_gps, gps_to_datetime, read_json

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
EXITS_FILE = DATA_DIR / "scheduled_exits.json"
TRIGGERED_FILE = DATA_DIR / "triggered_exits.json"
PROFILE_DIR = DATA_DIR / "schedule_profiles"
WEEK_S = 7 * 86400.0


def find_scheduled_exits(starts, ends, tolerance_s=30.0, period_s=1800.0, exclude_windows=None):
    """
    Candidate scheduled exits: lock ends within tolerance_s of a multiple of period_s in UTC.
    Only the logbooks decide which candidates are exits.

    Parameters
    ----------
    starts, ends : array_like
        GPS start and end times of the UP segments (with short gaps already bridged, see
        utils.load_timeline).
    tolerance_s : float, optional
        Largest offset from the half hour. By default 30 s; random lock losses fall within it
        with probability 2 tolerance_s / period_s (3.3%), so a few random losses are caught too.
    period_s : float, optional
        Spacing of the scheduled times, by default 1800 s (on the hour and half hour).
    exclude_windows : array_like of shape (n, 2) or None, optional
        GPS windows (e.g. the weekly maintenance) whose lock ends are not counted.

    Returns
    -------
    exits : np.ndarray of shape (n, 2)
        GPS time each exit started (end of the UP segment) and ended (start of the next one).
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    t, back = ends[:-1], starts[1:]
    seconds = np.array([(lambda d: d.minute * 60 + d.second + d.microsecond * 1e-6)(gps_to_datetime(x)) for x in t])
    offset = np.abs((seconds + period_s / 2) % period_s - period_s / 2)
    keep = offset <= tolerance_s
    if exclude_windows is not None and len(exclude_windows):
        w = np.asarray(exclude_windows, dtype=float)
        inside = np.any((t[:, None] >= w[:, 0]) & (t[:, None] <= w[:, 1]), axis=1)
        keep &= ~inside
    return np.stack([t[keep], back[keep]], axis=1)


def find_coordinated_exits(ends, window_s=600.0, exclude=None):
    """
    Candidate coordinated exits: lock ends at different detectors within window_s of each other
    (e.g. calibration or commissioning taken at several sites together, often a few minutes
    apart). Lock ends near an earthquake should be excluded. Only the logbooks decide which
    candidates are exits: in O1-O4b about 60% of these candidates were confirmed as planned, the
    rest being lock losses and chance coincidences.

    Parameters
    ----------
    ends : dict
        Detector -> GPS times of its lock ends.
    window_s : float, optional
        Largest time difference, by default 600 s.
    exclude : dict or None, optional
        Detector -> boolean mask of lock ends to ignore (e.g. near an earthquake arrival, or in
        a maintenance window).

    Returns
    -------
    coordinated : dict
        Detector -> boolean mask of its lock ends within window_s of another detector's.
    """
    ends = {d: np.asarray(t, dtype=float) for d, t in ends.items()}
    usable = {d: ~np.asarray(exclude[d]) if exclude and d in exclude else np.ones(len(t), bool) for d, t in ends.items()}
    out = {d: np.zeros(len(t), bool) for d, t in ends.items()}
    for a in ends:
        for b in ends:
            if a == b or not usable[b].any():
                continue
            other = np.sort(ends[b][usable[b]])
            i = np.searchsorted(other, ends[a])
            left, right = other[np.clip(i - 1, 0, len(other) - 1)], other[np.clip(i, 0, len(other) - 1)]
            near = np.minimum(np.abs(left - ends[a]), np.abs(right - ends[a])) <= window_s
            out[a] |= near & usable[a]
    return out


def load_scheduled_exits(run, triggered=True):
    """
    Scheduled exits of a past run, as breaks for simulate_external.PlannedBreaks.

    Parameters
    ----------
    run : str
    triggered : bool, optional
        Include the triggered exits (taken while another detector was in a stochastic outage;
        see load_triggered_exits). True (the default) gives all the run's exits, as the fits
        treat them; False only those whose timing does not depend on the other detectors, to be
        replayed at their real times while the triggered ones are drawn anew.

    Returns
    -------
    breaks : list of dict
        {"detectors": {name: [start_gps, end_gps]}, "restart": "up"} per exit; empty if the
        run has none listed.
    """
    if not EXITS_FILE.exists():
        return []
    exits = read_json(EXITS_FILE).get(run.lower(), {})
    skip = {}
    if not triggered:
        for group in load_triggered_exits(run)["groups"]:
            for ev in group["exits"]:
                for det, (a, _) in ev.items():
                    skip.setdefault(det, set()).add(round(a, 3))
    return [{"detectors": {det: list(span)}, "restart": "up"} for det, spans in exits.items() for span in spans
            if round(span[0], 3) not in skip.get(det, ())]


def load_triggered_exits(run):
    """
    Triggered exits of a past run: {"groups": [...], "shape": {...}}. Groups {"detectors": [...],
    "partners": [...], "rate_per_day", "n", "exposure_days", "exits"}, one per set of detectors
    that left together: the rate is the maximum-likelihood Poisson rate n / exposure (exposure:
    time all the group's detectors were observing while at least one partner was in a stochastic
    outage); "exits" are the observed ones as {det: [start_gps, end_gps]} (to leave them out of a
    replay). "shape": the run's fitted event shape (ExitShape). Empty groups if none are listed.
    """
    if not TRIGGERED_FILE.exists():
        return {"groups": [], "shape": None}
    return read_json(TRIGGERED_FILE).get(run.lower(), {"groups": [], "shape": None})


def stochastic_outages(state, scheduled):
    """
    DOWN steps that belong to stochastic outages: outages that do not start inside one of the
    detector's scheduled intervals (maintenance, planned breaks, scheduled exits), without the
    steps inside such intervals (a decided outage that begins while the detector is already down
    in a simulation is still decided; in real timelines, decided outages start from observing).

    Parameters
    ----------
    state : array of bool
        True while DOWN, one entry per step.
    scheduled : list of (start_step, end_step, ...)
        The detector's scheduled intervals.

    Returns
    -------
    mask : array of bool
    """
    down = np.asarray(state, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, down.astype(np.int8), 0]))
    starts, ends = edges[::2], edges[1::2]
    if len(starts) == 0:
        return np.zeros(len(down), bool)
    forced = np.zeros(len(down) + 1, np.int64)
    for iv in scheduled:
        forced[max(int(iv[0]), 0)] += 1
        forced[min(int(iv[1]), len(down))] -= 1
    in_sched = np.cumsum(forced)[:-1] > 0
    mask = np.zeros(len(down), bool)
    for a, b in zip(starts, ends):
        if not in_sched[a]:
            mask[a:b] = True
    return mask & ~in_sched


class ExitShape:
    """
    Fitted shape of exit events: lengths, their correlation within an event, and offsets.

    Parameters
    ----------
    lengths_ln_s : dict
        Detector (role) -> {"weights", "mu", "sigma"}: mixture of lognormals of the length in
        seconds (mu and sigma of the log length).
    length_correlation : float
        Gaussian-copula correlation of the lengths of detectors leaving together.
    offset_mean_s : float
        Mean of the exponential delay of the detectors after the first in an event.
    """
    def __init__(self, lengths_ln_s, length_correlation=0.0, offset_mean_s=60.0):
        """Arguments as in the class docstring."""
        self.lengths_ln_s = dict(lengths_ln_s)
        self.length_correlation = float(length_correlation)
        self.offset_mean_s = float(offset_mean_s)

    @classmethod
    def from_dict(cls, d):
        """An ExitShape from its dict form (as in the profiles and data/triggered_exits.json)."""
        return cls(d["lengths_ln_s"], d.get("length_correlation", 0.0), d.get("offset_mean_s", 60.0))

    def to_dict(self):
        """The dict form of this shape."""
        return {"lengths_ln_s": self.lengths_ln_s, "length_correlation": self.length_correlation,
                "offset_mean_s": self.offset_mean_s}

    @staticmethod
    def length_from_normal(model, z):
        """Length (s) whose CDF value under the lognormal mixture is Phi(z)."""
        from scipy import optimize, stats
        w, mu, sd = (np.asarray(model[k], float) for k in ("weights", "mu", "sigma"))
        if len(w) == 1:
            return float(np.exp(mu[0] + sd[0] * z))
        u = stats.norm.cdf(z)
        f = lambda y: np.sum(w * stats.norm.cdf(y, mu, sd)) - u  # noqa: E731
        return float(np.exp(optimize.brentq(f, np.min(mu - 12 * sd), np.max(mu + 12 * sd))))

    def draw(self, roles, rng, lengths=None):
        """
        {name: (offset_s, length_s)} for detectors leaving together; roles: {name: role}.
        lengths: one length model for all of them (e.g. a slot's); by default each detector's
        own. The first detector (in random order) leaves at offset 0, the others after
        exponential delays.
        """
        names = list(roles)
        n = len(names)
        rho = self.length_correlation if n > 1 else 0.0
        z = np.sqrt(1 - rho) * rng.standard_normal(n) + np.sqrt(rho) * rng.standard_normal()
        out = {}
        for rank, k in enumerate(rng.permutation(n)):
            name = names[k]
            model = lengths if lengths is not None else self.lengths_ln_s[roles[name]]
            offset = 0.0 if rank == 0 else float(rng.exponential(self.offset_mean_s))
            out[name] = (offset, self.length_from_normal(model, z[k]))
        return out


def add_triggered_exits(states, stochastic, triggered, shape, roles, dt_days, rng):
    """
    Draw triggered exits into simulated series. For each group (a set of detectors that left
    together), a Poisson process of rate rate_per_day over the steps where all its detectors are
    UP and at least one partner is in a stochastic outage; in time order, an event at a step
    where they are all still UP takes them out of observing with lengths and offsets drawn from
    the fitted event shape (held DOWN; afterwards the series go on as simulated). Events at steps
    where an earlier triggered exit already holds one of them DOWN are dropped, so the rate
    applies to observing time only. Triggered exits do not trigger others.

    Parameters
    ----------
    states : dict
        Detector -> state array (modified in place: _DOWN during the exits).
    stochastic : dict
        Detector -> bool array, True in its stochastic outages (stochastic_outages).
    triggered : list of dict
        Groups {"detectors": [profile detectors], "partners": [profile detectors], "rate_per_day"}.
    shape : ExitShape
    roles : dict
        Detector of the network -> profile detector; a group applies to the network's detectors
        with its roles (all of them must be present), its partners to the others with a partner's
        role.
    dt_days : float
        Step length in days.
    rng : np.random.Generator

    Returns
    -------
    exits : list of (detector, start_step, end_step)
    """
    from . import _DOWN, _UP
    by_role = {}
    for name, role in roles.items():
        by_role.setdefault(role, []).append(name)
    out = []
    for group in triggered:
        if group.get("rate_per_day", 0.0) <= 0:
            continue
        if any(role not in by_role for role in group["detectors"]):
            continue
        members = {name: role for role in group["detectors"] for name in by_role[role]}
        partners = [o for role in group["partners"] for o in by_role.get(role, []) if o not in members]
        if not partners:
            continue
        exposed = np.all([states[m] == _UP for m in members], axis=0) & np.any([stochastic[o] for o in partners], axis=0)
        steps = np.flatnonzero(exposed)
        if len(steps) == 0:
            continue
        n = rng.poisson(group["rate_per_day"] * len(steps) * dt_days)
        for k in np.sort(rng.choice(steps, size=n)):
            if any(states[m][k] != _UP for m in members):
                continue
            for name, (offset, length) in shape.draw(members, rng).items():
                i = min(k + int(round(offset / 86400.0 / dt_days)), len(states[name]))
                j = min(i + max(int(round(length / 86400.0 / dt_days)), 1), len(states[name]))
                if i < j:
                    states[name][i:j] = _DOWN
                    out.append((name, int(i), int(j)))
    return out


def available_schedule_profiles():
    """Names of the shipped schedule profiles (data/schedule_profiles), e.g. ["o3a", "o3b", "o4b"]."""
    return sorted(p.stem for p in PROFILE_DIR.glob("*.json")) if PROFILE_DIR.exists() else []


class ScheduleProfile:
    """
    Fitted generative model of the scheduled exits of past runs, to draw them for new runs.

    Parameters
    ----------
    detectors : list of str
        Detectors (roles) the profile was fitted on.
    background : dict
        Exits outside the weekly slots (and not triggered): {"rate_per_week" (Poisson),
        "weekday_p" (7 probabilities, Monday first, UTC), "hour_utc_p" (24), "half_hour_p"
        (probability that an exit starts on the full or half hour, else uniformly within the
        hour), "sets" ({"H1+L1": p, ...}: which detectors leave together)}.
    slots : list of dict
        Weekly appointments {"timezone", "weekday" (local, Monday = 0), "time_s" (local seconds
        after midnight), "sd_s" (spread of the start), "sets" ({"H1+L1": p, ...; "": p}: which
        detectors leave in a given week, "" for none: the slot does not take place), "p_week"
        (1 - sets[""]), "lengths_ln_s" (one lognormal mixture for its exits)}.
    shape : ExitShape or dict
        Lengths of the background and triggered exits per detector, their correlation within an
        event, and the offsets.
    triggered : list of dict or None, optional
        Groups of triggered exits {"detectors", "partners", "rate_per_day", ...} (see
        load_triggered_exits and add_triggered_exits).
    notes : str, optional
    """
    def __init__(self, detectors, background, slots, shape, triggered=None, notes=""):
        """Arguments as in the class docstring."""
        self.detectors = list(detectors)
        self.background = dict(background)
        self.slots = list(slots)
        self.shape = shape if isinstance(shape, ExitShape) else ExitShape.from_dict(shape)
        self.triggered = list(triggered or [])
        self.notes = notes

    @property
    def rate_per_week(self):
        """Mean number of exit events per week (background and slots), without triggered exits."""
        return self.background["rate_per_week"] + sum(s["p_week"] for s in self.slots)

    def to_dict(self):
        """The dict form of this profile (as in data/schedule_profiles)."""
        return {"detectors": self.detectors, "notes": self.notes, "background": self.background,
                "slots": self.slots, "shape": self.shape.to_dict(), "triggered": self.triggered}

    def to_json(self, path):
        """Write the profile to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_dict(cls, d):
        """A profile from its dict form."""
        return cls(d["detectors"], d["background"], d["slots"], d["shape"], d.get("triggered"), d.get("notes", ""))

    @classmethod
    def load(cls, name_or_path):
        """A shipped profile by name (e.g. "o4b") or a profile JSON file."""
        path = pathlib.Path(name_or_path)
        if not path.suffix:
            path = PROFILE_DIR / f"{name_or_path}.json"
        return cls.from_dict(read_json(path))

    def draw(self, detectors, start_gps, duration_days, rng):
        """
        Draw scheduled exits for a new run.

        Parameters
        ----------
        detectors : dict
            Detector of the new network -> detector of the profile whose exits it follows
            (e.g. {"H1": "H1", "E1": "L1"}); detectors mapped to None have no exits.
        start_gps, duration_days : float
            Span of the new run.
        rng : np.random.Generator

        Returns
        -------
        breaks : list of dict
            For simulate_external.PlannedBreaks: {"detectors": {name: [start_gps, end_gps]},
            "restart": "up"} per exit.
        """
        import datetime as dt
        from zoneinfo import ZoneInfo
        roles = {n: r for n, r in detectors.items() if r is not None}
        by_role = {}
        for name, role in roles.items():
            by_role.setdefault(role, []).append(name)
        end_gps = start_gps + duration_days * 86400
        breaks = []

        def add(t, names, lengths=None):
            """Exits of the named detectors for an event at GPS t, with the event shape."""
            for name, (offset, length) in self.shape.draw({n: roles[n] for n in names}, rng, lengths).items():
                if start_gps <= t + offset < end_gps:
                    breaks.append({"detectors": {name: [t + offset, t + offset + length]}, "restart": "up"})

        # Weekly slots, at their local time
        for slot in self.slots:
            tz = ZoneInfo(slot["timezone"])
            day = gps_to_datetime(start_gps).astimezone(tz).date()
            day -= dt.timedelta(days=day.weekday())
            while True:
                d = day + dt.timedelta(days=slot["weekday"])
                local = dt.datetime(d.year, d.month, d.day, tzinfo=tz) + dt.timedelta(seconds=slot["time_s"])
                t = float(datetime_to_gps(local.astimezone(dt.timezone.utc)))
                if t > end_gps:
                    break
                day += dt.timedelta(days=7)
                if t < start_gps:
                    continue
                keys = list(slot["sets"])
                p = np.array([slot["sets"][k] for k in keys], float)
                key = keys[rng.choice(len(keys), p=p / p.sum())]
                names = [n for role in key.split("+") if role for n in by_role.get(role, [])]
                if names:
                    add(t + rng.normal(0.0, slot["sd_s"]), names, slot["lengths_ln_s"])
        # Background: Poisson number of events, each at a weekday and UTC hour of a random week
        bg = self.background
        sets = list(bg["sets"])
        p_sets = np.array([bg["sets"][k] for k in sets], float)
        first = gps_to_datetime(start_gps)
        week0 = start_gps - (first.weekday() * 86400 + first.hour * 3600 + first.minute * 60 + first.second
                             + first.microsecond * 1e-6)
        nw = int(np.ceil((end_gps - week0) / WEEK_S))
        for _ in range(rng.poisson(bg["rate_per_week"] * duration_days / 7.0)):
            while True:
                wd = rng.choice(7, p=bg["weekday_p"])
                hr = rng.choice(24, p=bg["hour_utc_p"])
                sec = float(rng.choice([0.0, 1800.0])) if rng.random() < bg["half_hour_p"] else rng.uniform(0, 3600)
                t = week0 + rng.integers(nw) * WEEK_S + wd * 86400 + hr * 3600 + sec
                if start_gps <= t < end_gps:
                    break
            names = [n for role in sets[rng.choice(len(sets), p=p_sets / p_sets.sum())].split("+")
                     for n in by_role.get(role, [])]
            if names:
                add(t, names)
        return breaks
