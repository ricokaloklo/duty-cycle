"""
Scheduled exits from observing: planned activities (calibration measurements, commissioning
blocks, ...) that take detectors out of observing at a scheduled time, often at several
sites at once. They are decided by people rather than random, so they are not part of the
stochastic lock model: the template fits treat them as interruptions, and simulations add
them as fixed outages.

- find_scheduled_exits detects them in a timeline: lock ends within a tolerance of the
  half hour (UTC), outside the weekly maintenance windows; find_coordinated_exits finds
  those taken at several sites together (lock ends within ten minutes of each other).
- load_scheduled_exits gives those of a past run (data/scheduled_exits.json), e.g. for new
  instances of that run.
- ScheduleProfile resamples the exits of past runs for future runs: network events (exits
  at several detectors within a few minutes count as one event), each keeping its weekday,
  UTC time, the detectors it took out and how long each stayed out.
"""
import json
import pathlib

import numpy as np

from .utils import gps_to_datetime

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
EXITS_FILE = DATA_DIR / "scheduled_exits.json"
PROFILE_DIR = DATA_DIR / "schedule_profiles"
WEEK_S = 7 * 86400.0


def find_scheduled_exits(starts, ends, tolerance_s=30.0, period_s=1800.0, exclude_windows=None):
    """
    Lock ends that look scheduled: within tolerance_s of a multiple of period_s in UTC.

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
    Lock ends at different detectors within window_s of each other: exits coordinated between
    sites (calibration measurements or commissioning taken together, often a few minutes
    apart). Apart from earthquakes, whose lock ends should be excluded, the coincident lock
    ends of the LIGO-Virgo network in O4 checked in the logbooks were all such decisions; the
    few chance coincidences of random losses (~2 window_s / mean time between losses) are
    caught too.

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
        Detector -> boolean mask of its lock ends that are coordinated with another detector's.
    """
    ends = {d: np.asarray(t, dtype=float) for d, t in ends.items()}
    usable = {d: ~np.asarray(exclude[d]) if exclude and d in exclude else np.ones(len(t), bool) for d, t in ends.items()}
    out = {d: np.zeros(len(t), bool) for d, t in ends.items()}
    for a in ends:
        for b in ends:
            if a == b or not usable[b].any():
                continue
            other = np.sort(ends[b][usable[b]])
            i = np.clip(np.searchsorted(other, ends[a]), 1, max(len(other) - 1, 1))
            near = np.minimum(np.abs(other[i] - ends[a]), np.abs(other[i - 1] - ends[a])) <= window_s
            out[a] |= near & usable[a]
    return out


def load_scheduled_exits(run):
    """
    Scheduled exits of a past run, as breaks for simulate_external.PlannedBreaks.

    Returns
    -------
    breaks : list of dict
        {"detectors": {name: [start_gps, end_gps]}, "restart": "up"} per exit; empty if the
        run has none listed.
    """
    if not EXITS_FILE.exists():
        return []
    exits = json.load(open(EXITS_FILE)).get(run.lower(), {})
    return [{"detectors": {det: list(span)}, "restart": "up"} for det, spans in exits.items() for span in spans]


def available_schedule_profiles():
    return sorted(p.stem for p in PROFILE_DIR.glob("*.json")) if PROFILE_DIR.exists() else []


class ScheduleProfile:
    """
    Empirical profile of scheduled exits, resampled for new runs.

    Parameters
    ----------
    events : list of dict
        Each {"weekday": 0-6 (Monday = 0, UTC), "time_s": seconds after 00:00 UTC,
        "durations_s": {detector: seconds out of observing}}.
    rate_per_week : float
        Mean number of events per week.
    detectors : list of str
        Detectors the profile was built from.
    alignment : dict or None, optional
        {detector: {other: odds ratio}}: exits of one detector alone are taken preferentially
        while another detector is down (deferrable work done during the other site's outage),
        measured as the odds ratio of the other being down at the exit against the same hour of
        the week; see align.
    """
    def __init__(self, events, rate_per_week, detectors, notes="", alignment=None):
        self.events = list(events)
        self.rate_per_week = float(rate_per_week)
        self.detectors = list(detectors)
        self.notes = notes
        self.alignment = dict(alignment or {})

    @classmethod
    def from_exits(cls, runs, join_s=300.0, up_fraction=None, notes=""):
        """
        Build a profile from detected exits.

        Parameters
        ----------
        runs : list of (exits, span)
            exits: {detector: array of (start_gps, end_gps)} for one run; span: (gps_start,
            gps_end) of that run.
        join_s : float, optional
            Exits at different detectors starting within join_s are one network event.
        up_fraction : list of float or None, optional
            Fraction of each run's time the detectors were observing (and so could be taken
            out). The observed rate is divided by it, since an exit can only be seen while
            observing. By default 1.
        """
        events, weeks, detectors = [], 0.0, set()
        for i, (exits, (gps_start, gps_end)) in enumerate(runs):
            rows = sorted((float(a), float(b), det) for det, spans in exits.items() for a, b in spans)
            detectors |= set(exits)
            n_before = len(events)
            current = None
            for a, b, det in rows:
                if current is None or a - current["start"] > join_s or det in current["durations_s"]:
                    current = {"start": a, "durations_s": {}}
                    events.append(current)
                current["durations_s"][det] = b - a
            weight = 1.0 / (up_fraction[i] if up_fraction is not None else 1.0)
            for ev in events[n_before:]:
                ev["weight"] = weight
            weeks += (gps_end - gps_start) / WEEK_S
        out = []
        for ev in events:
            when = gps_to_datetime(ev["start"])
            out.append({"weekday": when.weekday(), "time_s": when.hour * 3600 + when.minute * 60 + when.second,
                        "durations_s": ev["durations_s"], "weight": ev["weight"]})
        rate = sum(ev["weight"] for ev in out) / weeks
        return cls(out, rate, sorted(detectors), notes)

    def to_json(self, path):
        json.dump({"rate_per_week": self.rate_per_week, "detectors": self.detectors, "notes": self.notes,
                   "alignment": self.alignment, "events": self.events}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, name_or_path):
        path = pathlib.Path(name_or_path)
        if not path.suffix:
            path = PROFILE_DIR / f"{name_or_path}.json"
        d = json.load(open(path))
        return cls(d["events"], d["rate_per_week"], d["detectors"], d.get("notes", ""), d.get("alignment"))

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
            "restart": "up"} per event, also carrying the event's "slot" (seconds after Monday
            00:00 UTC) and "roles" (name -> profile detector) for align.
        """
        roles = {}
        for name, role in detectors.items():
            if role is not None:
                roles.setdefault(role, []).append(name)
        first = gps_to_datetime(start_gps)
        # GPS of the Monday 00:00 UTC on or before the start; events are placed in whole weeks
        # from there and those outside the run are dropped
        week0 = start_gps - (first.weekday() * 86400 + first.hour * 3600 + first.minute * 60 + first.second
                             + first.microsecond * 1e-6)
        nweeks = int(np.ceil((start_gps - week0 + duration_days * 86400) / WEEK_S))
        n = rng.poisson(self.rate_per_week * nweeks)
        if n == 0 or not self.events:
            return []
        p = np.array([ev.get("weight", 1.0) for ev in self.events])
        picks = rng.choice(len(self.events), size=n, p=p / p.sum())
        breaks = []
        for i in picks:
            ev = self.events[i]
            t = week0 + rng.integers(nweeks) * WEEK_S + ev["weekday"] * 86400 + ev["time_s"]
            if not start_gps <= t < start_gps + duration_days * 86400:
                continue
            spans = {name: [t, t + dur] for role, dur in ev["durations_s"].items() for name in roles.get(role, [])}
            if spans:
                breaks.append({"detectors": spans, "restart": "up", "slot": ev["weekday"] * 86400 + ev["time_s"],
                               "roles": {name: role for role in ev["durations_s"] for name in roles.get(role, [])}})
        return breaks

    def align(self, breaks, down, roles, start_gps, dt_seconds, rng):
        """
        Move single-detector exits to the week in which they best coincide with other detectors'
        downtime, as observed: each exit keeps its weekday and time, and the week is drawn among
        all weeks of the run with weight prod_o r_o for the other detectors o that are down then
        (r_o the alignment odds ratio).

        Parameters
        ----------
        breaks : list of dict
            Single-detector exits from draw.
        down : dict
            Detector of the network -> boolean array (DOWN per step), e.g. from a simulation
            without these exits.
        roles : dict
            Detector of the network -> detector of the profile.
        start_gps, dt_seconds : float
            GPS time of step 0 and step length.
        rng : np.random.Generator

        Returns
        -------
        breaks : list of dict
            The exits at their new times.
        """
        nmax = len(next(iter(down.values())))
        end_gps = start_gps + nmax * dt_seconds
        first = gps_to_datetime(start_gps)
        week0 = start_gps - (first.weekday() * 86400 + first.hour * 3600 + first.minute * 60 + first.second
                             + first.microsecond * 1e-6)
        out = []
        for brk in breaks:
            (name, (a, b)), = brk["detectors"].items()
            odds = self.alignment.get(roles.get(name), {})
            others = [(o, odds[roles[o]]) for o in down if o != name and roles.get(o) in odds]
            if not others:
                out.append(brk)
                continue
            starts = week0 + brk["slot"] + WEEK_S * np.arange(int((end_gps - week0) / WEEK_S) + 1)
            starts = starts[(starts >= start_gps) & (starts < end_gps)]
            if len(starts) == 0:
                continue
            idx = np.clip(((starts - start_gps) / dt_seconds).astype(int), 0, nmax - 1)
            w = np.ones(len(starts))
            for o, r in others:
                w *= np.where(down[o][idx], r, 1.0)
            t = starts[rng.choice(len(starts), p=w / w.sum())]
            out.append({**brk, "detectors": {name: [t, t + (b - a)]}})
        return out
