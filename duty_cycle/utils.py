"""
Utilities: the shipped timelines and catalogs, GPS and local time, and conversions between state
time series, duty-factor series and segment lists.
"""
import datetime as dtm
import json
import pathlib
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import _UP, _DOWN

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"


def read_json(path):
    """The content of a JSON file."""
    with open(path) as f:
        return json.load(f)


def load_detector_coordinates():
    """
    Coordinates of the known detectors (data/detector_loc.json).

    Returns
    -------
    coordinates : dict
        Detector name -> {"latitude": ..., "longitude": ..., ...} in degrees.
    """
    with open(DATA_DIR / "detector_loc.json") as f:
        return {det["name"]: det["location"] for det in json.load(f)}


detector_coordinates = load_detector_coordinates()


def load_earthquake_catalog():
    """The bundled USGS catalog of all M>=5 earthquakes of 2025, as a DataFrame."""
    return pd.read_csv(DATA_DIR / "USGS_EarthquakeCatalogFrom2025_MagnAbove5.csv")

def find_contiguous_up_and_down_segments(bit_ts):
    """
    Find contiguous UP and DOWN segments in the simulation output.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    
    Returns
    -------
    cont_up_segments : list
        A list of lists where each sublist contains the start and end indices of a contiguous UP segment.
    cont_down_segments : list
        A list of lists where each sublist contains the start and end indices of a contiguous DOWN segment.
    """
    # Anything that is not _UP (including _UNDEF) counts as DOWN
    is_up = np.asarray(bit_ts) == _UP
    if len(is_up) == 0:
        return [], []

    change_idxs = np.flatnonzero(is_up[1:] != is_up[:-1]) + 1
    starts = np.r_[0, change_idxs]
    ends = np.r_[change_idxs - 1, len(is_up) - 1]
    segments = np.stack([starts, ends], axis=1).tolist()
    seg_is_up = is_up[starts]

    cont_up_segments = [seg for seg, up in zip(segments, seg_is_up) if up]
    cont_down_segments = [seg for seg, up in zip(segments, seg_is_up) if not up]

    return cont_up_segments, cont_down_segments

def generate_state_bit_timeseries_from_dataframe(df, state, start_time=None, end_time=None, dt=1):
    """
    Generate a time series of UP and DOWN states from a dataframe.

    Parameters
    ----------
    df: pandas.DataFrame
        A dataframe containing the start and end times of UP and DOWN states.
    state: int
        The state to generate the time series for. Must be either _UP or _DOWN.
    start_time: float, optional
        The start time of the time series. If None, the start time of the dataframe is used.
    end_time: float, optional
        The end time of the time series. If None, the end time of the dataframe is used.
    dt: float, optional
        The time step of the time series.
    
    Returns
    -------
    output : array_like
        The time series of UP and DOWN states.
    """
    assert state in [_UP, _DOWN], "state must be either _UP or _DOWN"
    rev_state = _DOWN if state == _UP else _UP

    if start_time is None:
        start_time = df.iloc[0]["start_time"] # Start time for the entire dataframe
    if end_time is None:
        end_time = df.iloc[-1]["end_time"] # End time for the entire dataframe

    output = np.ones(int((end_time - start_time)/dt)+1)*rev_state
    start_idx = df[df["start_time"] >= start_time].index[0]
    end_idx = df[df["end_time"] <= end_time].index[-1]

    for i in range(start_idx, end_idx+1):
        _st_idx = int((df.iloc[i]["start_time"]-start_time)/dt)
        _et_idx = int((df.iloc[i]["end_time"]-start_time)/dt)+1
        output[_st_idx:_et_idx] = state

    return output

def convert_start_end_indices_to_duration(start_idx, end_idx, dt):
    """
    Convert a start and end index to a duration.

    Parameters
    ----------
    start_idx : int
        The start index (inclusive).
    end_idx : int
        The end index (inclusive), as returned by find_contiguous_up_and_down_segments.
    dt : float
        The time step.

    Returns
    -------
    output : float
        The duration. A segment occupying a single time step lasts dt.
    """
    return (end_idx-start_idx+1)*dt

def calculate_duty_factor(bit_ts):
    """
    Calculate the duty factor from a time series of UP and DOWN states.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    Returns
    -------
    duty_factor : float
        The duty factor, defined as the fraction of time the detector is UP.
    """
    return len(bit_ts[bit_ts == _UP])/len(bit_ts)

def convert_state_bit_timeseries_to_duty_cycle_timeseries(bit_ts):
    """
    Convert a time series of UP and DOWN states to a time series of duty factors.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    Returns
    -------
    duty_cycle_ts : array_like
        A time series of duty factors, where the duty factor at each time step is calculated from
        the time series of UP and DOWN states up to that time step.
    """
    bit_ts = np.asarray(bit_ts)
    return np.cumsum(bit_ts == _UP) / np.arange(1, len(bit_ts) + 1)

def convert_duty_cycle_timeseries_to_state_bit_timeseries(duty_cycle_ts):
    """
    Convert a time series of duty factors to a time series of UP and DOWN states.

    Parameters
    ----------
    duty_cycle_ts : array_like
        A time series of duty factors, where the duty factor at each time step is calculated from
        the time series of UP and DOWN states up to that time step.
    
    Returns
    -------
    state_bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array. The cumulative number of
        UP steps up to step i is duty_cycle_ts[i]*(i+1), so the state at step i is UP
        exactly when that count increases.
    """
    duty_cycle_ts = np.asarray(duty_cycle_ts, dtype=float)
    cumulative_up = np.rint(duty_cycle_ts * np.arange(1, len(duty_cycle_ts) + 1)).astype(int)
    increments = np.diff(cumulative_up, prepend=0)
    return np.where(increments == 1, _UP, _DOWN)

# Define aliases for the above functions, so that duty factor and duty cycle can be used interchangeably
calculate_duty_cycle = calculate_duty_factor
convert_state_bit_timeseries_to_duty_factor_timeseries = convert_state_bit_timeseries_to_duty_cycle_timeseries
convert_duty_factor_timeseries_to_state_bit_timeseries = convert_duty_cycle_timeseries_to_state_bit_timeseries

# Timeline gaps shorter than this [s] are not lock losses (see load_timeline): a relock takes
# ~30 min at LIGO (Buikema et al. 2020) and 25 min (median), 13 min at the quickest, at
# Virgo in O3 (Virgo DetChar O3 paper), while shorter gaps are data dropouts or exits from
# observing with the interferometer still locked (e.g. squeezer relocks, median 140 s at Virgo).
LOCK_LOSS_MIN_GAP_S = 900.0

# GPS (start, end) of the observing runs covered by the timeline files in data/, from the
# GWOSC run pages. The O4a timeline file also holds a few pre-run segments from 2023-05-15
# (released for SN2023ixf and GW230518); the run itself started on 2023-05-24 15:00 UTC.
OBSERVING_RUN_SPANS = {
    "s5": (815155213, 875232014),
    "o1": (1126051217, 1126051217 + 11203200),
    "o2": (1164556817, 1164556817 + 23176801),
    "o3a": (1238166018, 1238166018 + 15811200),
    "o3b": (1256655618, 1256655618 + 12708000),
    "o3gk": (1270281618, 1270281618 + 1180800),
    "o4a": (1368975618, 1389456018),
    # The O4b release also starts on 2024-04-06 with segments used for SN2024ggi
    "o4b": (1396796418, 1422118818),
}

def available_timelines():
    """
    List the (observing run, detector) pairs with a timeline file in data/.

    Returns
    -------
    pairs : list of tuple of str
        E.g. [("o1", "H1"), ("o1", "L1"), ...].
    """
    pairs = []
    for path in sorted(DATA_DIR.glob("*_times.dat")):
        run, detector, _ = path.name.split("_")
        pairs.append((run, detector))
    return pairs

def load_timeline(run, detector, min_gap=0.0):
    """
    Load the GWOSC science-data segments of one detector in one observing run.

    Parameters
    ----------
    run : str
        Observing run, e.g. "o3a" (case-insensitive).
    detector : str
        Detector name, e.g. "H1".
    min_gap : float, optional
        Gaps shorter than this [s] are bridged (the adjacent UP segments are merged). No
        interferometer relocks within 15 min, so shorter gaps are data dropouts or exits
        from observing with the interferometer still locked, not lock losses; the shipped
        templates were fitted with min_gap=LOCK_LOSS_MIN_GAP_S. By default 0 (the timeline
        as published).

    Returns
    -------
    starts, ends : np.ndarray
        GPS start and end times of the UP segments, i.e. each segment covers [start, end),
        restricted to the observing run.
    run_start, run_end : int
        GPS start and end of the observing run.
    """
    run = run.lower()
    table = np.loadtxt(DATA_DIR / f"{run}_{detector}_times.dat", ndmin=2)
    starts, ends = table[:, 0], table[:, 1]
    run_start, run_end = OBSERVING_RUN_SPANS[run]
    # Keep only the run itself, clipping segments that straddle its boundaries
    inside = (ends > run_start) & (starts < run_end)
    starts, ends = np.clip(starts[inside], run_start, run_end), np.clip(ends[inside], run_start, run_end)
    assert np.all(ends > starts), "segments must have positive duration"
    assert np.all(starts[1:] >= ends[:-1]), "segments must be sorted and non-overlapping"
    assert starts[0] >= run_start and ends[-1] <= run_end, "segments must lie within the observing run"
    if min_gap > 0 and len(starts) > 1:
        keep = starts[1:] - ends[:-1] >= min_gap
        starts, ends = np.r_[starts[0], starts[1:][keep]], np.r_[ends[:-1][keep], ends[-1]]
    return starts, ends, run_start, run_end

def _gps_epoch():
    """The GPS epoch, 1980-01-06 00:00 UTC."""
    return dtm.datetime(1980, 1, 6, tzinfo=dtm.timezone.utc)


# GPS times at which a leap second was inserted, from 1999 (GPS - UTC = 13 s) on: 2006-01-01,
# 2009-01-01, 2012-07-01, 2015-07-01 and 2017-01-01
_LEAP_SECOND_GPS = (820108813, 914803214, 1025136015, 1119744016, 1167264017)


def gps_leap_seconds(gps):
    """GPS - UTC offset in seconds (valid from 1999 onwards)."""
    return 13 + sum(int(gps >= t) for t in _LEAP_SECOND_GPS)


def gps_to_datetime(gps, timezone="UTC"):
    """Convert a GPS time to an aware datetime in the given IANA time zone."""
    utc = _gps_epoch() + dtm.timedelta(seconds=float(gps) - gps_leap_seconds(gps))
    return utc.astimezone(ZoneInfo(timezone))


def datetime_to_gps(when):
    """Convert an aware datetime to GPS time."""
    seconds = (when.astimezone(dtm.timezone.utc) - _gps_epoch()).total_seconds()
    gps = seconds + 13
    for _ in range(2):   # the offset at the GPS time, which the offset itself shifts
        gps = seconds + gps_leap_seconds(gps)
    return gps


def utc_to_gps(times):
    """
    GPS times of UTC timestamps, vectorized (e.g. a catalog's "time" column).

    Parameters
    ----------
    times : array_like of str or datetime
        Times parsed by pandas.to_datetime as UTC.

    Returns
    -------
    gps : np.ndarray
    """
    t = pd.to_datetime(pd.Series(np.atleast_1d(np.asarray(times, dtype=object))), utc=True)
    seconds = (t - pd.Timestamp(_gps_epoch())).dt.total_seconds().to_numpy(dtype=float)
    leaps = np.asarray(_LEAP_SECOND_GPS, dtype=float)
    gps = seconds + 13
    for _ in range(2):
        gps = seconds + 13 + np.sum(gps[:, None] >= leaps, axis=1)
    return gps

def weekly_local_times_gps(timezone, weekday, hour, gps_start, gps_end):
    """
    GPS times of every occurrence of a weekly local time within [gps_start, gps_end).

    Parameters
    ----------
    timezone : str
        IANA time zone, e.g. "America/Los_Angeles". Daylight saving time is followed.
    weekday : int
        Monday = 0, ..., Sunday = 6.
    hour : float
        Local time of day in hours, e.g. 7.75 for 07:45.
    gps_start, gps_end : float

    Returns
    -------
    times : np.ndarray
    """
    start = gps_to_datetime(gps_start, timezone)
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    day += dtm.timedelta(days=(weekday - day.weekday()) % 7)
    times = []
    while True:
        # Build the wall-clock time on that date, then let zoneinfo pick the UTC offset
        naive = dtm.datetime(day.year, day.month, day.day) + dtm.timedelta(hours=hour)
        t = datetime_to_gps(naive.replace(tzinfo=day.tzinfo))
        if t >= gps_end:
            break
        if t >= gps_start:
            times.append(t)
        day = (dtm.datetime(day.year, day.month, day.day) + dtm.timedelta(days=7)).replace(tzinfo=day.tzinfo)
    return np.array(times)

def convert_state_bit_timeseries_to_up_segments(bit_ts, dt, start_time=0.0):
    """
    Convert a state time series into a list of UP segments, like the GWOSC timelines.

    Parameters
    ----------
    bit_ts : array_like
        Time series of _UP/_DOWN states; step i covers [start_time + i*dt, start_time + (i+1)*dt).
    dt : float
        Time step.
    start_time : float, optional
        Time of the start of step 0 (e.g. a GPS time if dt is in seconds).

    Returns
    -------
    segments : np.ndarray of shape (n, 2)
        Start and end times [start, end) of each UP segment.
    """
    up_segments, _ = find_contiguous_up_and_down_segments(bit_ts)
    if len(up_segments) == 0:
        return np.empty((0, 2))
    idx = np.asarray(up_segments, dtype=float)
    return np.stack([start_time + idx[:, 0] * dt, start_time + (idx[:, 1] + 1) * dt], axis=1)


def load_planned_breaks(run):
    """
    Planned breaks of an observing run (e.g. end-of-year breaks), from data/planned_breaks.json.

    Parameters
    ----------
    run : str
        Observing run, e.g. "o2".

    Returns
    -------
    breaks : list of dict
        Each with "label", "restart" ("up" or "down", the state when the break ends),
        "detectors" (detector -> [start_gps, end_gps]) and "source". Empty if none are known.
    """
    with open(DATA_DIR / "planned_breaks.json") as f:
        return json.load(f).get(run.lower(), [])

def great_circle_distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance on a spherical Earth (radius 6371 km), vectorized."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(np.radians(np.asarray(lon2) - np.asarray(lon1)))
    return 6371.0 * np.arccos(np.clip(c, -1.0, 1.0))
