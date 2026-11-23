import numpy as np
import pandas as pd
import torch
from torch import distributions as dist
from torch.distributions import constraints
from torch import nn
import os, pathlib
import json
from sbi.neural_nets import embedding_nets

from . import _UP, _DOWN

def load_detector_coordinates():
    det_locs_json_path = os.path.join(
        pathlib.Path(__file__).resolve().parent,
        "data/",
        "detector_loc.json"
    )
    det_locs_list = json.load(open(det_locs_json_path, "r"))
    det_locs = {}
    for det in det_locs_list:
        det_locs[det["name"]] = det["location"]

    return det_locs

detector_coordinates = load_detector_coordinates()

def load_earthquake_catalog():
    eq_catalog_csv_path = os.path.join(
        pathlib.Path(__file__).resolve().parent,
        "data/",
        "USGS_EarthquakeCatalogFrom2025_MagnAbove5.csv"
    )
    eq_catalog = pd.read_csv(eq_catalog_csv_path)
    return eq_catalog

# From https://github.com/pytorch/pytorch/issues/11412
class LogUniform(dist.TransformedDistribution):
    arg_constraints = {
        "low": constraints.dependent,
        "high": constraints.dependent,
    }

    def __init__(self, low, high):
        if type(low) is not torch.Tensor:
            low = torch.tensor(low)
        if type(high) is not torch.Tensor:
            high = torch.tensor(high)

        self.low = low
        self.high = high

        super(LogUniform, self).__init__(
            dist.Uniform(
                self.low.log(),
                self.high.log()
            ),
            dist.ExpTransform()
        )

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return constraints.interval(self.low, self.high)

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
    data_dir = pathlib.Path(__file__).resolve().parent / "data"
    pairs = []
    for path in sorted(data_dir.glob("*_times.dat")):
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
    path = os.path.join(pathlib.Path(__file__).resolve().parent, "data", f"{run}_{detector}_times.dat")
    table = np.loadtxt(path, ndmin=2)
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
    import datetime as dtm
    return dtm.datetime(1980, 1, 6, tzinfo=dtm.timezone.utc)

def gps_leap_seconds(gps):
    """GPS - UTC offset in seconds (valid from 2012 onwards)."""
    # Leap seconds inserted at 2012-07-01, 2015-07-01 and 2017-01-01 (GPS times below)
    return 15 + int(gps >= 1025136015) + int(gps >= 1119744016) + int(gps >= 1167264017)

def gps_to_datetime(gps, timezone="UTC"):
    """Convert a GPS time to an aware datetime in the given IANA time zone."""
    import datetime as dtm
    from zoneinfo import ZoneInfo
    utc = _gps_epoch() + dtm.timedelta(seconds=float(gps) - gps_leap_seconds(gps))
    return utc.astimezone(ZoneInfo(timezone))

def datetime_to_gps(when):
    """Convert an aware datetime to GPS time."""
    import datetime as dtm
    seconds = (when.astimezone(dtm.timezone.utc) - _gps_epoch()).total_seconds()
    return seconds + gps_leap_seconds(seconds + 18)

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
    import datetime as dtm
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
    path = os.path.join(pathlib.Path(__file__).resolve().parent, "data", "planned_breaks.json")
    return json.load(open(path)).get(run.lower(), [])

def great_circle_distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance on a spherical Earth (radius 6371 km), vectorised."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(np.radians(np.asarray(lon2) - np.asarray(lon1)))
    return 6371.0 * np.arccos(np.clip(c, -1.0, 1.0))
