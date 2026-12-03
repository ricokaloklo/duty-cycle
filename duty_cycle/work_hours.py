"""
Working-hours clocks: the weekly rhythm of human activity at a detector site.

Lock and relock durations depend on the local time: on weekdays, outages that start during
working hours last much longer (people use them to work on the detector and relock when they
are done, in the evening), and locks are lost more often; weekends and nights are quiet. Both
LIGO sites (and Virgo) keep office hours a time zone or so apart, which also makes their
downtime coincide.

Model: a detector's template durations run on an operational clock rather than on real time.
The clock runs at a rate that depends on the local time: 1 on weekday nights, ``work`` during
weekday working hours [start_hour, end_hour) and ``weekend`` on Saturdays and Sundays, with
separate clocks for UP (lock) and DOWN (relock) durations. A DOWN clock slower than 1 during
working hours holds outages until the working day ends; an UP clock faster than 1 shortens
locks. The rates are normalized to an average of 1 over the simulated (or fitted) span, so
that the template keeps its meaning as the long-run average. A dead time (e.g. the shortest
relock) runs on real time; only the rest of a duration runs on the clock.

The local time is known, so the likelihood of the timelines stays exact: a segment from t0 to
t1 has template duration dead + tau(t1) - tau(t0 + dead), with density times the clock rate at
t1 (the Jacobian of the time change).
"""
import numpy as np
import pandas as pd

DETECTOR_TIMEZONES = {
    "H1": "America/Los_Angeles",
    "L1": "America/Chicago",
    "V1": "Europe/Rome",
    "K1": "Asia/Tokyo",
    "G1": "Europe/Berlin",
}
WORK_HOURS_KEYS = ("start_hour", "end_hour", "up_work", "up_weekend", "down_work", "down_weekend")
GPS_EPOCH = pd.Timestamp("1980-01-06", tz="UTC")
GPS_LEAP_SECONDS = 18  # GPS - UTC since 2017; earlier runs differ by 1-2 s, irrelevant here


def local_time(gps, timezone):
    """(hour of day as a float, weekday with Monday = 0) at GPS times gps, in the given time zone."""
    t = (GPS_EPOCH + pd.to_timedelta(np.asarray(gps, dtype=float) - GPS_LEAP_SECONDS, unit="s")).tz_convert(timezone)
    hour = np.asarray(t.hour + t.minute / 60.0 + t.second / 3600.0, dtype=float)
    return hour, np.asarray(t.day_of_week, dtype=np.int8)


class LocalTimeGrid:
    """
    Local time of the cells [gps0 + k step, gps0 + (k + 1) step) of a regular grid, for computing
    clock rates quickly for many parameter values.
    """

    def __init__(self, gps0, step_s, n, timezone):
        """
        Parameters
        ----------
        gps0 : float
            GPS time of the start of step 0.
        step_s : float
            Step length in seconds.
        n : int
            Number of steps.
        timezone : str
            IANA time zone of the detector.
        """
        self.gps0, self.step_s, self.n = float(gps0), float(step_s), int(n)
        self.hour, self.weekday = local_time(self.gps0 + self.step_s * np.arange(self.n), timezone)
        self.weekend = self.weekday >= 5
        self.step_h = self.step_s / 3600.0

    def rates(self, start_hour, end_hour, work, weekend):
        """Clock rate per cell, normalized to mean 1 (partial overlaps with working hours averaged)."""
        lo = np.maximum(self.hour, start_hour)
        hi = np.minimum(self.hour + self.step_h, end_hour)
        frac = np.clip(hi - lo, 0.0, self.step_h) / self.step_h
        m = np.where(self.weekend, weekend, 1.0 + frac * (work - 1.0))
        return m / m.mean()

    def clock(self, rates):
        """Operational time (in cells) at the cell boundaries: tau[k] = sum of rates[:k]."""
        return np.r_[0.0, np.cumsum(rates)]


def clock_at(gps, grid, tau):
    """Operational time (in cells) at GPS times gps, linear within a cell."""
    x = (np.asarray(gps, dtype=float) - grid.gps0) / grid.step_s
    return np.interp(x, np.arange(len(tau), dtype=float), tau)


def rate_at(gps, grid, rates):
    """Clock rate at GPS times gps."""
    k = np.clip(((np.asarray(gps, dtype=float) - grid.gps0) // grid.step_s).astype(np.int64), 0, len(rates) - 1)
    return rates[k]
