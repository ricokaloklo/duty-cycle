# Quick start

## A new instance of a past run

Each detector runs on a *template*, the fit to one detector in one run (`"o4b_H1"`: H1 in O4b).
For a faithful new instance of a past run, give every detector its own template, start at the run's
start, and switch on that run's condition preset, planned breaks and scheduled exits:

```python
from duty_cycle.generate import NetworkGenerator
from duty_cycle.utils import OBSERVING_RUN_SPANS

start, end = OBSERVING_RUN_SPANS["o4b"]
gen = NetworkGenerator(
    {"H1": "o4b_H1", "L1": "o4b_L1", "V1": "o4b_V1"},
    start_gps=start, duration_days=(end - start) / 86400, dt_seconds=60,
    earthquake_catalog="o4b",      # the run's own USGS catalog
    conditions="o4b",             # slow good/bad stretches and work-hours clocks of O4b
    planned_breaks="o4b",         # vents and long commissioning breaks, at their real times
    scheduled_exits="o4b",        # calibration and commissioning exits of O4b
)
realization = gen.sample(seed=1)          # {"H1": array of 0/1 per minute, ...}
segments = gen.sample_segments(seed=2)    # {"H1": (n, 2) GPS [start, end) UP segments, ...}
```

`sample` returns one state per step (1 = observing) for every detector, plus the state of every
disturbance (earthquakes, maintenance, ...). `sample_segments` returns observing segments in the
format of GWOSC segment lists. Every realization draws fresh parameters from the fit posteriors,
so the spread across realizations includes the uncertainty of the fits.

## A future run or a new network

A future run cannot replay a past run's decided outages, so scheduled exits are drawn from a
fitted *schedule profile*, and a new detector maps onto an existing one (a *role*) for every
ingredient it borrows. It needs its own coordinates, earthquake response and maintenance schedule:

```python
from duty_cycle.generate import NetworkGenerator, load_shared_outages

gen = NetworkGenerator(
    {"H1": "o4b_H1", "L1": "o4b_L1", "E1": "o4b_V1"},   # E1 locks and relocks like V1 in O4b
    start_gps=1450000000, duration_days=365,
    coordinates={"E1": {"latitude": 50.7, "longitude": 6.0}},
    earthquake_response={"E1": (-1.0, 4.0, -6.0)},      # an assumption, not a fit
    maintenance_schedule={"E1": dict(timezone="Europe/Amsterdam", weekday=1, hour=8.0,
                                     lognormal_mu=2.0, lognormal_sigma=0.4)},
    scheduled_exits={"profile": "o4b", "detectors": {"H1": "H1", "L1": "L1", "E1": "V1"}},
    shared_outages="ligo",                              # storm episodes of the two LIGO sites
)
segments = gen.sample_segments(seed=3)
```

The available ingredients:

```python
from duty_cycle.generate import (available_templates, available_condition_presets,
                                 available_shared_outage_presets)
from duty_cycle.schedule import available_schedule_profiles

available_templates()               # ["o1_H1", ..., "o3gk_G1", "o3gk_K1", ..., "o4b_V1"]
available_condition_presets()       # ["o1", "o2", "o3a", "o3b", "o4a", "o4b"]
available_schedule_profiles()       # ["o3a", "o3b", "o4b"]
available_shared_outage_presets()   # ["ligo", "o1", ..., "o4b"]
```

[The generator](generator.md) describes every option; [The model](model.md) what each ingredient
is and how it was fitted.
