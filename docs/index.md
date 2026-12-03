# duty-cycle

**duty-cycle** simulates the duty cycles of a gravitational-wave detector network: for every
detector, a time series of when it is observing (UP) and when it is not (DOWN). The model is fitted
to the public timelines of the LIGO, Virgo and KAGRA observing runs O1-O4b, and generates

- new instances of a past run, for studies that need many realistic versions of that run, and
- duty cycles of runs and networks that have not happened yet, including detectors that do not
  exist yet, borrowing the behavior of today's detectors.

```python
from duty_cycle.generate import NetworkGenerator

gen = NetworkGenerator({"H1": "o4b_H1", "L1": "o4b_L1", "V1": "o4b_V1"},
                       start_gps=1396796418, duration_days=293, conditions="o4b",
                       planned_breaks="o4b", scheduled_exits="o4b")
segments = gen.sample_segments(seed=1)   # {"H1": (n, 2) GPS [start, end) observing segments, ...}
```

Every random ingredient of a simulation is drawn from a fitted distribution: how long locks and
relocks last, how the network drifts between good and bad stretches, which earthquakes knock which
detectors out and for how long, weekly maintenance, calibration and commissioning exits, and storms
that keep both LIGO sites down. Nothing is resampled from observed events, so the same model runs
unchanged for a network that does not exist yet. How well it reproduces the past runs, and where it
does not, is in [Validation](validation.md) and [Limitations](limitations.md).

![September 2024: real timelines vs one simulated O4b run](figures/8_example_month.png)

```{toctree}
:maxdepth: 2
:caption: Using duty-cycle

installation
quickstart
generator
```

```{toctree}
:maxdepth: 2
:caption: The model

model
fitting
validation
limitations
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```
