# The generator

`duty_cycle.generate.NetworkGenerator` assembles the full model. Every process is one argument and
can be switched on or off; the defaults give the bare lock model with earthquakes and maintenance.

| Argument | Process | Default |
| --- | --- | --- |
| `templates` | the lock and relock model of each detector: `{name: "<run>_<detector>"}` | required |
| `earthquakes` | earthquake-induced lock losses and outages | on |
| `earthquake_catalog` | catalog the earthquakes are drawn from: a run name (`"o4b"`) or a USGS CSV path | 2025 M>=5 |
| `maintenance` | weekly maintenance | on |
| `conditions` | slow good/bad stretches and work-hours clocks: a run's preset or explicit parameters | off |
| `planned_breaks` | vents and long commissioning breaks: a run name or a list | off |
| `scheduled_exits` | calibration and commissioning exits: a run name or a schedule profile | off |
| `shared_outages` | storm episodes that keep both LIGO sites down: a preset | off |
| `use_empirical_tails` | the rare outages longer than 12 h, from the fitted tail | on |
| `work_hours` | work-hours clocks given explicitly (presets carry fitted ones) | off |
| `common_cause` | random shocks hitting several detectors at once | off |

`dt_seconds` (60 s by default) sets the step of the output series; the model itself is continuous
in time. Durations inside the simulators are in days.

## Past runs and future runs

A **new instance of a past run** uses each detector's own template and that run's name for
everything decided by people:

```python
gen = NetworkGenerator({"H1": "o4a_H1", "L1": "o4a_L1"}, start_gps=1368975618, duration_days=237,
                       earthquake_catalog="o4a", conditions="o4a",
                       planned_breaks="o4a", scheduled_exits="o4a")
```

`planned_breaks="o4a"` and `scheduled_exits="o4a"` put the run's planned breaks and its scheduled
exits at their real times. The exits that were taken because another detector was down at the time
(*triggered* exits, see [The model](model.md#scheduled-exits)) are the exception: their timing
follows the other detectors' random outages, so they are drawn anew from the simulated outages at
the run's fitted rates.

A **future run** draws its exits from a fitted schedule profile (`"o3a"`, `"o3b"` or `"o4b"`):
weekly appointments such as calibration, other exits at the observed weekday and hour rates, and
triggered exits.

```python
gen = NetworkGenerator({"H1": "o4b_H1", "L1": "o4b_L1", "V1": "o4b_V1"},
                       start_gps=1450000000, duration_days=365,
                       scheduled_exits={"profile": "o4b"})
```

`{"profile": "o4b", "triggered": False}` leaves the triggered exits out.

## Detectors that do not exist yet

A new detector borrows the behavior of an existing one through a *role*. Its template is the
existing detector's (`"E1": "o4b_V1"`); its earthquake-outage lengths then follow V1's fitted model
at O4b's level. Everything tied to a site needs to be given:

- `coordinates={"E1": {"latitude": ..., "longitude": ...}}` (H1, L1, V1, G1 and K1 are known);
- `earthquake_response={"E1": (a, b_mag, c_logdist)}`, the coefficients of the loss probability
  (see [Earthquakes](model.md#earthquakes)); the fitted ones of H1, L1 and V1 are
  `MagnitudeDependentTeleseismicActivity.default_response`;
- `maintenance_schedule={"E1": dict(timezone=..., weekday=..., hour=..., lognormal_mu=...,
  lognormal_sigma=...)}`, or a fitted entry (`ScheduledMaintenance.default_entry("V1")` with its
  own `timezone`, `weekday` and `hour`), or `None` for no maintenance.

Schedule profiles and shared outages map detectors onto their roles:

```python
scheduled_exits={"profile": "o4b", "detectors": {"H1": "H1", "L1": "L1", "E1": "V1"}}
shared_outages={**load_shared_outages("ligo"), "detectors": {"E1": "H1", "E2": "L1"}}
```

## Condition presets

`conditions="o4b"` draws, for every realization, one sample of the joint fit of O4b: a condition
for the whole network and one per detector (slow good and bad stretches), the work-hours clocks
of each detector, and the templates of the detectors that run on O4b's own templates, all from the
same posterior sample. Detectors on other templates draw their template parameters separately.
The presets were fitted with the shared outages in the data, so they cannot be combined with
`shared_outages` (they would count them twice).

Conditions can also be given explicitly, e.g. one for a whole planned network plus one per
detector (stretch scales in days):

```python
conditions = {
    "net": dict(detectors=["E1", "E2", "E3"], scale_good_days=20, scale_bad_days=9, shape=1.0,
                up_factor_bad=0.16, down_factor_bad=2.4),
    "c_E1": dict(detectors=["E1"], scale_good_days=12, scale_bad_days=4, shape=1.0,
                 up_factor_bad=0.5, down_factor_bad=1.5),
}
```

While a condition is bad, the locks of the detectors it covers are shorter (`up_factor_bad`) and
their relocks longer (`down_factor_bad`); the factors are normalized so that each detector keeps
its template's duty factor and lock-loss rate.

## Replacing a fitted ingredient

- `earthquake_outage_model`: a whole earthquake-outage model in the form of
  `data/earthquake_outage_model.json` (e.g. one fitted on part of a run);
- `maintenance_schedule`: any detector's maintenance;
- `scheduled_exits`: a `schedule.ScheduleProfile` object, or a list of exits as for
  `planned_breaks` (replayed as given);
- `shared_outages`: a dict with `rate_per_day`, `episode_model`, `min_overlap_h` and `detectors`.

Observed values are not accepted where a fitted model is expected: a maintenance schedule with
`lengths_hours`, shared outages with `episodes` or tails with `values` raise an error.

## Output

`sample(seed)` returns `{name: states}` with one state per step (1 = observing, 0 = not) for every
detector and disturbance; `sample_segments(seed)` returns `{name: (n, 2) array}` of GPS
`[start, end)` observing segments. After a sample, `last_triggered_exits` lists the triggered
exits drawn, as `(name, start_gps, end_gps)`.
