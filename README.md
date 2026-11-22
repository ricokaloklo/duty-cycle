# duty-cycle

Simulate realistic duty cycles (UP/DOWN state time series) of a gravitational-wave detector network,
fit them to real observing runs, and generate new instances of past runs or of planned networks.

## Installation

```bash
micromamba create -n duty-cycle -c conda-forge python=3.12 numpy scipy pandas matplotlib \
    pytorch sbi kdepy obspy tqdm getdist bilby "dynesty<3" pytest
micromamba run -n duty-cycle pip install --no-deps -e .
micromamba run -n duty-cycle python -m pytest tests
```

`dynesty<3` is needed by bilby 2.8.

## What is in the package

| Module | Contents |
| --- | --- |
| `simulate` | Single-detector simulators: `MemorylessMarkovChain`, `WeibullVLMC` (shifted Weibull UP/DOWN durations), `WeibullMixtureVLMC` (Weibull mixtures per state). Segment-wise sampling by default, step-wise reference with `method="stepwise"`. |
| `simulate_network` | `IndependentUpDownSegmentsNetworkSimulator`: several detectors plus external disturbances. |
| `simulate_external` | Disturbances: `MagnitudeDependentTeleseismicActivity` (earthquakes from a USGS catalog, per-detector loss probability vs magnitude and distance), `ScheduledMaintenance` (weekly local-time maintenance), `CommonCauseDisturbance` (shocks shared by several detectors), `TeleseismicActivity` (every event knocks everyone down). |
| `likelihood` | Exact likelihood of independent-segment models (`independent_segments_log_likelihood`, bilby wrapper) and `SegmentData` to build its inputs from simulated series or GWOSC segment lists, with censoring. |
| `durations` | `ShiftedWeibullMixture` duration distribution. |
| `generate` | `NetworkGenerator`: the full generative model with fitted templates from O1-O4a. |
| `infer` | Simulation-based inference (summary statistics or permutation-invariant embeddings). |
| `utils` | GWOSC timeline loading, GPS/local time, conversions between state series, duty-factor series and segment lists. |

Simulators work in an arbitrary time unit: `nmax` steps cover `duration` units (default 1, i.e. parameters
in units of the total duration T); `dt = duration / nmax`.

## Generating network duty cycles

New instances of a past run (each detector uses its own fit):

```python
from duty_cycle.generate import NetworkGenerator, available_templates

print(available_templates())   # e.g. ["o1_H1", ..., "o4a_L1"]
gen = NetworkGenerator(
    {"H1": "o4a_H1", "L1": "o4a_L1"},
    start_gps=1368195220,       # O4a start: sets the local times of the weekly maintenance
    duration_days=246,
    dt_seconds=60,
)
realization = gen.sample(seed=1)          # {"H1": array of 0/1 per minute, "L1": ..., disturbances...}
segments = gen.sample_segments(seed=2)    # {"H1": (n, 2) GPS [start, end) UP segments, ...}
```

Every realization draws fresh model parameters from the fit posteriors, so the spread across realizations
includes the uncertainty of the fits.

A planned detector borrows a template and needs its site-specific pieces: coordinates, earthquake
response `(a, b_mag, c_logdist)` and maintenance schedule (or `None`):

```python
gen = NetworkGenerator(
    {"H1": "o4a_H1", "L1": "o4a_L1", "I1": "o4a_L1"},
    start_gps=1420000000, duration_days=365,
    earthquake_response={"I1": (-1.0, 4.0, -6.0)},           # an assumption, not a fit
    maintenance_schedule={"I1": dict(timezone="Asia/Kolkata", weekday=1, hour=8.0,
                                     lognormal_mu=2.0, lognormal_sigma=0.4)},
)
```

## The model and where its numbers come from

Measured on the GWOSC timelines in `duty_cycle/data` (analysis scripts are kept outside the repository):

- **UP/DOWN durations.** One Weibull per state is a poor fit: real timelines mix seconds-long dropouts,
  hour-long relocks and multi-day outages. Bayesian evidence prefers 3-component mixtures for DOWN
  durations in almost every run and 1-3 components for UP durations.
- **Weekly maintenance.** On Tuesdays H1 (07:45 Pacific), L1 (09:00 Central) and V1 (~07:15 CET) go
  down for a lognormally distributed ~6-8 h, so Tuesday's duty factor is ~0.2 lower.
- **Earthquakes.** The lock-loss probability within an hour of the surface-wave arrival rises from a
  ~0.15 background to 0.4-0.6 for M6-6.5 events and falls with distance; L1 is the most susceptible.
- **Common-cause losses.** H1 and L1 lose lock within 10 minutes of each other ~0.2 times per day more
  often than chance in every run, even keeping time of day and week; earthquakes explain a minority.

## How well it reproduces real runs

Fifty simulated O3a, O3b and O4a runs (each detector on its own template, the run's own USGS
catalog, 10 s resolution) against the real timelines; real value, then simulated median [5%, 95%]:

| Statistic | O3a | O3b | O4a |
| --- | --- | --- | --- |
| H1 duty factor | 0.710 / 0.740 [0.714, 0.760] | 0.784 / 0.777 [0.740, 0.810] | 0.653 / 0.681 [0.659, 0.711] |
| L1 duty factor | 0.756 / 0.780 [0.749, 0.804] | 0.772 / 0.796 [0.765, 0.821] | 0.667 / 0.708 [0.667, 0.741] |
| H1&L1 both UP | 0.584 / 0.603 [0.571, 0.629] | 0.655 / 0.646 [0.598, 0.678] | 0.517 / 0.503 [0.480, 0.542] |
| >= 2 detectors UP | 0.817 / 0.844 [0.826, 0.857] | 0.847 / 0.862 [0.839, 0.878] | (H1, L1 only) |
| H1-L1 coincident losses (excess) | 43 / 45 [31, 56] | 39 / 34 [22, 49] | 62 / 61 [44, 75] |
| H1 UP segments | 545 / 571 [528, 622] | 414 / 422 [378, 462] | 823 / 855 [795, 910] |
| L1 UP segments | 535 / 568 [519, 630] | 352 / 399 [361, 443] | 568 / 673 [624, 722] |
| L1 weekly duty-factor std | 0.123 / 0.064 [0.046, 0.093] | 0.113 / 0.071 [0.051, 0.096] | 0.180 / 0.098 [0.083, 0.124] |

Known limitations:

- Duty factors come out 1-4 points high and the time with no detector UP too low (0.02 vs 0.03):
  correlated bad stretches are missing.
- Week-to-week variability is too low for L1 and O4a H1. Consecutive lock durations are positively
  correlated (slow drifts in detector condition), which a renewal model cannot produce.
- The lock-loss rate depends on the time of day and is lower at weekends; only the scheduled
  maintenance is modelled.
- The earthquake response is pooled over O1-O4a and over-predicts H1 in O3, when H1 had become less
  sensitive to earthquakes.
