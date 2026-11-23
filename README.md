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

### Slow condition changes and correlated detectors

Real detectors go through good and bad stretches of days to weeks, partly shared by the whole
network. Condition processes model this with the same renewal machinery: a condition alternates
between GOOD and BAD stretches with Weibull lengths, and while it is BAD the detectors it covers have
shorter locks and longer relocks. The effect is normalised so that every detector keeps its template's
duty factor and lock-loss rate: conditions move downtime around (clustering and synchronising it)
rather than adding to it.

Calibrated presets (a network condition plus one per detector) are shipped for the O3 and O4b HLV
networks; every realization draws their parameters from the calibration posterior:

```python
from duty_cycle.generate import NetworkGenerator, available_condition_presets

print(available_condition_presets())   # ["o3", "o4b"]
gen = NetworkGenerator(
    {"H1": "o4b_H1", "L1": "o4b_L1", "V1": "o4b_V1"},
    start_gps=1396796418, duration_days=293,
    # O4b shocks: Virgo's losses coincided with LIGO's beyond chance (not so in O3)
    common_cause=[{"rate_per_day": 0.36, "hit_probability": {"H1": 1.0, "L1": 1.0}},
                  {"rate_per_day": 0.21, "hit_probability": {"H1": 1.0, "V1": 1.0}},
                  {"rate_per_day": 0.22, "hit_probability": {"L1": 1.0, "V1": 1.0}}],
    planned_breaks="o4b",  # the vents of the table below, as fixed outages
    conditions="o4b",
)
```

Conditions can also be given explicitly, e.g. one covering a whole planned network plus one per
detector (scales in days):

```python
conditions = {
    "net": dict(detectors=["E1", "E2", "E3"], scale_good_days=20, scale_bad_days=9, shape=1.0,
                up_factor_bad=0.16, down_factor_bad=2.4),
    ...
}
```

The parameters are calibrated by neural posterior estimation on summary statistics
(`duty_cycle.calibrate`), since the GOOD/BAD sequence is not observed and the likelihood has no
closed form.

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

Fifty simulated O2, O3a, O3b and O4a runs (each detector on its own template, the run's own USGS
catalog and planned breaks, 10 s resolution) against the real timelines; real value, then simulated
median [5%, 95%]:

| Statistic | O2 | O3A | O3B | O4A |
| --- | --- | --- | --- | --- |
| H1 duty factor | 0.588 / 0.629 [0.601, 0.647] | 0.710 / 0.739 [0.710, 0.764] | 0.784 / 0.780 [0.748, 0.805] | 0.674 / 0.690 [0.669, 0.711] |
| L1 duty factor | 0.574 / 0.600 [0.571, 0.622] | 0.756 / 0.777 [0.748, 0.803] | 0.772 / 0.794 [0.772, 0.824] | 0.690 / 0.709 [0.683, 0.734] |
| H1&L1 both UP | 0.441 / 0.443 [0.413, 0.466] | 0.584 / 0.603 [0.560, 0.632] | 0.655 / 0.646 [0.622, 0.679] | 0.534 / 0.511 [0.478, 0.536] |
| >=2 detectors UP | (no V1) | 0.817 / 0.842 [0.824, 0.858] | 0.847 / 0.858 [0.844, 0.879] | (no V1) |
| H1-L1 coincident losses (excess) | 57 / 68 [51, 85] | 43 / 46 [34, 55] | 39 / 37 [27, 47] | 52 / 50 [39, 66] |
| H1 UP segments | 828 / 888 [816, 981] | 545 / 576 [532, 618] | 414 / 420 [390, 461] | 814 / 825 [746, 891] |
| L1 UP segments | 830 / 927 [862, 995] | 535 / 576 [523, 619] | 352 / 404 [351, 445] | 559 / 642 [585, 704] |
| L1 weekly DF std | 0.240 / 0.210 [0.202, 0.223] | 0.123 / 0.060 [0.045, 0.076] | 0.113 / 0.070 [0.051, 0.094] | 0.169 / 0.090 [0.076, 0.117] |

### O3 and O4b HLV networks with calibrated conditions

Real vs 60 simulated runs with the calibrated presets (median [5%, 95%]); O3 pools O3a and O3b.
Outages that were decided by people are not part of the stochastic model: they are planned breaks
(`planned_breaks.json`), censored in the template fits and imposed as fixed outages in simulation.
Weather-forced shutdowns (e.g. for hurricanes) stay stochastic. For O4b the breaks are, from the
public logbooks:

| Detector | Dates (UTC) | Reason | Source |
| --- | --- | --- | --- |
| H1 | 2024-06-06 → 06-10 (4.0 d) | commissioning: moving the beam to a new spot on the output Faraday isolator | LHO aLOG 78281, 78285, 78296 |
| H1 | 2024-07-12 → 08-24 (43.2 d) | corner-station vent after damage to the output Faraday isolator | LHO aLOG 79087, 79125, 79196, 79230, 79317 |
| V1 | 2024-07-22 → 08-02 (11.0 d) | SDB1 vent | Virgo logbook 64761 |
| L1 | 2024-10-10 → 10-30 (19.8 d) | vertex vent after a fast-shutter fault | LLO aLOG 73520, 73530, 73537, 73538 |
| H1 | 2024-10-22 → 10-30 (7.5 d) | PSL laser swap, timed while LLO was down | LHO aLOG 80826, 80827 |

Outside these breaks the O4b duty factors are 0.59 / 0.73 / 0.74 (H1 / L1 / V1); the statistics
below cover the whole run, breaks included, on both sides.
Weekly statistics are detrended with a 9-week moving average; KM is the Kaplan-Meier survival
of locks (UP) and relocks (DOWN), with gaps under 2 min bridged on both sides.

| Statistic | O3 real | O3 simulated | O4b real | O4b simulated |
| --- | --- | --- | --- | --- |
| Weekly DF corr H1-L1 | -0.32 | 0.18 [-0.14, 0.45] | 0.06 | 0.33 [0.14, 0.52] |
| Weekly DF corr H1-V1 | -0.25 | 0.15 [-0.17, 0.45] | 0.23 | 0.32 [0.06, 0.50] |
| Weekly DF corr L1-V1 | 0.44 | 0.15 [-0.25, 0.48] | 0.19 | 0.09 [-0.17, 0.47] |
| Weekly DF spread L1 | 0.107 | 0.085 [0.065, 0.118] | 0.192 | 0.196 [0.171, 0.217] |
| Consecutive-lock correlation | 0.13 | 0.06 [0.00, 0.15] | 0.22 | 0.11 [0.03, 0.19] |
| P(both DOWN)/indep. L1-V1 | 1.12 | 1.13 [1.00, 1.29] | 1.50 | 1.15 [0.93, 1.42] |
| Duty factor H1 / L1 / V1 | 0.74 / 0.76 / 0.76 | 0.76 / 0.78 / 0.76 | 0.48 / 0.68 / 0.71 | 0.54 / 0.73 / 0.76 |
| KM relock V1 S(1 h) | 0.31 | 0.31 [0.27, 0.34] | 0.54 | 0.36 [0.30, 0.42] |
| Statistics outside the 90% band (of 30) | | 8 (12 without conditions) | | 7 (15 without conditions) |

- In O3 H1's weekly duty factor anticorrelates with L1's and V1's (bad weeks of one detector were
  good weeks of the other). Shared conditions can only correlate detectors positively, and the model
  produces values as low as -0.32 in only ~2% of runs. The public logbooks show no decision that
  would explain it (coordination between the sites aligns downtime); the bad weeks were local
  weather and power outages.
- In O4b the breaks alone (H1 and L1 both down in late October) give a weekly H1-L1 correlation of
  +0.24 [0.07, 0.42] without conditions, while the real value is 0.06: once the breaks are accounted
  for, H1 and L1 again vary in opposite directions from week to week, which the model cannot produce.
- Virgo's O4b timeline holds ~4000 data dropouts of a few seconds. They dominate its DOWN fit, and
  the mixture then puts too many relocks in the minutes range: 35% of simulated relocks longer than
  2 min last over an hour, against 54% in the data.

### Collocated detectors (site-level coupling, a test on S5)

S5 (2005-2007) had two collocated detectors at LIGO Hanford, H1 and H2. They were tightly coupled: 27%
of H1 lock losses had an H2 loss within 10 s (chance: 0.3%), and P(both DOWN) was 3.1 times the
independent value. The opt-in site mechanisms (simultaneous site shocks with shared outages, a shared
maintenance window, and earthquake responses coupled through a site copula) reproduce about two thirds
of that coupling without changing each detector's duty factor: 20% simultaneous losses and a ratio of
1.9, against 0.3% and 1.4 without them. They are not yet exposed through `NetworkGenerator`.

Known limitations:

- Duty factors come out 1-4 points high and the time with no detector UP too low (0.02 vs 0.03):
  correlated bad stretches are missing.
- Without conditions, week-to-week variability is too low and detectors do not vary together (S5:
  weekly duty factors of H1 and H2 correlate at +0.68 and of H1 and L1 at +0.60; simulated ~0.2 and
  ~0). Condition processes fix this, but they rescale whole duration distributions: on S5 the
  calibrated conditions reproduce the weekly statistics while making short locks and relocks too
  frequent, which is why the O3/O4b calibration also matches lock and relock survival.
- Slow trends over a run (improvement over the run, worse winters) are not modelled.
- The lock-loss rate depends on the time of day and is lower at weekends; only the scheduled
  maintenance is modelled.
- The earthquake response is pooled over O1-O4a and over-predicts H1 in O3, when H1 had become less
  sensitive to earthquakes.
