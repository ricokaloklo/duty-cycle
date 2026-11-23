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
| `generate` | `NetworkGenerator`: the full generative model with fitted templates from O1-O4b. |
| `schedule` | Scheduled exits from observing (calibration, commissioning): detection in timelines, the exits of past runs, and `ScheduleProfile` to draw them for future runs. |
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

Outages decided by people are not part of the stochastic model and are added on top of it:
`planned_breaks` (vents, long commissioning; see below) and `scheduled_exits` (calibration
measurements and commissioning slots, often taken at several sites together):

```python
gen = NetworkGenerator(
    {"H1": "o4b_H1", "L1": "o4b_L1", "V1": "o4b_V1"}, start_gps=1396796418, duration_days=293,
    planned_breaks="o4b",     # the run's own breaks
    scheduled_exits="o4b",    # the run's own scheduled exits, at their real times
)

# A future run: scheduled exits drawn anew for every realization from the O4b profile (weekday,
# UTC time, which detectors and for how long, resampled from the observed events)
from duty_cycle.schedule import available_schedule_profiles   # ["o3", "o4b"]
gen = NetworkGenerator(
    {"H1": "o4b_H1", "L1": "o4b_L1", "E1": "o4b_V1"}, start_gps=1450000000, duration_days=365,
    coordinates={"E1": {"latitude": 50.7, "longitude": 6.0}},
    earthquake_response={"E1": (-1.0, 4.0, -6.0)}, maintenance_schedule={"E1": None},
    scheduled_exits={"profile": "o4b", "detectors": {"H1": "H1", "L1": "L1", "E1": "V1"}},
)
```

`ScheduleProfile.draw` gives the drawn exits as a list of breaks, e.g. to inspect them or to pass
them as `planned_breaks`.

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
    planned_breaks="o4b",     # the vents of the table below, as fixed outages
    scheduled_exits="o4b",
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

- **What counts as a lock loss.** No interferometer relocks in less than ~15 min: lock acquisition
  takes ~30 min at LIGO ([Buikema et al. 2020](https://arxiv.org/abs/2008.01301), unchanged in O4,
  [Capote et al. 2025](https://arxiv.org/abs/2411.14607)) and 25 min (median; 13 min at the quickest)
  at Virgo in O3 ([Virgo DetChar O3](https://arxiv.org/abs/2210.15633)). Shorter gaps in the
  timelines are data dropouts (Virgo's O4b timeline has ~4000 of 1-8 s) or exits from observing
  with the interferometer still locked (e.g. squeezer relocks, median 140 s at Virgo). They are not
  stochastic lock losses: the fits bridge them (`load_timeline(..., min_gap=LOCK_LOSS_MIN_GAP_S)`,
  15 min) and relocks start at 15 min. This leaves out 5-35 h of downtime per run (< 0.5%).
- **UP/DOWN durations.** One Weibull per state is a poor fit: real timelines mix hour-long relocks
  and multi-day outages. Mixtures with 1-4 components per state are compared by Bayesian evidence.
- **Weekly maintenance.** On Tuesdays H1 (07:45 Pacific), L1 (09:00 Central) and V1 (~07:15 CET) go
  down for a lognormally distributed ~6-8 h, so Tuesday's duty factor is ~0.2 lower.
- **Earthquakes.** The lock-loss probability within an hour of the surface-wave arrival rises from a
  ~0.15 background to 0.4-0.6 for M6-6.5 events and falls with distance; L1 is the most susceptible.
- **Decided outages.** Vents and long commissioning breaks (from the public logbooks) are planned
  breaks; calibration measurements and commissioning slots are scheduled exits: lock ends within
  30 s of the half hour (UTC) and lock ends within 10 min of another detector's that no earthquake
  explains. In O4b these are 98 / 116 / 108 of H1's / L1's / V1's 702 / 534 / 549 lock ends. Lock
  losses at different sites coincide well beyond chance (~0.2 per day for H1-L1), but the logbooks
  show coordinated calibration or commissioning (e.g. LHO aLOG 77782, 77850, 78783, 72392; LLO
  aLOG 71136, 65941) or earthquakes, and with those removed no excess is left in any run or pair:
  there are no random shared shocks by default (`common_cause` still offers them).

## How well it reproduces real runs

Fifty new instances of each past run from `NetworkGenerator` (each detector on its own template, the
run's own USGS catalog, planned breaks and scheduled exits, no conditions, 60 s steps) against the
real timelines, both with gaps under 15 min bridged; real value, then simulated median [5%, 95%]
(`*`: outside):

| Statistic | O1 | O2 | O3A | O3B | O4A | O4B |
| --- | --- | --- | --- | --- | --- | --- |
| H1 duty factor | 0.598 / 0.613 [0.576, 0.663] | 0.592 / 0.609 [0.591, 0.637] | 0.712 / 0.714 [0.686, 0.741] | 0.787 / 0.776 [0.749, 0.800] | 0.676 / 0.688 [0.659, 0.715] | 0.485 / 0.502 [0.482, 0.525] |
| L1 duty factor | 0.515 / 0.527 [0.475, 0.581] | 0.575 / 0.594 [0.566, 0.615] | 0.758 / 0.765 [0.737, 0.783] | 0.774 / 0.766 [0.734, 0.806] | 0.691 / 0.715 [0.676, 0.735] | 0.682 / 0.690 [0.660, 0.714] |
| V1 duty factor | | | 0.764 / 0.762 [0.729, 0.789] | 0.760 / 0.752 [0.726, 0.782] | | 0.710 / 0.698 [0.673, 0.723] |
| H1 locks | 244 / 253 [230, 282] | 430 / 456 [390, 501] | 328 / 339 [311, 377] | 260 / 267 [242, 300] | 534 / 526 [484, 579] | 699 / 696 [645, 738] |
| L1 locks | 328 / 362 [330, 398] * | 667 / 710 [663, 755] | 391 / 425 [388, 463] | 229 / 268 [239, 299] * | 425 / 488 [444, 539] * | 530 / 549 [498, 592] |
| V1 locks | | | 509 / 516 [465, 559] | 399 / 404 [338, 447] | | 544 / 544 [492, 581] |
| H1&L1 both UP | 0.386 / 0.335 [0.303, 0.395] | 0.443 / 0.428 [0.403, 0.448] | 0.586 / 0.572 [0.537, 0.604] | 0.659 / 0.622 [0.594, 0.667] | 0.536 / 0.518 [0.474, 0.548] | 0.384 / 0.372 [0.354, 0.390] |
| >=2 detectors UP | | | 0.820 / 0.823 [0.800, 0.842] | 0.849 / 0.843 [0.830, 0.865] | | 0.679 / 0.679 [0.667, 0.700] |
| no detector UP | 0.273 / 0.201 [0.170, 0.224] * | 0.276 / 0.224 [0.214, 0.240] * | 0.031 / 0.027 [0.021, 0.033] | 0.035 / 0.024 [0.018, 0.030] * | 0.169 / 0.117 [0.106, 0.130] * | 0.114 / 0.072 [0.063, 0.083] * |
| L1 weekly DF std | 0.117 / 0.093 [0.060, 0.123] | 0.240 / 0.206 [0.198, 0.218] * | 0.123 / 0.063 [0.049, 0.087] * | 0.113 / 0.084 [0.065, 0.106] * | 0.169 / 0.097 [0.074, 0.127] * | 0.209 / 0.195 [0.190, 0.207] * |
| H1-L1 losses within 10 min | 28 / 17 [9, 25] * | 45 / 40 [27, 53] | 48 / 31 [26, 38] * | 41 / 29 [25, 35] * | 70 / 41 [33, 50] * | 77 / 53 [44, 62] * |

Without conditions the weekly variability and the time with no detector UP are too low (bad
stretches are not shared); the calibrated conditions below address this. The real H1-L1 losses
within 10 min are coordinated exits (12-58 per run, reproduced) and earthquakes that took down both
sites (10-27 per run), with 0-4 others; the earthquake model under-produces the latter (see the
limitations).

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
of locks (UP) and relocks (DOWN), with gaps under 15 min bridged on both sides. Scheduled exits are
fixed outages in the simulations, at their real times.

| Statistic | O3 real | O3 simulated | O4b real | O4b simulated |
| --- | --- | --- | --- | --- |
| Weekly DF corr H1-L1 | -0.32 | 0.13 [-0.17, 0.62] * | 0.05 | 0.29 [0.16, 0.55] * |
| Weekly DF corr H1-V1 | -0.24 | 0.15 [-0.21, 0.62] * | 0.23 | 0.14 [-0.07, 0.29] |
| Weekly DF corr L1-V1 | 0.44 | 0.15 [-0.18, 0.54] | 0.19 | -0.02 [-0.27, 0.28] |
| Weekly DF spread L1 | 0.107 | 0.085 [0.063, 0.144] | 0.192 | 0.180 [0.155, 0.204] |
| Consecutive-lock correlation | 0.10 | 0.07 [-0.01, 0.21] | 0.12 | 0.07 [0.01, 0.21] |
| P(both DOWN)/indep. L1-V1 | 1.13 | 1.12 [1.04, 1.29] | 1.52 | 1.19 [1.08, 1.33] * |
| Duty factor H1 / L1 / V1 | 0.75 / 0.77 / 0.76 | 0.75 / 0.77 / 0.76 | 0.49 / 0.68 / 0.71 | 0.51 / 0.70 / 0.70 |
| KM relock V1 S(1 h) | 0.39 | 0.38 [0.35, 0.43] | 0.63 | 0.63 [0.54, 0.68] |
| Statistics outside the 90% band (of 30) | | 5 (9 without conditions) | | 4 (10 without conditions) |

- In O3 H1's weekly duty factor anticorrelates with L1's and V1's (bad weeks of one detector were
  good weeks of the other). Shared conditions can only correlate detectors positively, and the model
  produces values as low as -0.32 in only ~2% of runs. The public logbooks show no decision that
  would explain it (coordination between the sites aligns downtime); the bad weeks were local
  weather and power outages.
- In O4b the decided outages alone (planned breaks, with H1 and L1 both down in late October, and
  coordinated scheduled exits) give a weekly H1-L1 correlation of +0.29 [0.15, 0.41] without
  conditions, while the real value is 0.05: once they are accounted for, H1 and L1 again vary in
  opposite directions from week to week, which the model cannot produce.
- In O4b Virgo is down together with the LIGO detectors more often than simulated (P(both DOWN)
  1.28 and 1.52 times the independent value, simulated ~1.2), partly the earthquakes that take down
  several sites at once (see the limitations).
- With the short gaps bridged, Virgo's relocks are reproduced (in O4b 63% last over an hour,
  simulated 63%; with the dropouts counted as lock losses the fit gave 36% against 54%).

### Collocated detectors (site-level coupling, a test on S5)

S5 (2005-2007) had two collocated detectors at LIGO Hanford, H1 and H2. They were tightly coupled: 27%
of H1 lock losses had an H2 loss within 10 s (chance: 0.3%), and P(both DOWN) was 3.1 times the
independent value. The opt-in site mechanisms (simultaneous site shocks with shared outages, a shared
maintenance window, and earthquake responses coupled through a site copula) reproduce about two thirds
of that coupling without changing each detector's duty factor: 20% simultaneous losses and a ratio of
1.9, against 0.3% and 1.4 without them. They are not yet exposed through `NetworkGenerator`.

Known limitations:

- Without conditions the time with no detector UP is too low (e.g. O4b 0.07 vs 0.11): bad
  stretches are not shared. Calibrated conditions exist for O3 and O4b only.
- The earthquake model draws each detector's loss time independently within an hour of the
  surface-wave arrival (from 5 min before), but large earthquakes unlock the detectors at the
  body-wave arrival, minutes apart at all sites (e.g. the M7.2 Peru event of 2024-06-28 unlocked H1
  698 s after the origin, the surface waves arrived after 2359 s). Losses that hit several sites
  together are therefore under-produced (10-27 H1-L1 pairs per run), and the earthquake response,
  fitted with the same window, may miss some losses.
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
