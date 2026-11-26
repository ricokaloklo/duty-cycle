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
| `work_hours` | Local-time clocks for the working-hours rhythm (`LocalTimeGrid`, detector time zones). |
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

Exits are often deferrable work done while another detector is down: compared with the same hour
of the week, the other LIGO site is down at a LIGO exit 1.5 times as often, and LIGO at a Virgo exit
1.6-1.9 times as often (Virgo's downtime does not matter to LIGO). With `"align": True` (the
default) the profile reproduces this: exits of one detector alone are placed, in their weekday and
hour, preferentially in weeks when the other detectors are down (odds ratios measured per run set,
`ScheduleProfile.alignment`). `ScheduleProfile.draw` gives the drawn exits as a list of breaks,
e.g. to inspect them or to pass them as `planned_breaks`.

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

### Switching processes on and off

Every process of the generator is one argument of `NetworkGenerator`:

| Argument | Process | Default |
| --- | --- | --- |
| `earthquakes` | earthquake-induced lock losses and outages (USGS catalog) | on (`True`) |
| `maintenance` | weekly scheduled maintenance | on (`True`) |
| `planned_breaks` | known breaks (vents, long commissioning): a run name or a list | off (`None`) |
| `scheduled_exits` | calibration / commissioning exits: a run name (real times) or a profile | off (`None`) |
| `shared_outages` | day-long outages shared by the LIGO sites (e.g. microseism storms): a preset | off (`None`) |
| `conditions` | slow GOOD/BAD condition processes: a calibrated preset or explicit parameters | off (`None`) |
| `common_cause` | random shocks hitting several detectors at once | off (`None`) |
| `work_hours` | weekday working-hours rhythm: lock and relock durations run on a local-time clock (`{det: {start_hour, end_hour, up_work, up_weekend, down_work, down_weekend}}`) | off (`None`) |
| `use_empirical_tails` | rare longest outages resampled from the observed ones | on (`True`) |

A faithful new instance of a past run switches everything on with that run's name, e.g.
`planned_breaks="o4a", scheduled_exits="o4a", shared_outages="o4a", conditions="o4a"`; a future run
uses profiles and pooled presets, e.g. `scheduled_exits={"profile": "o4b"}, shared_outages="ligo"`.

### Shared outages

On a few days per run both LIGO sites are out for hours to days together: in the logbooks these are
high microseism from ocean storms, often with large earthquakes and wind (e.g. LHO aLOG 32644 / LLO
aLOG 30479, 2016-12-17; LHO 74511 / LLO 68537, 2023-11-30). Overlaps of at least 4 h of ordinary
H1 and L1 outages occur beyond chance in every run (e.g. 18 against 8 expected in O2, 14 against 9 in
O4a), about 0.06 per day pooled, twice as often in winter as in summer; there is no such excess for
the pairs with Virgo. An episode is a group of outages linked by such overlaps (an L1 outage that
overlaps two H1 outages is one episode, not two). `shared_outages` replays such episodes at random
times (each detector's outages with their offsets and lengths from an observed episode), at the
preset's rate with a seasonal modulation; the template fits leave these outages out. A detector
already DOWN when an episode reaches it stays down at least the episode's outage length counted from
the start of its own outage, since the observed lengths run from each detector's lock loss. Presets: each past run (`"o1"` ... `"o4b"`)
and `"ligo"` (all pooled); a future network maps its detectors to the roles, e.g.
`shared_outages={**load_shared_outages("ligo"), "detectors": {"E1": "H1", "E2": "L1"}}`.

### Slow condition changes and correlated detectors

Real detectors go through good and bad stretches of days to weeks, partly shared by the whole
network. Condition processes model this with the same renewal machinery: a condition alternates
between GOOD and BAD stretches with Weibull lengths, and while it is BAD the detectors it covers have
shorter locks and longer relocks. The effect is normalised so that every detector keeps its template's
duty factor and lock-loss rate: conditions move downtime around (clustering and synchronising it)
rather than adding to it.

Calibrated presets (a network condition plus one per detector) are shipped for the O3 and O4b HLV
networks and the O1, O2 and O4a LIGO networks; every realization draws their parameters from the
calibration posterior:

```python
from duty_cycle.generate import NetworkGenerator, available_condition_presets

print(available_condition_presets())   # ["o1", "o2", "o3", "o3a", "o3b", "o4a", "o4b"]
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
  down for a lognormally distributed ~6-8 h, so Tuesday's duty factor is ~0.2 lower. A detector on
  its own template resamples that run's maintenance outages, counted from the scheduled start, of
  those that began with the maintenance (from 1.5 h before the scheduled time): an outage already
  under way on Tuesday morning is an ordinary one, whose remainder the template draws.
- **Earthquakes.** In a window from 2 min before the first P arrival (IASP91 travel times) to an
  hour after the surface waves, the lock-loss probability rises from a ~0.15 background (random
  losses) to 0.8-0.98 for M>=6.3 events, and falls with distance; L1 is the most susceptible. Large
  events unlock the detectors within minutes of the P arrival (the M7.2 Peru event of 2024-06-28
  unlocked H1 698 s after the origin, the surface waves arrived after 2359 s), while M<6 events
  mostly do so with the surface waves. The simulation draws the loss time from these observed
  phases, correlated between the detectors of an event, so strong events unlock several sites
  within minutes, as observed. The outage that follows a strong event (loss probability > 0.5)
  lasts about twice as long as an ordinary relock (median 2.5-5 h against 1.1-2.2 h) and grows
  with magnitude: the relock fits leave these outages out, and the simulation draws them from the
  run's own earthquake outages closest in magnitude (`earthquake_outages` in the templates).
- **Forcing during an outage.** Each kind of outage acts on an outage already under way as the data
  were classified (an outage belongs to the cause that started it). A forced loss (earthquake,
  shock) and an earthquake outage have no effect: the detector is already unlocked, and the relock
  fits keep such outages at full length. Maintenance, scheduled exits and planned breaks only extend
  an outage that would end earlier (the fits censor an outage at the start of such a window), so
  long outages run through Tuesday maintenance, as observed. A shared outage extends it to the
  episode's length counted from the outage's start (see Shared outages).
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
run's own USGS catalog, planned breaks, scheduled exits and shared outages, no conditions, 60 s steps) against the
real timelines, both with gaps under 15 min bridged; real value, then simulated median [5%, 95%]
(`*`: outside):

| Statistic | O1 | O2 | O3A | O3B | O4A | O4B |
| --- | --- | --- | --- | --- | --- | --- |
| H1 duty factor | 0.598 / 0.625 [0.568, 0.670] | 0.592 / 0.585 [0.527, 0.624] | 0.712 / 0.720 [0.685, 0.744] | 0.787 / 0.787 [0.756, 0.806] | 0.676 / 0.668 [0.646, 0.703] | 0.485 / 0.495 [0.468, 0.521] |
| L1 duty factor | 0.515 / 0.536 [0.500, 0.585] | 0.575 / 0.589 [0.551, 0.612] | 0.758 / 0.758 [0.723, 0.787] | 0.774 / 0.753 [0.717, 0.787] | 0.691 / 0.692 [0.643, 0.732] | 0.682 / 0.691 [0.662, 0.715] |
| V1 duty factor |  |  | 0.764 / 0.763 [0.735, 0.786] | 0.760 / 0.746 [0.708, 0.780] |  | 0.710 / 0.709 [0.691, 0.727] |
| H1 locks | 244 / 238 [216, 261] | 430 / 429 [377, 481] | 328 / 326 [292, 349] | 260 / 267 [244, 304] | 534 / 518 [482, 563] | 699 / 662 [607, 707] |
| L1 locks | 328 / 332 [298, 370] | 667 / 660 [612, 715] | 391 / 399 [361, 438] | 229 / 254 [231, 289] * | 425 / 419 [380, 459] | 530 / 526 [492, 563] |
| V1 locks |  |  | 509 / 500 [460, 560] | 399 / 405 [354, 439] |  | 544 / 524 [490, 578] |
| H1&L1 both UP | 0.386 / 0.383 [0.338, 0.424] | 0.443 / 0.420 [0.378, 0.455] | 0.586 / 0.583 [0.542, 0.623] | 0.659 / 0.630 [0.591, 0.663] | 0.536 / 0.508 [0.461, 0.540] | 0.384 / 0.374 [0.350, 0.401] |
| >=2 detectors UP |  |  | 0.820 / 0.817 [0.796, 0.832] | 0.849 / 0.836 [0.818, 0.855] |  | 0.679 / 0.683 [0.666, 0.701] |
| no detector UP | 0.273 / 0.222 [0.191, 0.260] * | 0.276 / 0.249 [0.229, 0.269] * | 0.031 / 0.033 [0.027, 0.040] | 0.035 / 0.029 [0.021, 0.036] | 0.169 / 0.149 [0.124, 0.170] | 0.114 / 0.074 [0.068, 0.084] * |
| H1 weekly DF std | 0.134 / 0.112 [0.086, 0.136] | 0.299 / 0.277 [0.263, 0.298] * | 0.077 / 0.083 [0.067, 0.104] | 0.045 / 0.049 [0.037, 0.066] | 0.116 / 0.099 [0.074, 0.123] | 0.249 / 0.237 [0.227, 0.248] * |
| L1 weekly DF std | 0.117 / 0.103 [0.079, 0.134] | 0.240 / 0.210 [0.198, 0.221] * | 0.123 / 0.098 [0.056, 0.141] | 0.113 / 0.106 [0.076, 0.146] | 0.169 / 0.140 [0.117, 0.189] | 0.209 / 0.202 [0.191, 0.209] * |
| V1 weekly DF std |  |  | 0.104 / 0.067 [0.056, 0.082] * | 0.076 / 0.078 [0.060, 0.100] |  | 0.168 / 0.151 [0.143, 0.160] * |
| H1-L1 losses within 10 min | 28 / 22 [13, 30] | 45 / 48 [40, 61] | 48 / 44 [37, 54] | 41 / 40 [33, 47] | 70 / 51 [44, 62] * | 77 / 61 [50, 72] * |

Duty factors and lock counts are reproduced. Each kind of outage acts on an outage already under way as
the data were classified (see "Forcing during an outage"); before this, earthquake outages, maintenance
outages that included the rest of outages already running, and episodes replaying one long outage
several times counted the same downtime twice and made the LIGO duty factors 1-5 points low. Joint
downtime is still somewhat low without conditions: the time with no detector UP in O1, O2 and O4b,
H1-L1 P(both DOWN) relative to independence (O1 1.26, O2 1.44, O4a 1.43 against 1.40, 1.59, 1.69; with
calibrated conditions 1.31, 1.47, 1.48). H1 and L1 lose lock together more often than independently in
general, not only to earthquakes: in the hours after M5-6 events both lose lock 2.1 times as often as
independently, but 1.85 times in the same windows with the catalog shifted by days, so this is for the
conditions, not a cross-site earthquake copula. In O4b the joint downtime with Virgo is also low: there
scheduled exits, maintenance and breaks were taken while the other detector was down, which new
instances of a past run cannot reproduce (the exits are replayed at their real times). The real H1-L1
losses within 10 min are coordinated exits (12-58 per run) and earthquakes that took down both sites
(10-27 per run), with 0-4 others; the simulations fall short by ~15-20 in O4a and O4b.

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
| Weekly DF corr H1-L1 | -0.32 | 0.20 [-0.08, 0.48] * | 0.05 | 0.26 [0.04, 0.50] |
| Weekly DF corr H1-V1 | -0.24 | 0.17 [-0.14, 0.55] * | 0.23 | 0.14 [-0.02, 0.31] |
| Weekly DF corr L1-V1 | 0.44 | 0.12 [-0.25, 0.45] | 0.19 | -0.06 [-0.23, 0.13] * |
| Weekly DF spread L1 | 0.107 | 0.111 [0.087, 0.146] | 0.192 | 0.176 [0.160, 0.207] |
| Consecutive-lock correlation | 0.10 | 0.08 [0.01, 0.16] | 0.12 | 0.07 [0.01, 0.17] |
| P(both DOWN)/indep. H1-L1 | 1.81 | 1.63 [1.50, 1.80] * | 1.33 | 1.22 [1.14, 1.33] |
| P(both DOWN)/indep. L1-V1 | 1.13 | 1.14 [1.06, 1.27] | 1.52 | 1.23 [1.10, 1.31] * |
| Duty factor H1 / L1 / V1 | 0.75 / 0.77 / 0.76 | 0.74 / 0.75 / 0.76 | 0.49 / 0.68 / 0.71 | 0.49 / 0.69 / 0.72 |
| KM relock V1 S(1 h) | 0.39 | 0.38 [0.35, 0.43] | 0.63 | 0.61 [0.54, 0.68] |
| Statistics outside the 90% band (of 30) | | 6 (7 without conditions) | | 6 (8 without conditions) |

- O3a and O3b differ (O3b: H1's weekly duty factor varies less, 0.042 against 0.073, H1-L1 are down
  together 2.03 times the independent value against 1.67, H1-V1 weekly correlation 0.00 against
  -0.37), so each also has its own preset (`conditions="o3a"`, `"o3b"`), calibrated on its own:
  5 and 3 of 30 statistics outside the band (6 and 6 without conditions), against 6 for O3 pooled.
  Use them for instances of either half; `"o3"` is a compromise between the two. The weekly H1
  anticorrelation is in both halves (H1-L1 -0.30 and -0.40), so it is not an artefact of pooling.
- In O3 H1's weekly duty factor anticorrelates with L1's and V1's (bad weeks of one detector were
  good weeks of the other). Shared conditions can only correlate detectors positively, and the model
  produces values as low as -0.32 in only ~2% of runs. The public logbooks show no decision that
  would explain it (coordination between the sites aligns downtime); the bad weeks were local
  weather and power outages.
- In O4b the decided outages alone (planned breaks, with H1 and L1 both down in late October, and
  coordinated scheduled exits) give a weekly H1-L1 correlation of +0.27 [0.07, 0.41] without
  conditions, while the real value is 0.05: once they are accounted for, H1 and L1 again vary in
  opposite directions from week to week, which the model cannot produce.
- In O4b all three pairs are down together more often than simulated (P(both DOWN) 1.33, 1.28 and
  1.52 times the independent value for H1-L1, H1-V1 and L1-V1, simulated ~1.2).
- With the short gaps bridged, Virgo's relocks are reproduced (in O4b 63% last over an hour,
  simulated 62%; with the dropouts counted as lock losses the fit gave 36% against 54%).
- With a 90% band, a perfect model leaves ~3 of 30 statistics outside; the persistent misfits are
  the shared downtime above and the week-to-week H1-L1 correlation, which is not consistently
  negative but more variable between runs than simulated (real values at the 58th, 78th, 3rd, 5th,
  97th and 5th percentiles of the no-condition simulations for O1-O4b).

### Collocated detectors (site-level coupling, a test on S5)

S5 (2005-2007) had two collocated detectors at LIGO Hanford, H1 and H2. They were tightly coupled: 27%
of H1 lock losses had an H2 loss within 10 s (chance: 0.3%), and P(both DOWN) was 3.1 times the
independent value. The opt-in site mechanisms (simultaneous site shocks with shared outages, a shared
maintenance window, and earthquake responses coupled through a site copula) reproduce about two thirds
of that coupling without changing each detector's duty factor: 20% simultaneous losses and a ratio of
1.9, against 0.3% and 1.4 without them. They are not yet exposed through `NetworkGenerator`.

Known limitations:

- The LIGO detectors are still less dependent than in reality: P(both DOWN) for H1-L1 is 1.40 /
  1.59 / 1.69 times the independent value in O1 / O2 / O4a, 1.31 / 1.47 / 1.48 with the shared
  outages and calibrated conditions. H1 and L1 lose lock together beyond chance in general (also
  in windows unrelated to earthquakes), and exits were timed to the other site's downtime, which
  instances of past runs (exits at their real times) cannot reproduce. Calibration counts move by
  about 2 between reruns (O1 / O2 / O4a: 2 / 3 / 2 of 19 statistics outside the band; a perfect
  model averages ~2).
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
