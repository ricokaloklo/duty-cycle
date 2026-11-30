# duty-cycle

Simulate realistic duty cycles (UP/DOWN state time series) of a gravitational-wave detector network,
fit them to real observing runs, and generate new instances of past runs or of planned networks.

## Installation

```bash
micromamba create -n duty-cycle -c conda-forge python=3.12 numpy scipy pandas matplotlib \
    numba obspy bilby "dynesty<3" pytest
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
| `condition_likelihood`, `condition_fit` | Exact likelihood of the condition processes (hidden Markov model over GOOD/BAD states, jointly with the templates and optional work-hours clocks) and the fits of the observing runs that produce the condition presets. |
| `likelihood` | Exact likelihood of independent-segment models (`independent_segments_log_likelihood`, bilby wrapper) and `SegmentData` to build its inputs from simulated series or GWOSC segment lists, with censoring. |
| `durations` | `ShiftedWeibullMixture` duration distribution. |
| `generate` | `NetworkGenerator`: the full generative model with fitted templates from O1-O4b. |
| `schedule` | Scheduled exits from observing (calibration, commissioning): detection in timelines, the exits of past runs, and `ScheduleProfile` to draw them for future runs. |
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
| `conditions` | slow GOOD/BAD condition processes: a fitted preset or explicit parameters | off (`None`) |
| `common_cause` | random shocks hitting several detectors at once | off (`None`) |
| `work_hours` | weekday working-hours rhythm: lock and relock durations run on a local-time clock (`{det: {start_hour, end_hour, up_work, up_weekend, down_work, down_weekend}}`) | off (`None`) |
| `use_empirical_tails` | rare longest outages resampled from the observed ones | on (`True`) |

A faithful new instance of a past run switches everything on with that run's name, e.g.
`planned_breaks="o4a", scheduled_exits="o4a", conditions="o4a"` (the condition presets were fitted with
the shared outages in the data, so leave `shared_outages` off with them); a future run uses profiles,
e.g. `scheduled_exits={"profile": "o4b"}`.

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
shorter locks and longer relocks. The effect is normalized so that every detector keeps its template's
duty factor and lock-loss rate: conditions move downtime around (clustering and synchronizing it)
rather than adding to it. The normalization treats GOOD and BAD stretches as long compared with single
locks and relocks, so it is approximate: with the shipped presets the long-run duty factor moves by
less than 1 point (median over posterior draws), but stretches of a few locks with strong factors can
move it by several points. The fits use the same normalization, so the presets are consistent with
the data either way.

Presets (a network condition plus one per detector) are shipped for every run, O1-O4b; every
realization draws its parameters from the posterior of an exact-likelihood fit of the conditions
jointly with the run's templates. A detector on the preset's own template (e.g. `"o4b_H1"` with
`conditions="o4b"`) takes its template parameters from the same posterior sample; other detectors draw
from their template's posterior:

```python
from duty_cycle.generate import NetworkGenerator, available_condition_presets

print(available_condition_presets())   # ["o1", "o2", "o3a", "o3b", "o4a", "o4b"]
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

The presets come from the exact likelihood of the timelines (`duty_cycle.condition_likelihood`): with
exponential GOOD/BAD stretches (shape 1) the conditions form a hidden Markov chain, and the forward
algorithm sums over the unobserved GOOD/BAD sequence; the conditions and the templates are fitted
together by nested sampling. `duty_cycle.condition_fit` prepares a run's data as in the fits
(maintenance, planned breaks and scheduled exits as interruptions, earthquake outages left out,
earthquakes as a competing risk from the run's USGS catalog in `data/earthquake_catalogs`) and
reproduces a preset:

```bash
python -m duty_cycle.condition_fit o4a --outdir cond_fits --npool 16 --export my_presets
```

```python
from duty_cycle.condition_fit import make_likelihood, fit_run, condition_preset

like, priors = make_likelihood("o4a")   # ConditionLikelihood (callable on a parameter dict) + bilby priors
result = fit_run("o4a", outdir="cond_fits", npool=16)   # dynesty, nlive 1000, as for the shipped presets
samples, meta = condition_preset(result.posterior, "o4a")
```

`--work-hours` adds the working-hours clocks to the fit, `--fixed-templates` keeps each template at
its best sample, and `--replay-shared` censors the shared outages (for use with
`shared_outages=run`). A likelihood call takes ~3 ms (with numba); the O1 joint fit with nlive 1000
takes ~4 min on 30 cores and reproduces the shipped one (ln Z -2196.0 against -2195.9).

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
  30 s of the half hour (UTC), lock ends within 10 min of another detector's that no earthquake
  explains, and lock ends in known commissioning slots from the logbooks (in O4b Virgo's scheduled
  commissioning on Tuesdays from 16:00 Rome time, during the LIGO maintenance, and its daily
  commissioning blocks of 14-31 October 2024, while LLO was venting). In O4b these are 98 / 117 /
  133 of H1's / L1's / V1's 702 / 534 / 549 lock ends. Lock losses at different sites coincide well
  beyond chance (~0.2 per day for H1-L1). The logbooks show coordinated calibration or commissioning
  for some of them (e.g. LHO aLOG 77782, 77850, 78783, 72392; LLO aLOG 71136, 65941), but planning
  keywords at both sites are only modestly more frequent around the coincidences than around
  ordinary lock losses: of the H1-L1 coincidences beyond chance that are not on the half hour,
  almost none in O3 and from a third to all in O1, O2, O4a and O4b are confirmed as planned, and
  the rest (0-17 per run) are unexplained. All are labeled as exits, so they are replayed at their
  real times for past runs and drawn from the schedule profiles for new ones, at their observed
  rate; there are no separate random shared shocks by default (`common_cause` still offers them).

## How well it reproduces real runs

Fifty new instances of each past run from `NetworkGenerator` (each detector on its own template, the
run's own USGS catalog, planned breaks, scheduled exits and shared outages, no conditions, 60 s steps) against the
real timelines, both with gaps under 15 min bridged; real value, then simulated median [5%, 95%]
(`*`: outside):

| Statistic | O1 | O2 | O3A | O3B | O4A | O4B |
| --- | --- | --- | --- | --- | --- | --- |
| H1 duty factor | 0.598 / 0.625 [0.568, 0.670] | 0.592 / 0.585 [0.527, 0.624] | 0.712 / 0.720 [0.685, 0.744] | 0.787 / 0.787 [0.756, 0.806] | 0.676 / 0.668 [0.646, 0.703] | 0.485 / 0.495 [0.468, 0.521] |
| L1 duty factor | 0.515 / 0.536 [0.500, 0.585] | 0.575 / 0.589 [0.551, 0.612] | 0.758 / 0.758 [0.723, 0.787] | 0.774 / 0.753 [0.717, 0.787] | 0.691 / 0.692 [0.643, 0.732] | 0.682 / 0.691 [0.662, 0.715] |
| V1 duty factor |  |  | 0.764 / 0.763 [0.735, 0.786] | 0.760 / 0.746 [0.708, 0.780] |  | 0.710 / 0.716 [0.697, 0.731] |
| H1 locks | 244 / 238 [216, 261] | 430 / 429 [377, 481] | 328 / 326 [292, 349] | 260 / 267 [244, 304] | 534 / 518 [482, 563] | 699 / 662 [607, 707] |
| L1 locks | 328 / 332 [298, 370] | 667 / 660 [612, 715] | 391 / 399 [361, 438] | 229 / 254 [231, 289] * | 425 / 419 [380, 459] | 530 / 526 [492, 563] |
| V1 locks |  |  | 509 / 500 [460, 560] | 399 / 405 [354, 439] |  | 544 / 515 [471, 565] |
| H1&L1 both UP | 0.386 / 0.383 [0.338, 0.424] | 0.443 / 0.420 [0.378, 0.455] | 0.586 / 0.583 [0.542, 0.623] | 0.659 / 0.630 [0.591, 0.663] | 0.536 / 0.508 [0.461, 0.540] | 0.384 / 0.374 [0.350, 0.401] |
| >=2 detectors UP |  |  | 0.820 / 0.817 [0.796, 0.832] | 0.849 / 0.836 [0.818, 0.855] |  | 0.679 / 0.689 [0.671, 0.708] |
| no detector UP | 0.273 / 0.222 [0.191, 0.260] * | 0.276 / 0.249 [0.229, 0.269] * | 0.031 / 0.033 [0.027, 0.040] | 0.035 / 0.029 [0.021, 0.036] | 0.169 / 0.149 [0.124, 0.170] | 0.114 / 0.084 [0.079, 0.094] * |
| H1 weekly DF std | 0.134 / 0.112 [0.086, 0.136] | 0.299 / 0.277 [0.263, 0.298] * | 0.077 / 0.083 [0.067, 0.104] | 0.045 / 0.049 [0.037, 0.066] | 0.116 / 0.099 [0.074, 0.123] | 0.249 / 0.237 [0.227, 0.248] * |
| L1 weekly DF std | 0.117 / 0.103 [0.079, 0.134] | 0.240 / 0.210 [0.198, 0.221] * | 0.123 / 0.098 [0.056, 0.141] | 0.113 / 0.106 [0.076, 0.146] | 0.169 / 0.140 [0.117, 0.189] | 0.209 / 0.202 [0.191, 0.209] * |
| V1 weekly DF std |  |  | 0.104 / 0.067 [0.056, 0.082] * | 0.076 / 0.078 [0.060, 0.100] |  | 0.168 / 0.150 [0.141, 0.157] * |
| H1-L1 losses within 10 min | 28 / 22 [13, 30] | 45 / 48 [40, 61] | 48 / 44 [37, 54] | 41 / 40 [33, 47] | 70 / 51 [44, 62] * | 77 / 61 [50, 72] * |

Duty factors and lock counts are reproduced. Each kind of outage acts on an outage already under way as
the data were classified (see "Forcing during an outage"); before this, earthquake outages, maintenance
outages that included the rest of outages already running, and episodes replaying one long outage
several times counted the same downtime twice and made the LIGO duty factors 1-5 points low. Joint
downtime is still somewhat low without conditions: the time with no detector UP in O1, O2 and O4b,
H1-L1 P(both DOWN) relative to independence (O1 1.27, O2 1.44, O4a 1.44 against 1.40, 1.59, 1.69; with
the condition presets 1.24, 1.42, 1.38). H1 and L1 lose lock together more often than independently in
general, not only to earthquakes: in the hours after M5-6 events both lose lock 2.1 times as often as
independently, but 1.85 times in the same windows with the catalog shifted by days, so this is for the
conditions, not a cross-site earthquake copula. In O4b the joint downtime with Virgo is also low: there
scheduled exits, maintenance and breaks were taken while the other detector was down, which new
instances of a past run cannot reproduce (the exits are replayed at their real times). The real H1-L1
losses within 10 min are lock ends labeled as coordinated exits (12-58 per run, including the
coincidences that no log confirms, see Decided outages), earthquakes that took down both sites (10-27
per run) and 0-4 others; the simulations fall short by ~15-20 in O4a and O4b.

### All runs with the condition presets

Real vs 60 simulated runs with the presets (`conditions=run`, scheduled exits and planned breaks at
their real times, no shared-outage replay): real / simulated median [5%, 95%], * outside the band.
O1, O2 and O4a are LIGO-only (19 statistics), O3a, O3b and O4b include Virgo (30).

| Statistic | O1 | O2 | O3A | O3B | O4A | O4B |
| --- | --- | --- | --- | --- | --- | --- |
| P(both DOWN)/indep. H1-L1 | 1.40 / 1.24 [1.14, 1.38] * | 1.59 / 1.42 [1.28, 1.56] * | 1.67 / 1.51 [1.22, 1.72] | 2.03 / 1.74 [1.49, 2.00] * | 1.69 / 1.38 [1.26, 1.55] * | 1.33 / 1.20 [1.12, 1.26] * |
| P(both DOWN)/indep. H1-V1 |  |  | 0.95 / 1.15 [1.01, 1.29] * | 1.12 / 1.13 [0.99, 1.30] |  | 1.28 / 1.20 [1.14, 1.26] * |
| P(both DOWN)/indep. L1-V1 |  |  | 1.07 / 1.15 [1.04, 1.35] | 1.19 / 1.16 [1.00, 1.38] |  | 1.52 / 1.34 [1.25, 1.48] * |
| Duty factor H1 | 0.60 / 0.63 [0.56, 0.70] | 0.59 / 0.58 [0.52, 0.64] | 0.71 / 0.71 [0.66, 0.74] | 0.79 / 0.78 [0.73, 0.81] | 0.68 / 0.69 [0.64, 0.72] | 0.48 / 0.49 [0.44, 0.52] |
| Duty factor L1 | 0.51 / 0.54 [0.48, 0.59] | 0.58 / 0.59 [0.54, 0.62] | 0.76 / 0.74 [0.62, 0.77] | 0.77 / 0.77 [0.72, 0.80] | 0.69 / 0.71 [0.64, 0.77] | 0.68 / 0.69 [0.66, 0.71] |
| Duty factor V1 |  |  | 0.76 / 0.77 [0.74, 0.81] | 0.76 / 0.74 [0.69, 0.79] |  | 0.71 / 0.72 [0.68, 0.75] |
| Weekly DF rank corr H1-L1 | 0.13 / 0.34 [-0.05, 0.65] | 0.52 / 0.42 [0.21, 0.60] | -0.03 / 0.15 [-0.24, 0.54] | -0.35 / 0.09 [-0.28, 0.62] * | 0.40 / 0.15 [-0.14, 0.43] | -0.04 / 0.19 [-0.08, 0.37] |
| Consecutive-lock correlation | 0.03 / 0.01 [-0.04, 0.10] | 0.16 / 0.07 [-0.00, 0.18] | 0.12 / 0.04 [-0.03, 0.13] | 0.06 / 0.05 [-0.02, 0.18] | 0.05 / 0.02 [-0.02, 0.10] | 0.12 / 0.04 [-0.01, 0.09] * |
| Statistics outside the 90% band | 1 of 19 | 3 of 19 | 2 of 30 | 4 of 30 | 3 of 19 | 7 of 30 |

- The H1-L1 joint downtime is low in every run (1.20-1.74 times the independent value simulated,
  1.33-2.03 real). Classifying every outage by cause (planned breaks, maintenance and earthquakes from
  the data; weather, hardware, infrastructure and work from the public site logs) and comparing with
  the logs shifted by 3-30 days (same season), the excess joint downtime is shared earthquakes (30-124
  h per run), the common maintenance day (67-135 h), overlapping planned breaks, weather at both sites
  on the same days (65-115 h in O1, O2 and O4a, mainly high microseism and wind, which the logs
  attribute to each site's own conditions) and commissioning coordinated between the sites or done
  while the other was down (7-55 h). The model has the first three; weather is kept local, so the
  same-day weather coincidences and the coordinated work are known shortfalls.
- In O3 H1's weekly duty factor anticorrelates with L1's and V1's (bad weeks of one detector were
  good weeks of the other). Shared conditions can only correlate detectors positively, and the model
  produces values as low as -0.32 in only ~2% of runs. The public logbooks show no decision that
  would explain it (coordination between the sites aligns downtime); the bad weeks were local
  weather and power outages.
- In O4b the decided outages alone (planned breaks, with H1 and L1 both down in late October, and
  coordinated scheduled exits) give a weekly H1-L1 correlation of +0.27 [0.07, 0.41] without
  conditions, while the real value is 0.05: once they are accounted for, H1 and L1 again vary in
  opposite directions from week to week, which the model cannot produce.
- The O4b time with no detector UP is low: 8.4% [7.3, 9.6] simulated against 11.4% real. Splitting
  it by the cause of the outages and comparing with the timelines shifted by 3-30 days, the shortfall
  is mostly Virgo being down while both LIGO detectors are (P = 0.44 simulated, 0.52 real), spread
  over maintenance, exits and earthquakes, plus ~1 point of slow shared variation. Before Virgo's
  scheduled commissioning (Tuesday afternoons, October 2024) was labeled as exits it was 7.3%.
- In a chronological holdout of O4b (fit up to 2024-10-31, simulate November-January) the coupling
  between the detectors is reproduced (H1-L1 P(both DOWN)/indep. 1.39 [1.23, 1.59] against 1.40), but
  each detector was down more in the winter than the model trained on April-October predicts (V1 duty
  factor 0.67 against 0.77 [0.72, 0.81], H1 0.56 against 0.63), so the time with no detector UP is
  low (5.6% against 9.0%): duty factors drift within a run (see the limitations). Everything fitted
  comes from the training period: conditions and templates, the scheduled-exit profile, the
  earthquake outage lengths and the earthquake catalog; maintenance uses the generic schedule and
  there are no empirical tails. Virgo's commissioning rules were found on the whole run, but 15 of
  the 20 Tuesday-slot exits and all of the October blocks fall in the training period.
- With the short gaps bridged, Virgo's relocks are reproduced (in O4b 63% last over an hour,
  simulated 62%; with the dropouts counted as lock losses the fit gave 36% against 54%).
- With a 90% band, a perfect model leaves ~2 of 19 or ~3 of 30 statistics outside; the persistent misfits are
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

- The LIGO detectors are less dependent than in reality: P(both DOWN) for H1-L1 is 1.40 / 1.59 /
  1.69 times the independent value in O1 / O2 / O4a, 1.24 / 1.42 / 1.38 with the condition presets.
  The missing part is weather at both sites on the same days and commissioning coordinated between
  the sites (see the cause classification above); weather is deliberately kept local to each site.
- Without conditions, week-to-week variability is too low and detectors do not vary together (S5:
  weekly duty factors of H1 and H2 correlate at +0.68 and of H1 and L1 at +0.60; simulated ~0.2 and
  ~0). Condition processes fix this, but they rescale whole duration distributions: on S5 the
  calibrated conditions reproduce the weekly statistics while making short locks and relocks too
  frequent, which is why the fits also match lock and relock survival.
- Slow trends over a run (improvement over the run, worse winters) are not modeled; a preset fitted
  on part of a run does not carry over to a later season (O4b holdout above).
- The lock-loss rate depends on the time of day and is lower at weekends: at all three sites locks
  are lost 2-4 times faster during weekday working hours, and outages that start then last longer.
  The default model leaves this out (it hardly changes network statistics); `work_hours` adds it.
- The earthquake response is pooled over O1-O4a and over-predicts H1 in O3, when H1 had become less
  sensitive to earthquakes.
- The empirical tails (`use_empirical_tails`, on by default: the longest natural outages, over 12 h,
  resampled from the run) are not part of the fits. They hardly matter for network statistics:
  without them the O4b time with no detector UP changes by less than 0.1 point.
