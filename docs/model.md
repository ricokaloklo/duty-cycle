# The model

Each detector alternates between observing (UP) and not observing (DOWN). Its own lock losses and
relocks follow a renewal model fitted to its timeline (the *template*). On top of that, a set of
processes takes detectors down for reasons that are not the detector's own: earthquakes, weekly
maintenance, planned breaks, scheduled exits for calibration and commissioning, and storms that keep
both LIGO sites down. Slow condition processes modulate the lock model over days to weeks.

Every random ingredient is a fitted distribution. Where an ingredient was measured on real events
(earthquake outages, exit lengths, storm episodes, the longest outages), the simulation draws from
the distribution fitted to those events, never from the events themselves, so the same model runs
for a network that does not exist yet. The only things placed at real times are decided outages of
a past run (planned breaks and scheduled exits) when a new instance of that run is generated.

All numbers below are measured on the GWOSC timelines of O1-O4b shipped in `duty_cycle/data`.

## What counts as a lock loss

No interferometer relocks in less than about 15 min: lock acquisition takes about 30 min at LIGO
([Buikema et al. 2020](https://arxiv.org/abs/2008.01301); unchanged in O4,
[Capote et al. 2025](https://arxiv.org/abs/2411.14607)) and 25 min (median; 13 min at the quickest)
at Virgo in O3 ([Virgo DetChar O3](https://arxiv.org/abs/2210.15633)). Shorter gaps in the timelines
are data dropouts (Virgo's O4b timeline has about 4000 of 1-8 s) or exits from observing with the
interferometer still locked. All fits bridge them (`load_timeline(..., min_gap=LOCK_LOSS_MIN_GAP_S)`,
15 min), and relocks start at 15 min; this leaves out 5-35 h of downtime per run (< 0.5%).

![Gaps in the O4b timelines](figures/1_gaps.png)

## Locks and relocks

The lock (UP) and relock (DOWN) durations of a detector are independent draws from a mixture of
shifted Weibull distributions (`simulate.WeibullMixtureVLMC`), with 1-4 components per state
chosen by Bayesian evidence. Real timelines mix hour-long relocks with multi-day outages, which a
single Weibull cannot follow. The fits use the exact likelihood of the segments, with maintenance,
planned breaks and scheduled exits as interruptions (censoring), earthquakes as a competing risk,
and earthquake and shared outages left out of the relock distribution (they are drawn by their own
processes). One template per detector and run: O1-O4b for H1 and L1; O2, O3a, O3b and O4b for
V1; O3GK for G1 and K1.

The longest outages (over 12 h) come from a fitted tail: each template keeps its probability of
such an outage (0.7-3%), and the excess over 12 h is a generalized Pareto distribution fitted to all
templates' (shape 0.36, scale 6.7 h; preferred by BIC over a lognormal, an exponential or a Weibull,
and over separate fits per detector or template). `use_empirical_tails=False` turns it off.

![Lock and relock survival in O4b, real vs simulated](figures/2_survival_o4b.png)

## Slow conditions and working hours

Real detectors go through good and bad stretches of days to weeks, partly shared by the whole
network, and lose lock more often during working hours. The condition presets model both:

- a **condition** alternates between GOOD and BAD stretches (Weibull lengths); while BAD, the
  detectors it covers have shorter locks and longer relocks. A preset has one condition for the
  whole network and one per detector. The factors are normalized so that every detector keeps its
  template's duty factor and lock-loss rate: conditions move downtime around in time rather than
  adding to it. The normalization treats stretches as long compared with single locks, so it is
  approximate (with the shipped presets the duty factor moves by less than 1 point);
- **work-hours clocks**: a detector's lock and relock durations run on a local-time clock whose rate
  differs between weekday working hours, weekday nights and weekends.

Both are fitted jointly with the run's templates by the exact likelihood of the timelines: with
exponential stretches the conditions form a hidden Markov chain, and the forward algorithm sums over
the unobserved GOOD/BAD sequence (`condition_likelihood`). The evidence favors the work-hours clocks
in every run (ln Z higher by 13.0, 11.5, 36.0, 69.3, 34.3 and 26.6 for O1, O2, O3a, O3b, O4a and O4b).

## Earthquakes

Earthquakes are drawn from a USGS catalog (all M>=5 events) as a Poisson process. An event of
magnitude $M$ at great-circle distance $d$ knocks a detector out with probability

$$p = \mathrm{sigmoid}\big(a + b\,(M - 6) + c\,\log_{10}(d / 10^4\,\mathrm{km})\big),$$

fitted per detector against time-shifted catalogs as background, all runs pooled:
H1 $(a, b, c) = (-0.98, 4.49, -6.88)$, L1 $(0.60, 5.32, -5.26)$, V1 $(-2.17, 9.09, -8.85)$; L1 is
the most susceptible. The loss happens at a phase between the first P arrival (IASP91 travel
times) and the surface waves (3.5 km/s): large events unlock the detectors within minutes of the P
arrival, smaller ones with the surface waves. The phase is drawn from its measured distribution
per magnitude bin.

Different sites hit by the same event are coupled: their loss times through a Gaussian copula
(correlation 0.38), and whether they lose lock at all through another (correlation 0.55, fitted by
maximum likelihood over all pairs of detectors observing at the event; a likelihood ratio of 15.5
against independence).

The outage after a loss caused by a strong event (loss probability above 0.5) lasts longer than an
ordinary relock and grows with magnitude. Its length is a fitted model per detector: ln hours is a
mixture of normals with a common magnitude slope (0.49, 0.69 and 0.85 per magnitude for H1, L1 and
V1, i.e. a factor of 1.6-2.3 per magnitude), with a level per run where BIC prefers it (L1: O1's
outages were about twice as long as O3a's). At M6 the typical outage is 2.7 h for H1 (15% of
outages from a broader component around 6 h), 2.3 h for L1 (36% around 4 h) and 1.1 h for V1. A
correlation of the outage lengths between sites was not significant and is not used.

![Earthquakes](figures/4_earthquakes.png)

## Weekly maintenance

The LIGO and Virgo sites are maintained on Tuesday mornings: H1 from 07:45 Pacific, L1 from 09:00
Central and V1 from 07:15 Rome time, in local time through daylight-saving changes. The fitted model
per detector (`data/maintenance_model.json`): the probability of a week without maintenance (4-7%),
the start relative to the scheduled time (normal; H1 -0.18 +- 0.46 h, L1 -0.29 +- 0.45 h,
V1 +0.16 +- 0.64 h) and the length from the start until observing again (ln hours a mixture of two
normals: typically 9.2 h for H1, 7.3 h for L1 and 8.1 h for V1, with about 10% of weeks from a
broader component). A brief drop just before the maintenance, a relock of a few minutes and the
maintenance itself count as one outage.

## Planned breaks

Vents, hardware swaps and long commissioning breaks, taken from the public logbooks
(`data/planned_breaks.json`), are fixed outages of a past run. They are not random and have no
generative model; a future run gives its own as `planned_breaks`.

## Scheduled exits

Detectors also leave observing for planned work: calibration measurements, commissioning,
injections. A lock end is a scheduled exit only if the logbooks (the LIGO aLOGs and the Virgo
logbook) confirm that specific lock end, event by event, as an intentional drop from observing.
Candidates were lock ends within 30 s of the half hour (UTC), within 10 min of another detector's
lock end (no earthquake explaining it), or in Virgo's known O4b commissioning slots; 471 of the
836 candidates are confirmed. Unconfirmed candidates are ordinary lock losses.

| Run | H1 | L1 | V1 |
| --- | --- | --- | --- |
| O1 | 10 of 19 | 5 of 17 | |
| O2 | 18 of 50 | 13 of 49 | 1 of 6 |
| O3a | 27 of 45 | 22 of 47 | 10 of 33 |
| O3b | 30 of 42 | 29 of 43 | 7 of 25 |
| O4a | 35 of 59 | 27 of 53 | |
| O4b | 55 of 98 | 76 of 117 | 106 of 133 |

Exits of several detectors within 10 min of each other form one event (e.g. calibration at all
sites together).

**Triggered exits.** Some exits are taken because another detector is down anyway: exit events
that start while a detector outside the event is in a stochastic outage (a lock loss or an
earthquake outage, not maintenance, a planned break or its own exit). Their timing follows the
other detector's random outages, so they are always drawn from the simulated outages: for each
group of detectors that left together, while all of them are observing and another detector is in
a stochastic outage, the group leaves at a constant rate, the maximum-likelihood rate of the
observed events over the time this condition held. In O4b the groups are V1 alone (19 events,
0.24 per day of such time), L1+V1 (14, 0.36), H1+V1 (8, 0.50), H1+L1 (4, 0.27), H1 alone (3, 0.08)
and L1 alone (3, 0.04).

**Schedule profiles** (`schedule.ScheduleProfile`, one per run: O3a, O3b, O4b) are the generative
model of the other exits, for future runs. They have three parts, all fitted by maximum likelihood:

- **weekly slots**, recurring appointments at a weekday and local time, found where exits are much
  more frequent than at the same time on other weekdays. Each slot has a distribution over which
  detectors leave in a given week (none if the slot does not take place that week), fitted with
  the fact that only observing detectors can be seen to leave, and its own exit lengths;
- a **background** of other exits: a Poisson rate, weekday and UTC-hour distributions, the
  probability of starting on the full or half hour, and the distribution over which detectors
  leave together;
- the **event shape**: per detector, exit lengths from a mixture of lognormals; the lengths of
  detectors leaving together are correlated (Gaussian copula); the detectors after the first leave
  after an exponential delay (mean 2 min).

| Profile | Exit events per week | Weekly slots (local time; probability per week) |
| --- | --- | --- |
| O3a | 1.73 (1.04 outside slots) | Wednesday 13:00 Pacific, LIGO calibration (0.68) |
| O3b | 1.65 (1.39 outside slots) | Monday 11:00 Pacific, LIGO calibration (0.26) |
| O4b | 2.85 (0.88 outside slots) | Saturday 11:30 Pacific, calibration of all three detectors (0.47); Tuesday 16:05 Rome, Virgo commissioning during the LIGO maintenance (0.76); Monday and Thursday mornings (0.34, 0.39) |

The calibration slots are confirmed in the logbooks (e.g. "We went into commissioning at 18:30 UTC
to do our Saturday calibration sweep"). The profiles carry the triggered-exit rates of their run.

![O4b scheduled exits](figures/5_scheduled_exits.png)

## Shared outages

On a few days per run both LIGO sites are out for hours to days together; in the logbooks these
are high microseism from ocean storms, often with strong wind. An episode is a group of ordinary H1
and L1 outages (not decided, not earthquake outages) linked by overlaps of at least 4 h. Episodes
occur at a constant Poisson rate per run (O1 0.18, O2 0.08, O3a 0.02, O3b 0.04, O4a 0.05 and O4b
0.04 per day; 0.06 for all runs pooled, the preset `"ligo"`); the seasons show up between runs, and
a seasonal cycle within runs is not significant. Each episode is drawn from a fitted model: which
site goes down first (L1 in 60% of episodes), the lead of the second (median 3.9 h), the overlap
beyond 4 h (median 2.3 h), which site ends last (L1 in 55%) and how long its outage goes on
(median 1.6 h); the times are lognormal and independent (their correlations are not significant).
The template fits leave these outages out. There is no such excess for the pairs with Virgo.

## How the processes act on an outage under way

An outage belongs to the cause that started it, as the data were classified:

- a forced loss (an earthquake, a shock) and an earthquake outage have no effect on a detector that
  is already down: the relock fits keep such outages at full length;
- maintenance, scheduled exits and planned breaks only extend an outage that would end earlier
  (the fits censor an outage at the start of such a window), so long outages run through Tuesday
  maintenance, as observed;
- a shared outage extends an outage under way to the episode's length counted from the outage's
  start, since the episode lengths run from each detector's own lock loss.

## What is not in the default model

Coincident lock losses of different detectors that are not explained by earthquakes or confirmed
exits are as frequent as independent losses give (e.g. 11 real against 9 [3, 14] simulated for
H1-L1 in O4b), so there are no random shocks shared by several detectors by default;
`common_cause` still offers them. Detectors at the same site (S5's H1 and H2) can share their maintenance
windows (a `site` key in their `maintenance_schedule` entries); coupling their earthquake responses
(`MagnitudeDependentTeleseismicActivity(sites=..., site_correlation=...)`) is not exposed by
`NetworkGenerator` yet.
