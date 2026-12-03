# Fitting

The fitted models ship with the package, so generating duty cycles needs no fitting. This page
describes how the fits are made, for refitting them (e.g. with a new run) and for checking them.

## Exact likelihoods

All fits use the exact likelihood of the observed timelines, never summary statistics.

- **Locks and relocks** (`duty_cycle.likelihood`): the likelihood of independent UP and DOWN
  segments under a duration model, with censoring (a segment cut by the end of the run or by a
  decided outage contributes its survival probability) and an optional external hazard (e.g.
  earthquakes as a competing risk). `SegmentData` builds the inputs from GWOSC segment lists or
  simulated series; `make_bilby_likelihood` wraps it for bilby.
- **Conditions, work-hours clocks and templates together** (`duty_cycle.condition_likelihood`):
  with exponential GOOD/BAD stretches the conditions form a hidden Markov chain, and the forward
  algorithm sums over the unobserved GOOD/BAD sequence. The likelihood covers every detector of a
  run at once, since the network condition is shared.

## Refitting a condition preset

`duty_cycle.condition_fit` prepares a run's data as the shipped fits did (gaps under 15 min
bridged; maintenance, planned breaks and scheduled exits as interruptions; earthquake outages left
out; earthquakes as a competing risk from the run's catalog) and fits it by nested sampling
(dynesty, 1000 live points):

```bash
python -m duty_cycle.condition_fit o4a --work-hours --outdir cond_fits --npool 16 --export my_presets
```

```python
from duty_cycle.condition_fit import make_likelihood, fit_run, export_preset

like, priors = make_likelihood("o4a", work_hours=True)     # callable on a parameter dict, bilby priors
result = fit_run("o4a", outdir="cond_fits", work_hours=True, npool=16)
export_preset(result.posterior, "o4a", "my_presets", fit_config=result.meta_data["fit_config"])
```

| Option | Effect |
| --- | --- |
| `--work-hours` | also fit the work-hours clocks (as the shipped presets) |
| `--fixed-templates` | keep each template at its best sample instead of fitting it jointly |
| `--replay-shared` | censor the shared outages instead of keeping them in the data, for use with `shared_outages=run` |
| `--span START END` | fit only part of the run (e.g. a training period) |
| `--earthquake-hazard` | form of the earthquake competing hazard (`generator`, the default, or `sum`) |

A likelihood call takes a few ms (with numba); a joint fit takes 5-40 min on 30 cores. To use a
refitted preset, point `duty_cycle.generate.CONDITION_DIR` at the export directory. The fit settings
are stored with the preset (`fit_config` in its index) and checked by the generator.

## Where the shipped models come from

| Data file | Model | Fitted on |
| --- | --- | --- |
| `fits/` | templates: Weibull mixtures per detector and run (1-4 components by Bayesian evidence), the probability of an outage over 12 h, and the pooled generalized-Pareto tail | each run's timeline |
| `conditions/` | condition presets with work-hours clocks, jointly with the templates | each run's timelines |
| `earthquake_outage_model.json` | earthquake-outage lengths and the loss correlation between sites | O1-O4b, all events with a loss probability over 0.5 |
| `maintenance_model.json` | weekly maintenance: skip probability, start, length | O1-O4b, every scheduled maintenance |
| `scheduled_exits.json` | the log-confirmed scheduled exits of each run | the aLOGs and the Virgo logbook, event by event |
| `triggered_exits.json` | triggered-exit rates per group of detectors, per run | each run's confirmed exits |
| `schedule_profiles/` | weekly slots, background and event shape of the exits | O3a, O3b, O4b |
| `shared_outages.json` | storm-episode rates and the episode model | O1-O4b, H1 and L1 |
| `planned_breaks.json` | vents and long commissioning breaks | the public logbooks |

The earthquake response (loss probability and the timing of the losses) is in
`simulate_external.MagnitudeDependentTeleseismicActivity`. The scripts that measured and fitted
these models, and the reading of the logbooks, are kept outside the repository.
