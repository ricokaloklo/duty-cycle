"""
Fit the condition processes of an observing run with the exact likelihood (condition_likelihood),
jointly with the detectors' templates: this reproduces the condition presets shipped in
data/conditions (NetworkGenerator(conditions=run)).

    python -m duty_cycle.condition_fit o4a --outdir cond_fits --npool 16
    python -m duty_cycle.condition_fit o4a --outdir cond_fits --export my_presets

or from Python:

    from duty_cycle.condition_fit import run_detectors, fit_run, condition_preset
    result = fit_run("o4a", outdir="cond_fits", npool=16)
    samples, meta = condition_preset(result.posterior, "o4a")

The data of a run are the GWOSC timelines with gaps under LOCK_LOSS_MIN_GAP_S bridged, treated as in
the template fits:

- maintenance windows, planned breaks and scheduled exits interrupt segments (the lock they end is
  censored, the outage they start is left out);
- earthquake outages (the outage after a lock loss in the window of an event with loss probability
  > 0.5, from 2 min before the P arrival to an hour after the surface waves) are left out of the
  DOWN segments, since the simulator draws them from their own observed lengths;
- earthquakes are a competing risk of lock loss (hazard from the run's USGS M>=5 catalog and the
  MagnitudeDependentTeleseismicActivity response and timing). As in the simulator, an event hits a
  detector at most once (probability p, at a time drawn from the loss-time density f), so for a lock
  that started at s the hazard at t is sum_e p f(t) / (1 - p [F(t) - F(s)])
  (earthquake_hazard_form="generator", the default); "sum" is the approximation sum_e p f(t);
- the shared outages of the LIGO sites stay in the data (the presets are used without the
  shared-outage replay); shared_outages_in_data=False censors them instead, for use with
  NetworkGenerator(shared_outages=run).

Sampler settings of the shipped presets: dynesty, nlive 1000, rwalk with naccept 30, seed 1. A fit
records its settings (fit_config) in the result's meta_data; export_preset writes them to the preset's
index entry, and NetworkGenerator checks the shared-outage setting against them.
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from .condition_likelihood import (PRIOR_BOUNDS, WORK_PRIOR_BOUNDS, ConditionLikelihood, Detector,
                                   segments_with_times)
from .generate import FIT_DIR, load_template
from .schedule import EXITS_FILE
from .simulate_external import MagnitudeDependentTeleseismicActivity, ScheduledMaintenance
from .utils import (LOCK_LOSS_MIN_GAP_S, OBSERVING_RUN_SPANS, detector_coordinates, great_circle_distance_km,
                    load_planned_breaks, load_timeline, read_json, utc_to_gps, weekly_local_times_gps)
from .work_hours import DETECTOR_TIMEZONES

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
CATALOG_DIR = DATA_DIR / "earthquake_catalogs"
SHARED_OUTAGES_FILE = DATA_DIR / "shared_outages.json"
# Detectors fitted per run (Virgo joined O2 only for its last month)
RUN_DETECTORS = {"o1": ["H1", "L1"], "o2": ["H1", "L1"], "o3a": ["H1", "L1", "V1"], "o3b": ["H1", "L1", "V1"],
                 "o4a": ["H1", "L1"], "o4b": ["H1", "L1", "V1"]}
MAINTENANCE_WINDOW_H = (-1.5, 1.0)   # around the scheduled maintenance start
EQ_OUTAGE_MIN_PROBABILITY = 0.5
GPS_EPOCH = pd.Timestamp("1980-01-06", tz="UTC")


# ------------------------------------------------------------------ the data of a run
def earthquake_catalog_path(run):
    """USGS catalog (M >= 5) covering an observing run."""
    path = CATALOG_DIR / f"{run}_M5.csv"
    if not path.exists():
        raise KeyError(f"No earthquake catalog for {run}; available: {sorted(p.stem[:-3] for p in CATALOG_DIR.glob('*_M5.csv'))}")
    return path


def _stack(*windows):
    """Stack the given (n, 2) window arrays, skipping None and empty ones (None if all are)."""
    windows = [w for w in windows if w is not None and len(w)]
    return np.vstack(windows) if windows else None


def maintenance_windows(det, gps_start, gps_end):
    """Windows [GPS s] around the scheduled weekly maintenance of det (None if it has none)."""
    sched = ScheduledMaintenance.default_schedule.get(det)
    if sched is None:
        return None
    t = weekly_local_times_gps(sched["timezone"], sched["weekday"], sched["hour"], gps_start, gps_end)
    return np.stack([t + 3600 * MAINTENANCE_WINDOW_H[0], t + 3600 * MAINTENANCE_WINDOW_H[1]], axis=1)


def scheduled_exit_times(run, det):
    """GPS start times of the log-confirmed scheduled exits of det in run (data/scheduled_exits.json)."""
    exits = read_json(EXITS_FILE) if EXITS_FILE.exists() else {}
    return np.array([a for a, _ in exits.get(run, {}).get(det, [])])


def interruption_windows(run, det):
    """Maintenance windows, planned breaks and scheduled exits of det [GPS s], or None."""
    rs, re_ = OBSERVING_RUN_SPANS[run]
    breaks = [brk["detectors"][det] for brk in load_planned_breaks(run) if det in brk.get("detectors", {})]
    t = scheduled_exit_times(run, det)
    return _stack(maintenance_windows(det, rs, re_),
                  # the loss leading into a break ends inside the window and is censored
                  np.array([[a - 60.0, b] for a, b in breaks]) if breaks else None,
                  np.stack([t - 1.0, t + 1.0], axis=1) if len(t) else None)


def shared_outage_windows(run, det):
    """Tiny windows at the start of det's shared outages (data/shared_outages.json), or None."""
    if not SHARED_OUTAGES_FILE.exists():
        return None
    t = np.array([a for a, _ in read_json(SHARED_OUTAGES_FILE)["outages"].get(run, {}).get(det, [])])
    return np.stack([t - 1.0, t + 1.0], axis=1) if len(t) else None


def _catalog(run, det):
    """(origin times [GPS s], magnitudes, distances [km], loss probabilities) of the run's events."""
    cat = pd.read_csv(earthquake_catalog_path(run))
    c = detector_coordinates[det]
    dist = great_circle_distance_km(cat.latitude.to_numpy(), cat.longitude.to_numpy(), c["latitude"], c["longitude"])
    mag = cat.mag.to_numpy()
    p = MagnitudeDependentTeleseismicActivity(nmax=1).loss_probability(mag, dist, det)
    return utc_to_gps(cat.time), mag, dist, p


EARTHQUAKE_HAZARD_FORMS = ("generator", "sum")


def earthquake_hazard(run, det, form="generator"):
    """
    Hazard [1/s] of earthquake-induced lock loss of det, or None (no earthquake response).

    Returns hazard(t, s): at GPS times t, for locks that started at GPS times s. form "generator"
    is the hazard of the simulator's process (each event hits at most once: probability p, time
    from the loss-time density f), sum_e p f(t) / (1 - p [F(t) - F(s)]); "sum" ignores s:
    sum_e p f(t).
    """
    if form not in EARTHQUAKE_HAZARD_FORMS:
        raise ValueError(f"form must be one of {EARTHQUAKE_HAZARD_FORMS}")
    eq = MagnitudeDependentTeleseismicActivity(nmax=1)
    if det not in eq.response:
        return None
    t0, mag, dist, p = _catalog(run, det)
    keep = p > 1e-4
    t0, mag, dist, p = t0[keep], mag[keep], dist[keep], p[keep]

    def hazard(t, s=None, chunk=500):
        """Earthquake hazard [per day] at GPS times t of locks that started at s (see above)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if form == "generator":
            if s is None:
                raise ValueError("The generator form needs the lock start times s")
            s = np.broadcast_to(np.asarray(s, dtype=float), t.shape)
        out = np.zeros(len(t))
        for k in range(0, len(t), chunk):
            tk = t[k:k + chunk, None]
            f = p * eq.loss_time_density(tk - t0, mag, dist)
            if form == "generator":
                hit = p * (eq.loss_time_cdf(tk - t0, mag, dist) - eq.loss_time_cdf(s[k:k + chunk, None] - t0, mag, dist))
                f = f / np.maximum(1.0 - hit, 1e-12)
            out[k:k + chunk] = f.sum(axis=1)
        return out
    return hazard


def earthquake_outage_times(run, det):
    """Start times [GPS s] of det's earthquake outages: lock losses in the window of an event with
    loss probability > 0.5 (2 min before the P arrival to an hour after the surface waves), outside
    the interruption windows."""
    if det not in MagnitudeDependentTeleseismicActivity.default_response:
        return np.array([])
    s, e, _, _ = load_timeline(run, det, min_gap=LOCK_LOSS_MIN_GAP_S)
    a = e[:-1]
    decided = interruption_windows(run, det)
    keep = np.ones(len(a), bool)
    if decided is not None:
        keep = ~np.any((a[:, None] >= decided[:, 0]) & (a[:, None] <= decided[:, 1]), axis=1)
    t0, _, dist, p = _catalog(run, det)
    sel = p > EQ_OUTAGE_MIN_PROBABILITY
    t_p, t_r = MagnitudeDependentTeleseismicActivity.arrival_times_s(dist[sel])
    lo, hi = t0[sel] + t_p - 120.0, t0[sel] + t_r + 3600.0
    return np.array([a[i] for i in np.flatnonzero(keep) if np.any((a[i] >= lo) & (a[i] <= hi))])


def forced_loss_rate(run, det, shared_outages_in_data=True, span=None):
    """Forced lock losses per hour, as in the simulator's normalization of the condition factors:
    expected earthquake losses, plus the shared outages when they are replayed (over span, GPS
    [start, end), by default the whole run)."""
    rs, re_ = span or OBSERVING_RUN_SPANS[run]
    t0, _, _, p = _catalog(run, det)
    n = p[(t0 >= rs) & (t0 < re_)].sum()
    if not shared_outages_in_data and SHARED_OUTAGES_FILE.exists():
        t = np.array([a for a, _ in read_json(SHARED_OUTAGES_FILE)["outages"].get(run, {}).get(det, [])])
        n += int(np.sum((t >= rs) & (t < re_))) if len(t) else 0
    return n / ((re_ - rs) / 3600)


def run_detector(run, det, template_row=None, shared_outages_in_data=True, starts=None, ends=None,
                 earthquake_hazard_form="generator", span=None):
    """
    The condition_likelihood.Detector of det in run: its segments with the fits' censoring, the
    earthquake hazard and forced-loss rate, and a local-time grid for work-hours clocks.
    template_row: template parameters (default: the first sample of the run's template posterior;
    a joint fit replaces them at every call). starts, ends: UP segments [GPS s] to use instead of
    the real timeline (e.g. a simulation). earthquake_hazard_form: see earthquake_hazard. span: GPS
    [start, end) to fit instead of the whole run (e.g. a training period); segments are cut at its
    ends (the first segment is dropped and the last censored, as at the ends of a run).
    """
    rs, re_ = span or OBSERVING_RUN_SPANS[run]
    if starts is None:
        starts, ends, _, _ = load_timeline(run, det, min_gap=LOCK_LOSS_MIN_GAP_S)
    starts, ends = np.asarray(starts, float), np.asarray(ends, float)
    inside = (ends > rs) & (starts < re_)
    starts, ends = np.maximum(starts[inside], rs), np.minimum(ends[inside], re_)
    if template_row is None:
        template_row = load_template(f"{run}_{det}")["posterior"].iloc[0]
    w_up = _stack(interruption_windows(run, det), None if shared_outages_in_data else shared_outage_windows(run, det))
    t = earthquake_outage_times(run, det)
    w_down = _stack(w_up, np.stack([t - 1.0, t + 1.0], axis=1) if len(t) else None)
    up = segments_with_times(starts, ends, rs, re_, w_up)
    down = segments_with_times(starts, ends, rs, re_, w_down)
    eq = earthquake_hazard(run, det, earthquake_hazard_form)
    complete = up["up"] & ~up["censored"]
    hz = np.zeros(up["up"].sum())
    if eq is not None:
        hz[complete[up["up"]]] = eq(up["end"][complete], up["t0"][complete]) * 3600
    d = Detector(det, up, down, template_row, hazard_per_h=hz,
                 external_rate_per_h=forced_loss_rate(run, det, shared_outages_in_data, (rs, re_)))
    d.set_work_grid(rs, re_, DETECTOR_TIMEZONES[det])
    return d


def best_template_row(detector, run):
    """The template posterior sample with the highest likelihood of the detector's segments."""
    post = load_template(f"{run}_{detector.name}")["posterior"]
    lls = []
    for i in range(len(post)):
        detector.set_template(post.iloc[i])
        lls.append(detector.segment_loglik(1.0, 1.0).sum())
    best = post.iloc[int(np.argmax(lls))]
    detector.set_template(best)
    return best


def run_detectors(run, detectors=None, shared_outages_in_data=True, fixed_templates=False,
                  earthquake_hazard_form="generator", span=None):
    """Detectors of run (default RUN_DETECTORS[run]); fixed_templates: set each to its best template sample."""
    out = [run_detector(run, d, shared_outages_in_data=shared_outages_in_data, earthquake_hazard_form=earthquake_hazard_form,
                        span=span)
           for d in (detectors or RUN_DETECTORS[run])]
    if fixed_templates:
        for d in out:
            best_template_row(d, run)
    return out


# ------------------------------------------------------------------ priors and fit
def template_priors(state, ncomp, prefix=""):
    """Priors of the template fits for one state with ncomp mixture components (durations in hours)."""
    from bilby.core import prior as P
    p = P.PriorDict()
    name = lambda n: f"{prefix}{n}"
    p[name(f"scale_{state}")] = P.LogUniform(1e-5, 1e3, name=name(f"scale_{state}"))
    p[name(f"shape_{state}_1")] = P.LogUniform(0.1, 10, name=name(f"shape_{state}_1"))
    for i in range(2, ncomp + 1):
        p[name(f"scale_ratio_{state}_{i}")] = P.LogUniform(1, 1e4, name=name(f"scale_ratio_{state}_{i}"))
        p[name(f"shape_{state}_{i}")] = P.LogUniform(0.1, 10, name=name(f"shape_{state}_{i}"))
        p[name(f"weight_frac_{state}_{i - 1}")] = P.Uniform(0, 1, name=name(f"weight_frac_{state}_{i - 1}"))
    # Relocks cannot be shorter than the bridged gaps: 1 s below the shortest kept gap
    dead = (LOCK_LOSS_MIN_GAP_S - 1.0) / 3600 if state == "down" else 0.0
    p[name(f"initial_deadtime_{state}")] = P.DeltaFunction(dead, name=name(f"initial_deadtime_{state}"))
    return p


def detector_template_priors(run, det):
    """Template priors of det, with the numbers of components of its shipped template, as "det:<name>"."""
    from bilby.core import prior as P
    meta = read_json(FIT_DIR / "index.json")[f"{run}_{det}"]
    p = P.PriorDict()
    for state in ("up", "down"):
        p.update(template_priors(state, meta[f"ncomponents_{state}"], prefix=f"{det}:"))
    return p


def condition_priors(like):
    """Log-uniform priors of the condition parameters (and work-hours clocks) of a ConditionLikelihood."""
    from bilby.core import prior as P
    out = P.PriorDict()
    for n in like.param_names:
        c, key = n.split(":")[:2]
        if c.startswith("wh_"):
            lo, hi = WORK_PRIOR_BOUNDS[key]
            out[n] = P.Uniform(lo, hi, name=n) if key.endswith("hour") else P.LogUniform(lo, hi, name=n)
        elif key in PRIOR_BOUNDS and c in like.conds:
            out[n] = P.LogUniform(*PRIOR_BOUNDS[key], name=n)
    return out


def make_likelihood(run, detectors=None, joint=True, work_hours=False, shared_outages_in_data=True,
                    earthquake_hazard_form="generator", span=None):
    """(ConditionLikelihood, bilby PriorDict) of a run (or of span, GPS [start, end), within it): joint
    frees the templates (with the template fits' priors), otherwise each detector keeps its best
    template sample."""
    dets = run_detectors(run, detectors, shared_outages_in_data, fixed_templates=not joint,
                         earthquake_hazard_form=earthquake_hazard_form, span=span)
    tp = {d.name: detector_template_priors(run, d.name) for d in dets} if joint else {}
    like = ConditionLikelihood(dets, template_names={d: [n.split(":", 1)[1] for n in p] for d, p in tp.items()}
                               if joint else None, work_hours=work_hours)
    priors = condition_priors(like)
    for p in tp.values():
        priors.update(p)
    return like, priors


def bilby_likelihood(like):
    """A ConditionLikelihood as a bilby.Likelihood."""
    import bilby

    class _ConditionLikelihood(bilby.Likelihood):
        """bilby wrapper of a ConditionLikelihood."""
        def __init__(self):
            """Parameters: those of the wrapped likelihood."""
            super().__init__(parameters={n: None for n in like.param_names})

        def log_likelihood(self):
            """The wrapped likelihood at the current parameters."""
            return like(self.parameters)
    return _ConditionLikelihood()


def fit_config(run, detectors=None, joint=True, work_hours=False, shared_outages_in_data=True,
               earthquake_hazard_form="generator", span=None, **sampler):
    """The settings of a fit, as stored with its result (meta_data["fit_config"]) and its preset."""
    rs, re_ = span or OBSERVING_RUN_SPANS[run]
    return {"run": run, "detectors": list(detectors or RUN_DETECTORS[run]), "span_gps": [float(rs), float(re_)],
            "joint_templates": bool(joint), "work_hours": bool(work_hours),
            "shared_outages_in_data": bool(shared_outages_in_data), "earthquake_hazard_form": earthquake_hazard_form,
            "scheduled_exits_file": EXITS_FILE.name, "sampler": dict(sampler)}


def fit_run(run, outdir="cond_fits", label=None, detectors=None, joint=True, work_hours=False,
            shared_outages_in_data=True, earthquake_hazard_form="generator", span=None, nlive=1000, npool=1,
            **sampler_kwargs):
    """Nested sampling (dynesty, as for the shipped presets) of a run's conditions; returns the bilby
    Result, with the fit's settings in result.meta_data["fit_config"]."""
    import bilby
    like, priors = make_likelihood(run, detectors, joint, work_hours, shared_outages_in_data, earthquake_hazard_form, span)
    if label is None:
        label = f"{'joint' if joint else 'fixed'}_{'' if shared_outages_in_data else 'replay_'}{'work_' if work_hours else ''}{run}"
    kw = dict(sampler="dynesty", nlive=nlive, sample="rwalk", naccept=30, npool=npool, outdir=outdir, label=label,
              plot=False, seed=1, check_point_plot=False, resume=False)
    kw.update(sampler_kwargs)
    config = fit_config(run, detectors, joint, work_hours, shared_outages_in_data, earthquake_hazard_form, span,
                        **{k: v for k, v in kw.items() if k in ("sampler", "nlive", "sample", "naccept", "seed")})
    return bilby.run_sampler(likelihood=bilby_likelihood(like), priors=priors, meta_data={"fit_config": config}, **kw)


def _notes(run, config):
    """The description stored with an exported preset, from its fit settings."""
    if config is None:
        return ("Posterior samples of an exact-likelihood fit of the conditions of " + run + " (fit settings not "
                "recorded). GOOD/BAD stretches are exponential (shape 1). Scales in days.")
    parts = ["Posterior samples of an exact-likelihood fit (hidden Markov model over the GOOD/BAD states, nested "
             "sampling) of a network condition and one condition per detector"]
    if config["joint_templates"]:
        parts.append(f", jointly with the detectors' {run} templates (columns <detector>:<parameter>, used when a "
                     "detector runs on that template)")
    parts.append(". GOOD/BAD stretches are exponential (shape 1). ")
    if config["work_hours"]:
        parts.append("With work-hours clocks (columns wh_<detector>:<key>, used with the same sample's templates). ")
    parts.append("Fitted with the shared outages in the data, so use without shared_outages. " if config["shared_outages_in_data"]
                 else "Fitted with the shared outages censored, so use with shared_outages=<run>. ")
    parts.append(f"Earthquake hazard: {config['earthquake_hazard_form']} form. Scales in days.")
    return "".join(parts)


def condition_preset(posterior, run, nsample=2000, seed=0, fit_config=None):
    """
    A condition preset (samples, index entry) from the posterior of a joint fit, in the format of
    data/conditions: the condition parameters (exponential stretches: shape 1, scale = mean),
    each detector's template parameters and work-hours parameters (wh_<detector>:<key>, if fitted)
    of the same sample. fit_config (fit_run's result.meta_data["fit_config"]) goes into the index
    entry and the notes.
    """
    rng = np.random.default_rng(seed)
    conds = sorted({c.split(":")[0] for c in posterior.columns if c.startswith(("net:", "c_"))},
                   key=lambda c: (c != "net", c))
    dets = [c[2:] for c in conds if c.startswith("c_")]
    p = posterior.iloc[rng.choice(len(posterior), nsample, replace=len(posterior) < nsample)].reset_index(drop=True)
    out = {}
    for c in conds:
        out[f"{c}:scale_good_days"] = p[f"{c}:mean_good_days"]
        out[f"{c}:scale_bad_days"] = p[f"{c}:mean_bad_days"]
        out[f"{c}:shape"] = 1.0
        out[f"{c}:up_factor_bad"] = p[f"{c}:up_factor_bad"]
        out[f"{c}:down_factor_bad"] = p[f"{c}:down_factor_bad"]
    for d in dets:
        for col in [c for c in posterior.columns if c.startswith((f"{d}:", f"wh_{d}:"))]:
            out[col] = p[col]
    meta = {
        "file": f"{run}.csv",
        "conditions": {c: (dets if c == "net" else [c[2:]]) for c in conds},
        "templates": {d: f"{run}_{d}" for d in dets},
        "runs": [run],
        "notes": _notes(run, fit_config),
    }
    if fit_config is not None:
        meta["fit_config"] = dict(fit_config)
    return pd.DataFrame(out), meta


def export_preset(posterior, run, directory, nsample=2000, seed=0, fit_config=None):
    """Write a preset (condition_preset) to directory/<run>.csv and add it to directory/index.json."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    df, meta = condition_preset(posterior, run, nsample, seed, fit_config)
    df.to_csv(directory / meta["file"], index=False, float_format="%.6g")
    index_path = directory / "index.json"
    index = read_json(index_path) if index_path.exists() else {}
    index[run] = meta
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1)
    return directory / meta["file"]


def main(argv=None):
    """Command line: python -m duty_cycle.condition_fit RUN [options] (see --help)."""
    ap = argparse.ArgumentParser(description="Fit the condition processes of an observing run (exact likelihood).")
    ap.add_argument("run", choices=sorted(RUN_DETECTORS))
    ap.add_argument("--outdir", default="cond_fits")
    ap.add_argument("--fixed-templates", action="store_true", help="keep each template at its best sample")
    ap.add_argument("--work-hours", action="store_true", help="also fit work-hours clocks")
    ap.add_argument("--replay-shared", action="store_true",
                    help="censor the shared outages (for NetworkGenerator(shared_outages=run))")
    ap.add_argument("--earthquake-hazard", choices=EARTHQUAKE_HAZARD_FORMS, default="generator",
                    help="form of the earthquake competing hazard (see earthquake_hazard)")
    ap.add_argument("--span", nargs=2, type=float, metavar=("START", "END"),
                    help="fit only GPS [START, END) of the run (e.g. a training period)")
    ap.add_argument("--nlive", type=int, default=1000)
    ap.add_argument("--npool", type=int, default=1)
    ap.add_argument("--export", metavar="DIR", help="write the preset of the result to DIR")
    a = ap.parse_args(argv)
    result = fit_run(a.run, a.outdir, joint=not a.fixed_templates, work_hours=a.work_hours,
                     shared_outages_in_data=not a.replay_shared, earthquake_hazard_form=a.earthquake_hazard, span=a.span,
                     nlive=a.nlive, npool=a.npool)
    print(f"{a.run}: ln Z = {result.log_evidence:.2f} +- {result.log_evidence_err:.2f}, {len(result.posterior)} samples")
    if a.export:
        print("wrote", export_preset(result.posterior, a.run, a.export, fit_config=result.meta_data.get("fit_config")))


if __name__ == "__main__":
    main()
