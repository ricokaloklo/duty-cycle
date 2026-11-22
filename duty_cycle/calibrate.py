"""
Calibrate simulator parameters by matching summary statistics (neural posterior estimation).

Some parts of the duty-cycle model have no tractable likelihood, e.g. a latent condition
process shared by several detectors. Their parameters can still be calibrated: simulate
summary statistics (weekly duty-factor correlations, variability, ...) over the prior, train
a neural posterior estimator, and condition it on the statistics of the real data. Nothing
here is specific to ground-based detectors.

Example
-------
>>> def simulate(theta, seed):
...     ...                      # build and run a simulation with parameters theta
...     return np.array([...])   # summary statistics
>>> result = calibrate(simulate, prior, observed_stats, nsimulation=5000, ncore=30)
>>> samples = result["posterior"].sample((1000,), x=result["observed"])
"""
import multiprocessing as mp

import numpy as np
import torch
import tqdm

_SIMULATE = None


def _init_worker(simulate):
    global _SIMULATE
    _SIMULATE = simulate


def _run_one(args):
    theta, seed = args
    try:
        return np.asarray(_SIMULATE(theta, seed), dtype=float)
    except Exception:
        return None


def simulate_summaries(simulate, thetas, ncore=1, seed=None, progress=True):
    """
    Simulate summary statistics for each parameter vector, in parallel.

    Parameters
    ----------
    simulate : callable
        simulate(theta, seed) -> 1D array of summary statistics; theta is a 1D numpy array
        and seed a np.random.SeedSequence for this simulation only.
    thetas : array_like of shape (n, n_params)
    ncore : int, optional
        Number of worker processes (fork). By default 1.
    seed : int or None, optional
        Root seed; every simulation gets an independent child seed.
    progress : bool, optional

    Returns
    -------
    stats : np.ndarray of shape (n, n_stats)
        NaN rows for simulations that failed.
    """
    thetas = np.asarray(thetas, dtype=float)
    seeds = np.random.SeedSequence(seed).spawn(len(thetas))
    args = list(zip(thetas, seeds))
    if ncore > 1:
        with mp.get_context("fork").Pool(ncore, initializer=_init_worker, initargs=(simulate,)) as pool:
            results = list(tqdm.tqdm(pool.imap(_run_one, args, chunksize=4), total=len(args), disable=not progress))
    else:
        _init_worker(simulate)
        results = [_run_one(a) for a in tqdm.tqdm(args, disable=not progress)]
    nstat = next(len(r) for r in results if r is not None)
    return np.array([r if r is not None and len(r) == nstat else np.full(nstat, np.nan) for r in results])


def train_posterior(thetas, stats, prior, density_estimator="maf", device="cpu", show_progress_bars=True, **train_kwargs):
    """
    Train a neural posterior estimator on simulated (theta, statistics) pairs.

    Rows with non-finite statistics are dropped.

    Returns
    -------
    posterior : sbi posterior
    """
    from sbi.inference import NPE
    thetas = torch.as_tensor(np.asarray(thetas), dtype=torch.float32)
    stats = torch.as_tensor(np.asarray(stats), dtype=torch.float32)
    ok = torch.isfinite(stats).all(dim=1)
    inference = NPE(prior=prior, density_estimator=density_estimator, device=device, show_progress_bars=show_progress_bars)
    estimator = inference.append_simulations(thetas[ok], stats[ok]).train(**train_kwargs)
    return inference.build_posterior(estimator)


def calibrate(simulate, prior, observed, nsimulation=5000, ncore=1, seed=None, **train_kwargs):
    """
    Calibrate parameters by neural posterior estimation on summary statistics.

    Parameters
    ----------
    simulate : callable
        simulate(theta, seed) -> summary statistics, see simulate_summaries.
    prior : torch distribution
        Prior over theta (e.g. sbi.utils.BoxUniform, possibly over log-parameters).
    observed : array_like
        Summary statistics of the real data.
    nsimulation : int, optional
    ncore : int, optional
    seed : int or None, optional

    Returns
    -------
    result : dict
        "posterior", "thetas", "stats" (the training set) and "observed" (a tensor).
    """
    thetas = prior.sample((nsimulation,)).numpy()
    stats = simulate_summaries(simulate, thetas, ncore=ncore, seed=seed)
    posterior = train_posterior(thetas, stats, prior, **train_kwargs)
    observed = torch.as_tensor(np.asarray(observed), dtype=torch.float32)
    return {"posterior": posterior, "thetas": thetas, "stats": stats, "observed": observed}
