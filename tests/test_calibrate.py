import numpy as np
import torch
from sbi.utils import BoxUniform

from duty_cycle.calibrate import calibrate, simulate_summaries


def _gaussian_stats(theta, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(theta[0], np.exp(theta[1]), size=200)
    return np.array([x.mean(), np.log(x.std())])


def test_simulate_summaries_seeds_are_independent():
    thetas = np.zeros((6, 2))
    stats = simulate_summaries(_gaussian_stats, thetas, ncore=3, seed=1, progress=False)
    assert len(np.unique(stats[:, 0])) == 6
    again = simulate_summaries(_gaussian_stats, thetas, ncore=1, seed=1, progress=False)
    np.testing.assert_allclose(stats, again)


def test_calibrate_recovers_gaussian_parameters():
    torch.manual_seed(0)
    prior = BoxUniform(low=torch.tensor([-2.0, -1.5]), high=torch.tensor([2.0, 0.5]))
    truth = np.array([0.7, -0.5])
    observed = _gaussian_stats(truth, np.random.SeedSequence(99))
    res = calibrate(_gaussian_stats, prior, observed, nsimulation=2000, ncore=4, seed=2,
                    show_train_summary=False)
    samples = res["posterior"].sample((2000,), x=res["observed"], show_progress_bars=False).numpy()
    assert np.all(np.abs(samples.mean(0) - truth) < 3 * samples.std(0) + 0.05)
    assert samples[:, 0].std() < 0.2
