"""Distributions of segment durations."""
import numpy as np
from scipy.special import gammaln, logsumexp


class ShiftedWeibullMixture:
    """
    Mixture of Weibull distributions after a common dead time.

    X = t_dead + Y, where Y follows component i, a Weibull distribution with scale
    scales[i] and shape shapes[i], with probability weights[i]. A single component is
    the shifted Weibull distribution of WeibullVLMC.

    Parameters
    ----------
    weights : array_like
        Non-negative mixture weights summing to one.
    scales, shapes : array_like
        Positive Weibull scales and shapes, one per component.
    t_dead : float, optional
        Dead time before which no segment can end. By default 0.
    """
    def __init__(self, weights, scales, shapes, t_dead=0.0):
        """Arguments as in the class docstring; raises ValueError for invalid values."""
        self.weights = np.atleast_1d(np.asarray(weights, dtype=float))
        self.scales = np.atleast_1d(np.asarray(scales, dtype=float))
        self.shapes = np.atleast_1d(np.asarray(shapes, dtype=float))
        self.t_dead = float(t_dead)
        if not (len(self.weights) == len(self.scales) == len(self.shapes)):
            raise ValueError("weights, scales and shapes must have the same length")
        if np.any(self.weights < 0) or not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("weights must be non-negative and sum to one")
        if np.any(self.scales <= 0) or np.any(self.shapes <= 0) or self.t_dead < 0:
            raise ValueError("scales and shapes must be positive and t_dead non-negative")
        with np.errstate(divide="ignore"):
            self._logw = np.log(self.weights)

    def logsf(self, t):
        """log P(X > t)."""
        t = np.asarray(t, dtype=float)
        z = np.clip(t - self.t_dead, 0.0, None)[..., None] / self.scales
        return logsumexp(self._logw - z**self.shapes, axis=-1)

    def logpdf(self, t):
        """log density; -inf for t <= t_dead."""
        t = np.asarray(t, dtype=float)
        z = (t - self.t_dead)[..., None] / self.scales
        positive = z > 0
        zs = np.where(positive, z, 1.0)
        comp = self._logw + np.log(self.shapes / self.scales) + (self.shapes - 1.0) * np.log(zs) - zs**self.shapes
        comp = np.where(positive, comp, -np.inf)
        return logsumexp(comp, axis=-1)

    def cdf(self, t):
        """P(X <= t)."""
        return -np.expm1(self.logsf(t))

    def sample(self, size, rng):
        """Draw durations."""
        idx = rng.choice(len(self.weights), size=size, p=self.weights)
        return self.t_dead + self.scales[idx] * rng.standard_exponential(size) ** (1.0 / self.shapes[idx])

    def mean(self):
        """Mean duration."""
        return self.t_dead + np.sum(self.weights * self.scales * np.exp(gammaln(1.0 + 1.0 / self.shapes)))
