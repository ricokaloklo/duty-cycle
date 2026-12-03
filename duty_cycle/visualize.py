"""Plot a state time series."""
import numpy as np
from matplotlib import pyplot as plt

from . import _UP, _DOWN
from .utils import find_contiguous_up_and_down_segments

def visualize_duty_cycle(bit_ts, dt, use_tex=True):
    """
    Plot a state time series: UP segments shaded green, DOWN segments red and hatched.

    Parameters
    ----------
    bit_ts : array_like
        State per step (_UP or _DOWN).
    dt : float
        Step length, in units of the total duration (the x axis is t/T).
    use_tex : bool, optional
        Render the labels with LaTeX (needs a TeX installation). The setting only applies to
        this figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    with plt.rc_context({"text.usetex": use_tex}):
        return _plot_duty_cycle(bit_ts, dt)


def _plot_duty_cycle(bit_ts, dt):
    """The figure of visualize_duty_cycle (with the current rcParams)."""
    fig = plt.figure(dpi=150, figsize=(6, 2))
    ax = fig.gca()

    cont_up_segments, cont_down_segments = find_contiguous_up_and_down_segments(bit_ts)
    
    # Plot the UP segments
    for up_segment in cont_up_segments:
        ax.plot(
            np.arange(up_segment[0], up_segment[1]+1, 1)*dt, 
            bit_ts[up_segment[0]:up_segment[1]+1], 
            color="tab:green",
            linewidth=2,
        )
        ax.fill_between(
            np.arange(up_segment[0], up_segment[1]+1, 1)*dt,
            0, 1,
            color="tab:green",
            alpha=0.3,
            rasterized=True,
        )
    # Plot the DOWN segments
    for down_segment in cont_down_segments:
        ax.plot(
            np.arange(down_segment[0], down_segment[1]+1, 1)*dt, 
            bit_ts[down_segment[0]:down_segment[1]+1], 
            color="tab:red",
            linewidth=2,
        )
        ax.fill_between(
            np.arange(down_segment[0], down_segment[1]+1, 1)*dt,
            0, 1,
            color="tab:red",
            alpha=0.3,
            hatch="////",
            rasterized=True,
        )

    ax.set_ylabel(r"${\rm detector\;state}$", fontsize=12)
    ax.set_yticks([_UP, _DOWN], [r"${\rm UP}$", r"${\rm DOWN}$"])

    ax.axvline(0.0, color="gray", linewidth=0.8, alpha=0.5)
    ax.axvline(1.0, color="gray", linewidth=0.8, alpha=0.5)
    ax.axhline(_UP, color="gray", linewidth=0.8, alpha=0.5)
    ax.axhline(_DOWN, color="gray", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"$t/T$", fontsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)
    return fig

# Define aliases for the functions
plot_duty_cycle = visualize_duty_cycle
