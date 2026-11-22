import numpy as np
from matplotlib import pyplot as plt

from . import _UP, _DOWN
from .utils import find_contiguous_up_and_down_segments

def visualize_duty_cycle(bit_ts, dt, use_tex=True):
    original_rcParams = plt.rcParams.copy()
    if use_tex:
        plt.rcParams.update({
            "text.usetex": True,
        })
    else:
        plt.rcParams.update({
            "text.usetex": False,
        })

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

    ax.axvline(0.0, color="grey", linewidth=0.8, alpha=0.5)
    ax.axvline(1.0, color="grey", linewidth=0.8, alpha=0.5)
    ax.axhline(_UP, color="grey", linewidth=0.8, alpha=0.5)
    ax.axhline(_DOWN, color="grey", linewidth=0.8, alpha=0.5)
    ax.set_xlabel(r"$t/T$", fontsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)

    plt.rcParams = original_rcParams
    return fig

def visualize_posterior(
    posterior_samples,
    names=None,
    labels=None,
    truths=None,
    **kwargs,
):
    import getdist
    from getdist import plots

    # Strip the '$' at the beginning and end of each label, if they exist
    _labels = [ label[1:-1] if (isinstance(label, str) and label.startswith("$") and label.endswith("$")) else label for label in labels ] if labels is not None else None
    samples = getdist.MCSamples(samples=posterior_samples, names=names, labels=_labels)

    g = plots.get_subplot_plotter(width_inch=9, scaling=False, rc_sizes=True)
    g.settings.figure_legend_frame = False
    g.settings.legend_fontsize = 12

    _ = g.triangle_plot(
        [samples],
        **kwargs,
    )

    if truths is not None:
        g.add_param_markers(truths, color="grey", ls="--", lw=1.2)

    return g

# Define aliases for the functions
plot_duty_cycle = visualize_duty_cycle
plot_posterior = visualize_posterior
