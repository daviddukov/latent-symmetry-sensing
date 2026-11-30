"""Plotting of resonator arrays and heatmaps of F_pq, in the style of the
paper's figures.

The style uses the SciencePlots package and the cmocean colour maps. Both
are optional: without ``use_paper_style`` the plots use the default
matplotlib style, and any matplotlib colour map can be passed as ``cmap``.

Example
-------
::

    use_paper_style()
    fig, ax = plt.subplots()
    plot_heatmap(ax, params, F[0], pair=(0, 4))
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


def use_paper_style():
    """Matplotlib style of the paper (requires SciencePlots)."""
    import scienceplots  # noqa: F401, registers the styles

    plt.style.use(["science", "high-vis", "grid"])
    plt.rcParams["text.usetex"] = False


def plot_resonators(ax, centres, radius, color="grey", label=None,
                    zorder=None):
    """Draw resonators as discs.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    centres : array_like, shape (N, 2)
    radius : float or array_like, shape (N,)
        Physical radii, e.g. ``eps * R_i``.
    color : str
    label : str, optional
        Legend label, attached to the first disc.
    zorder : float, optional
    """
    radius = np.broadcast_to(radius, len(centres))
    for i, (centre, rad) in enumerate(zip(centres, radius)):
        ax.add_patch(Circle(centre, radius=rad, color=color, linewidth=2,
                            label=label if i == 0 else None, zorder=zorder))


def plot_heatmap(ax, params, F, pair=None, vmin=None, vmax=None, cmap=None):
    """Heatmap of F_pq over the grid of intruder positions, with the
    resonators on top and the pair (p, q) in red.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    params : Parameters
        The parameters used to compute ``F``.
    F : array_like, shape (nx, ny)
        F_pq over the grid, e.g. ``sensing_heatmap(params, pairs)[k]``.
    pair : (int, int), optional
        Resonators to highlight (0-indexed).
    vmin, vmax : float, optional
        Colour scale limits.
    cmap : matplotlib colour map, optional
        Defaults to cmocean's ``thermal``, as in the paper.

    Returns
    -------
    matplotlib.image.AxesImage
        For use with ``fig.colorbar``.
    """
    if cmap is None:
        import cmocean

        cmap = cmocean.cm.thermal
    dx, dy = params.dx, params.dy
    extent = [params.x_min - dx / 2, params.x_max + dx / 2,
              params.y_min - dy / 2, params.y_max + dy / 2]
    heatmap = ax.imshow(np.asarray(F).T, extent=extent, origin="lower",
                        aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    centres = np.asarray(params.positions)
    radii = params.eps * np.asarray(params.radii)
    plot_resonators(ax, centres, radii)
    if pair is not None:
        pair = list(pair)
        plot_resonators(ax, centres[pair], radii[pair], color="red",
                        label=f"Resonators {tuple(pair)}")
    return heatmap
