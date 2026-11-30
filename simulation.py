"""Sensing function of a resonator array for an intruder of varying position
and radius, and simulated (noisy) measurements of it.

Example
-------
::

    params = Parameters()
    pairs = [(0, 4), (1, 3)]
    F = sensing_heatmap(params, pairs, 0.6)  # F[0] is F_15, F[1] is F_24
    save_results("five_chain.npz", F, params, pairs, intruder_radius=0.6)
    F, params, pairs, extra = load_results("five_chain.npz")

    r = np.linspace(0.1, 2, 100)
    F_r = sensing_radius(params, pairs, (3, 0), r)
    save_results("five_chain_radius.npz", F_r, params, pairs,
                 intruder_position=(3, 0), intruder_radii=r)

    # Noisy measurements at random intruder positions
    rng = np.random.RandomState(1)
    z = sample_positions(params, 100, 0.6, rng=rng)
    f = add_noise(sensing_points(params, pairs, z, 0.6), 0.1, rng)
"""

from dataclasses import asdict, fields

import numpy as np
from tqdm import tqdm

from capacitance_matrix import dilute_capacitance_matrix, sensing_function
from parameters import Parameters


def add_intruder(positions, radii, intruder_position, intruder_radius):
    """Positions and radii of a resonator array with an intruder appended.

    Parameters
    ----------
    positions : array_like, shape (N, d)
        Resonator centres.
    radii : array_like, shape (N,)
        Resonator radii before scaling by ``eps``.
    intruder_position : array_like, shape (d,)
        Intruder centre.
    intruder_radius : float
        Intruder radius before scaling by ``eps``.

    Returns
    -------
    positions : ndarray, shape (N + 1, d)
    radii : ndarray, shape (N + 1,)
    """
    positions = np.asarray(positions, dtype=float)
    radii = np.asarray(radii, dtype=float)
    return np.vstack([positions, intruder_position]), np.append(radii, intruder_radius)


def _min_distance(params, intruder_radius):
    """Distance from each resonator centre below which the intruder overlaps
    it, eps * (R_i + intruder_radius), shape (N,)."""
    return params.eps * (np.asarray(params.radii) + intruder_radius)


def _is_clear(params, intruder_position, min_distance):
    """Whether the intruder centre is at least ``min_distance`` from every
    resonator centre."""
    dist = np.linalg.norm(
        np.asarray(params.positions, dtype=float) - intruder_position, axis=-1
    )
    return bool(np.all(dist >= min_distance))


def _sensing_at(params, pairs, intruder_position, intruder_radius):
    """F_pq for every pair, for the array of ``params`` with one intruder.

    The matrix is built and diagonalised once and F_pq is computed from it
    for every pair. All the public functions below are loops over this.
    """
    positions, radii = add_intruder(
        params.positions, params.radii, intruder_position, intruder_radius
    )
    _, evecs = np.linalg.eigh(
        dilute_capacitance_matrix(positions, radii, params.eps)
    )
    return [sensing_function(evecs, p, q) for p, q in pairs]


def valid_positions(params, intruder_radius):
    """Grid points where the intruder overlaps no resonator.

    The intruder at z overlaps resonator i if
    |z - z_i| < eps * (intruder_radius + R_i).

    Parameters
    ----------
    params : Parameters
    intruder_radius : float
        Intruder radius before scaling by ``eps``.

    Returns
    -------
    ndarray of bool, shape (nx, ny)
        True at ``(params.x[i], params.y[j])`` if the intruder fits there.
    """
    X, Y = np.meshgrid(params.x, params.y, indexing="ij")
    grid = np.stack([X, Y], axis=-1)                       # (nx, ny, 2)
    positions = np.asarray(params.positions)               # (N, 2)
    dist = np.linalg.norm(grid[:, :, None, :] - positions, axis=-1)
    return np.all(dist >= _min_distance(params, intruder_radius), axis=-1)


def sensing_heatmap(params, pairs, intruder_radius):
    """F_pq over the grid of intruder positions.

    Parameters
    ----------
    params : Parameters
    pairs : list of (int, int)
        Pairs (p, q), 0-indexed, e.g. from
        ``CapacitanceMatrix.get_latently_symmetric_pairs``.
    intruder_radius : float
        Intruder radius before scaling by ``eps``.

    Returns
    -------
    ndarray, shape (len(pairs), nx, ny)
        ``F[k, i, j]`` is F for ``pairs[k]`` with the intruder at
        ``(params.x[i], params.y[j])``, and NaN where the intruder overlaps
        a resonator.
    """
    valid = valid_positions(params, intruder_radius)
    F = np.full((len(pairs), params.nx, params.ny), np.nan)
    for i, x in enumerate(tqdm(params.x, desc="Simulating")):
        for j, y in enumerate(params.y):
            if valid[i, j]:
                F[:, i, j] = _sensing_at(params, pairs, (x, y), intruder_radius)
    return F


def sensing_joint_heatmap(params, pairs, intruder_radii):
    """F_pq over intruder radii and the grid of intruder positions.

    Returns
    -------
    ndarray, shape (len(pairs), M, nx, ny)
        ``F[k, m]`` is ``sensing_heatmap`` for intruder radius
        ``intruder_radii[m]`` at ``pairs[k]``.
    """
    return np.stack(
        [sensing_heatmap(params, pairs, r) for r in intruder_radii],
        axis=1,
    )


def sensing_radius(params, pairs, intruder_position, intruder_radii):
    """F_pq at a fixed intruder position, for a range of intruder radii.

    Only the resonator array (``positions``, ``radii``) and ``eps`` are
    taken from ``params``.

    Parameters
    ----------
    params : Parameters
    pairs : list of (int, int)
        Pairs (p, q), 0-indexed.
    intruder_position : array_like, shape (d,)
        Intruder centre.
    intruder_radii : array_like, shape (M,)
        Intruder radii before scaling by ``eps``.

    Returns
    -------
    ndarray, shape (len(pairs), M)
        ``F[k, m]`` is F for ``pairs[k]`` with intruder radius
        ``intruder_radii[m]``, and NaN where the intruder overlaps a
        resonator.
    """
    intruder_radii = np.asarray(intruder_radii, dtype=float)
    F = np.full((len(pairs), len(intruder_radii)), np.nan)
    for m, r in enumerate(intruder_radii):
        if _is_clear(params, intruder_position, _min_distance(params, r)):
            F[:, m] = _sensing_at(params, pairs, intruder_position, r)
    return F


def sensing_points(params, pairs, intruder_positions, intruder_radius):
    """F_pq for an intruder at each of a list of positions.

    Only the resonator array (``positions``, ``radii``) and ``eps`` are
    taken from ``params``.

    Parameters
    ----------
    params : Parameters
    pairs : list of (int, int)
        Pairs (p, q), 0-indexed.
    intruder_positions : array_like, shape (P, d)
        Intruder centres.
    intruder_radius : float
        Intruder radius before scaling by ``eps``.

    Returns
    -------
    ndarray, shape (len(pairs), P)
        ``F[k, m]`` is F for ``pairs[k]`` with the intruder at
        ``intruder_positions[m]``, and NaN where the intruder overlaps a
        resonator.
    """
    intruder_positions = np.asarray(intruder_positions, dtype=float)
    min_distance = _min_distance(params, intruder_radius)
    F = np.full((len(pairs), len(intruder_positions)), np.nan)
    for m, z in enumerate(intruder_positions):
        if _is_clear(params, z, min_distance):
            F[:, m] = _sensing_at(params, pairs, z, intruder_radius)
    return F


def sample_positions(params, n, intruder_radius, domain=None, decimals=2,
                     rng=None):
    """Random intruder positions where the intruder overlaps no resonator.

    Each position is drawn uniformly, x first and then y, rounded to
    ``decimals`` decimal places, and rejected if the intruder there would
    overlap a resonator, i.e. if |z - z_i| < eps * (intruder_radius + R_i).
    Drawing one position at a time in this order means that a given seed
    always gives the same positions.

    Parameters
    ----------
    params : Parameters
    n : int
        Number of positions.
    intruder_radius : float
        Intruder radius before scaling by ``eps``, used for the overlap
        check.
    domain : tuple (x_min, x_max, y_min, y_max), optional
        Sampling domain. Defaults to the grid of ``params``.
    decimals : int or None
        Decimal places to round to, or None for no rounding. With 2 and a
        grid spacing of 0.01, the positions lie on the grid.
    rng : numpy.random.RandomState or numpy.random.Generator, optional
        Random number generator, created once per script, e.g.
        ``np.random.RandomState(1)``, and passed to every function that
        draws random numbers. Defaults to ``np.random``, so that
        ``np.random.seed`` also works.

    Returns
    -------
    ndarray, shape (n, 2)
    """
    rng = np.random if rng is None else rng
    if domain is None:
        domain = (params.x_min, params.x_max, params.y_min, params.y_max)
    x_min, x_max, y_min, y_max = domain
    min_distance = _min_distance(params, intruder_radius)

    samples = []
    while len(samples) < n:
        x = rng.uniform(x_min, x_max)
        y = rng.uniform(y_min, y_max)
        if decimals is not None:
            x, y = np.round(x, decimals), np.round(y, decimals)
        if _is_clear(params, (x, y), min_distance):
            samples.append((x, y))
    return np.array(samples)


def add_noise(F, std, rng=None):
    """Multiplicative measurement noise, F (1 + eta) with eta ~ N(0, std^2).

    The noise is drawn pair by pair, in the order of the first axis of F.

    Parameters
    ----------
    F : array_like, shape (n_pairs, ...)
        Noise-free values, e.g. from ``sensing_points``.
    std : float
        Standard deviation of eta.
    rng : numpy.random.RandomState or numpy.random.Generator, optional
        Random number generator (see ``sample_positions``). Defaults to
        ``np.random``.

    Returns
    -------
    ndarray, same shape as F
    """
    rng = np.random if rng is None else rng
    F = np.asarray(F, dtype=float)
    eta = np.array([rng.normal(0.0, std, size=np.shape(f)) for f in F])
    return F * (1 + eta)


def save_results(path, F, params, pairs, **extra):
    """Save F together with the parameters and pairs used to compute it.

    The ``.npz`` file holds ``F``, ``pairs``, every field of ``params``
    (``positions``, ``radii``, ``eps``, ``x_min``, ..., ``ny``) and any extra
    arrays passed as keyword arguments, such as the intruder radius used in
    ``sensing_heatmap``, or the intruder position and radii used in
    ``sensing_radius``. Load it with ``load_results``, or with
    ``np.load(path)``.

    Parameters
    ----------
    path : str
        File name; ``.npz`` is appended if missing.
    F : ndarray
        Output of ``sensing_heatmap``, ``sensing_radius``, etc.
    params : Parameters
        The parameters used to compute ``F``.
    pairs : list of (int, int)
        The pairs used to compute ``F``, in the same order.
    **extra : array_like
        Further arrays to save, under the given names.
    """
    np.savez(path, F=F, pairs=np.asarray(pairs), **asdict(params), **extra)


def load_results(path):
    """Load a .npz file written by ``save_results``.

    Parameters missing from the file take their default values.

    Returns
    -------
    F : ndarray
    params : Parameters
    pairs : list of (int, int)
    extra : dict of ndarray
        The extra arrays passed to ``save_results``, by name.
    """
    with np.load(path) as data:
        names = [f.name for f in fields(Parameters) if f.name in data.files]
        values = {name: data[name] for name in names}
        params = Parameters(**{
            name: value.item() if value.ndim == 0 else value
            for name, value in values.items()
        })
        pairs = [tuple(pq) for pq in data["pairs"].tolist()]
        extra = {
            name: data[name]
            for name in data.files
            if name not in {"F", "pairs", *names}
        }
        return data["F"], params, pairs, extra
