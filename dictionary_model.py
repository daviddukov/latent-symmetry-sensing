"""Dictionary-based model for the position, or the radius and position, of
an intruder.

Example
-------
Position of an intruder of known radius, five-resonator chain::

    params = replace(FIVE_CHAIN, x_min=0.0, y_min=0.0, nx=401, ny=301)
    pairs = [(0, 4), (1, 3)]
    model = DictionaryModel(sensing_heatmap(params, pairs, 0.6),
                            (params.x, params.y))

    rng = np.random.RandomState(1)
    true = sample_positions(params, 100, 0.6, rng=rng)
    F = sensing_points(params, pairs, true, 0.6)           # (2, 100)
    predicted = np.array([model.predict(f)[0] for f in F.T])
    mean_distance(true, predicted)

Joint radius and position, horseshoe::

    r = np.round(np.linspace(0.1, 1.0, 10), 2)
    pairs = [(0, 5), (1, 4), (2, 3)]
    model = DictionaryModel(sensing_joint_heatmap(HORSESHOE, pairs, r),
                            (r, HORSESHOE.x, HORSESHOE.y))
    f = sensing_points(HORSESHOE, pairs, [(-0.98, 4.33)], 0.9)[:, 0]
    model.predict(f)                                       # rows (r, x, y)
"""

import numpy as np


class DictionaryModel:
    """Dictionary-based model.

    The dictionary holds F_pq on a grid of intruder parameters, e.g. the
    positions (x, y) as returned by ``sensing_heatmap``, or (r, x, y) as
    returned by ``sensing_joint_heatmap``. Given observations f_pq, the
    prediction is the grid point minimising

        F_loss = sum_pq | F_pq - f_pq |.

    For a prediction from a single pair k, use ``F_dict[[k]]`` and pass one
    observation.

    Parameters
    ----------
    F_dict : array_like, shape (n_pairs, n_1, ..., n_d)
        F_pq over the grid, NaN where the intruder overlaps a resonator.
    axes : tuple of d arrays
        Grid values along each axis of ``F_dict`` after the first, e.g.
        ``(params.x, params.y)`` or ``(radii, params.x, params.y)``.
    """

    def __init__(self, F_dict, axes):
        F_dict = np.asarray(F_dict, dtype=float)
        axes = tuple(np.asarray(a, dtype=float) for a in axes)
        if F_dict.shape[1:] != tuple(len(a) for a in axes):
            raise ValueError("The shape of F_dict does not match the axes.")
        self.F_dict = F_dict
        self.axes = axes

    def _per_pair(self, f):
        """Observations reshaped to broadcast against ``F_dict``."""
        f = np.asarray(f, dtype=float)
        return f.reshape(-1, *[1] * len(self.axes))

    def loss(self, f):
        """F_loss over the grid for observations ``f``, one per pair."""
        return np.sum(np.abs(self.F_dict - self._per_pair(f)), axis=0)

    def predict(self, f, atol=1e-7):
        """Grid points that minimise F_loss.

        Every grid point whose loss is within ``np.isclose(..., atol=atol)``
        of the minimum is returned, so a prediction that is not unique gives
        several points.

        Parameters
        ----------
        f : array_like, shape (n_pairs,)
            Observations, in the same order as the pairs of ``F_dict``.
        atol : float
            Absolute tolerance for ties with the minimum.

        Returns
        -------
        ndarray, shape (n_candidates, d)
            Predicted grid points, e.g. rows (x, y) or (r, x, y).
        """
        loss = self.loss(f)
        index = np.nonzero(np.isclose(loss, np.nanmin(loss), atol=atol))
        return np.column_stack([a[i] for a, i in zip(self.axes, index)])

    def confidence_region(self, f, std, num_stds=1.96):
        """Grid points consistent with noisy observations, for each pair.

        Pair k's region is where ``F_dict[k]`` lies in the band returned by
        ``confidence_band``. Their intersection is ``region.all(axis=0)``.

        Returns
        -------
        ndarray of bool, same shape as ``F_dict``
        """
        low, high = confidence_band(f, std, num_stds)
        return ((self.F_dict >= self._per_pair(low))
                & (self.F_dict <= self._per_pair(high)))


def confidence_band(f, std, num_stds=1.96):
    """Range of F values consistent with noisy observations f.

    For f = F (1 + eta) with eta ~ N(0, std^2), taking logarithms gives
    log f = log F + log(1 + eta), approximately log F + eta. So log F lies
    within ``num_stds * std`` of log f, with 95% confidence for
    ``num_stds = 1.96``.

    Parameters
    ----------
    f : array_like
        Noisy observations.
    std : float
        Standard deviation of eta.
    num_stds : float
        Width of the band in standard deviations.

    Returns
    -------
    low, high : ndarray
        ``f * exp(-num_stds * std)`` and ``f * exp(num_stds * std)``.
    """
    f = np.asarray(f, dtype=float)
    delta = num_stds * std
    return f * np.exp(-delta), f * np.exp(delta)


def mean_distance(true_points, predicted_points):
    """Mean Euclidean distance between true and predicted points.

    Zero, up to tolerance, when every point is recovered exactly.

    Parameters
    ----------
    true_points, predicted_points : array_like, shape (n, d)
    """
    diff = (np.asarray(true_points, dtype=float)
            - np.asarray(predicted_points, dtype=float))
    return np.mean(np.linalg.norm(diff, axis=-1))
