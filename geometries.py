"""Resonator arrays studied in the paper.

Each array is a ``Parameters`` instance holding the resonator positions and
radii, ``eps = 0.1`` and the grid of intruder positions. Use
``dataclasses.replace`` for a variant, e.g. ``replace(HORSESHOE, eps=0.05)``.

The latently symmetric pairs are listed 0-indexed next to each array.
"""

from parameters import Parameters

# Five resonators in a line.
# Latently symmetric pairs: (0, 4), (1, 3).
FIVE_CHAIN = Parameters()

# Horseshoe, mirror symmetric about the line y = 0.
# Latently symmetric pairs: (0, 5), (1, 4), (2, 3).
HORSESHOE = Parameters(
    positions=((1, 2), (0, 2), (-1, 1), (-1, -1), (0, -2), (1, -2)),
    radii=(1.0,) * 6,
    x_min=-4.0, x_max=5.0, y_min=0.0, y_max=5.0,
    nx=901, ny=501,
)

# Ten resonators without a geometric symmetry. The eight resonators other
# than the latently symmetric pair are symmetric about the origin.
# Latently symmetric pair: (2, 6).
ASYMMETRIC = Parameters(
    positions=((-2, 2), (-1, 1), (1, 2), (2, 2), (1, 1),
               (1, -1), (2, -1), (2, -2), (-1, -1), (-2, -2)),
    radii=(1.0,) * 10,
    x_min=-7.0, x_max=7.0, y_min=-7.0, y_max=7.0,
    nx=1401, ny=1401,
)

# Nine resonators, mirror symmetric about the line x = 0.
# Latently symmetric pairs: (0, 6), (1, 7), (2, 4), (3, 5).
SPARSE = Parameters(
    positions=((-5, 2), (-5, -2), (-1, 2), (-1, -2),
               (1, 2), (1, -2), (5, 2), (5, -2), (0, 2)),
    radii=(1.0,) * 9,
    x_min=0.0, x_max=20.0, y_min=-10.0, y_max=10.0,
    nx=2001, ny=2001,
)
