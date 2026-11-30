"""Parameters of a resonator array and the grid of intruder positions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Parameters:
    """Resonator array and grid of intruder positions.

    Resonator i is a sphere of radius ``eps * radii[i]`` centred at
    ``positions[i]``. The intruder radius is not stored here, as it is one of
    the unknowns; it is passed to the functions in ``simulation.py``.

    An instance is read-only. To change a value, create a new instance, e.g.
    ``Parameters(eps=0.05)``.

    Attributes
    ----------
    positions : tuple of tuples, shape (N, d)
        Resonator centres.
    radii : tuple, shape (N,)
        Resonator radii before scaling by ``eps``.
    eps : float
        Dilute regime scaling parameter.
    x_min, x_max, y_min, y_max : float
        Domain of intruder positions.
    nx, ny : int
        Number of grid points in x and y.
    """

    positions: tuple = (
        (-2.0, 0.0), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
    )
    radii: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)
    eps: float = 0.1
    x_min: float = -4.0
    x_max: float = 4.0
    y_min: float = -3.0
    y_max: float = 3.0
    nx: int = 801
    ny: int = 601

    def __post_init__(self):
        # Store as tuples so that the values cannot be modified in place
        object.__setattr__(
            self, "positions", tuple(tuple(map(float, z)) for z in self.positions)
        )
        object.__setattr__(self, "radii", tuple(map(float, self.radii)))

    @property
    def x(self):
        """Grid points along x-axis."""
        return np.linspace(self.x_min, self.x_max, self.nx)

    @property
    def y(self):
        """Grid points along y-axis."""
        return np.linspace(self.y_min, self.y_max, self.ny)

    @property
    def dx(self):
        """Grid spacing in x."""
        return (self.x_max - self.x_min) / (self.nx - 1)

    @property
    def dy(self):
        """Grid spacing in y."""
        return (self.y_max - self.y_min) / (self.ny - 1)
