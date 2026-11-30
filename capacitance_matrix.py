"""Capacitance matrix of a resonator array and its latent symmetries.

Indexing
--------
Resonators are indexed from 0, whereas the paper labels them from 1. For
example, the paper's F_15 is ``sensing_function(0, 4)``.

Example
-------
::

    positions = [(-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0)]
    radii = [1.0] * 5
    C = CapacitanceMatrix(dilute_capacitance_matrix(positions, radii, eps=0.1))
    pairs = C.get_latently_symmetric_pairs()

    # Add an intruder of radius 0.6 at (3, 0) and measure F_15
    C_tilde = CapacitanceMatrix(
        dilute_capacitance_matrix(positions + [(3, 0)], radii + [0.6], eps=0.1)
    )
    F15 = C_tilde.sensing_function(0, 4)
"""

import itertools
from functools import cached_property

import numpy as np


def dilute_capacitance_matrix(positions, radii, eps):
    """Dilute capacitance matrix of an array of spherical resonators.

    Resonator i is a sphere of radius ``eps * radii[i]`` centred at
    ``positions[i]``, so that Cap_B = 4 pi R_i and

        C_ii = eps * 4 pi R_i,
        C_ij = -eps^2 (4 pi R_i)(4 pi R_j) / (4 pi |z_i - z_j|),   i != j.

    Adding an intruder amounts to appending its position and radius
    to ``positions`` and ``radii``.

    This is the only system-specific part of the code: to study a different
    resonator system, replace this function with one that returns that
    system's (real, symmetric) capacitance matrix and pass the result to
    ``CapacitanceMatrix``.

    Parameters
    ----------
    positions : array_like, shape (N, d)
        Resonator centres z_i, in 2D or 3D.
    radii : array_like, shape (N,)
        Radii R_i before scaling by ``eps``.
    eps : float
        Dilute scaling parameter.

    Returns
    -------
    ndarray, shape (N, N)
    """
    positions = np.asarray(positions, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if positions.ndim != 2 or len(positions) != len(radii):
        raise ValueError("positions must have shape (N, d) and radii shape (N,).")

    dist = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    if np.any(dist < eps * (radii[:, None] + radii[None, :])):
        raise ValueError("Two resonators overlap.")

    cap = 4 * np.pi * radii
    C = -eps**2 * np.outer(cap, cap) / (4 * np.pi * dist)
    np.fill_diagonal(C, eps * cap)
    return C


def sensing_function(evecs, p, q):
    """Sensing function F_pq.

    F_pq = (1/N) sum_k | |v_kp| - |v_kq| |, where v_kp is the p-th entry
    of the k-th eigenvector. Applied to the matrix of an array with an
    intruder, N becomes N + 1 as in the paper.

    If the matrix has a repeated eigenvalue, its eigenvectors are not unique
    and F_pq is not well defined.

    Parameters
    ----------
    evecs : ndarray, shape (N, N)
        Orthonormal eigenvectors as columns, as returned by
        ``np.linalg.eigh``.
    p, q : int
        Resonator indices (0-indexed).
    """
    return np.mean(np.abs(np.abs(evecs[p]) - np.abs(evecs[q])))


class CapacitanceMatrix:
    """A real symmetric capacitance matrix, its eigenvectors and latent symmetries.

    Nothing here depends on how the matrix was obtained, so any real
    symmetric matrix can be used.

    Parameters
    ----------
    C : array_like, shape (N, N)
        Real symmetric matrix.

    Attributes
    ----------
    C : ndarray, shape (N, N)
    evals : ndarray, shape (N,)
        Eigenvalues in ascending order.
    evecs : ndarray, shape (N, N)
        Orthonormal eigenvectors as columns: ``evecs[:, k]`` is the k-th
        eigenvector and ``evecs[p, :]`` holds the p-th entry of every
        eigenvector.
    """

    def __init__(self, C):
        C = np.asarray(C, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            raise ValueError("C must be a square matrix.")
        if not np.allclose(C, C.T):
            raise ValueError("C must be symmetric.")
        self.C = C
        self.evals, self.evecs = np.linalg.eigh(C)

    @property
    def n(self):
        """Number of resonators."""
        return self.C.shape[0]

    @cached_property
    def _power_diagonals(self):
        """Diagonals of C^k for k = 1, ..., N-1, row k-1 holding diag(C^k).

        Computed once and reused for every pair of resonators.
        """
        diagonals = np.empty((self.n - 1, self.n))
        C_k = np.eye(self.n)
        for k in range(self.n - 1):
            C_k = C_k @ self.C
            diagonals[k] = np.diag(C_k)
        return diagonals

    def is_latently_symmetric_pair(self, p, q, tol=1e-7):
        """Whether resonators p and q are latently symmetric.

        Checks (C^k)_pp = (C^k)_qq for k = 1, ..., N-1.

        Parameters
        ----------
        p, q : int
            Resonator indices (0-indexed).
        tol : float
            Absolute tolerance on the differences of the diagonals. As it is
            absolute, it should be chosen relative to the size of the
            entries of C.
        """
        d = self._power_diagonals
        return bool(np.all(np.abs(d[:, p] - d[:, q]) < tol))

    def get_latently_symmetric_pairs(self, tol=1e-7):
        """All latently symmetric pairs (p, q) with p < q (0-indexed)."""
        return [
            (p, q)
            for p, q in itertools.combinations(range(self.n), 2)
            if self.is_latently_symmetric_pair(p, q, tol)
        ]

    def sensing_function(self, p, q):
        """Sensing function F_pq of this matrix (see ``sensing_function``).

        Parameters
        ----------
        p, q : int
            Resonator indices (0-indexed).
        """
        return sensing_function(self.evecs, p, q)
