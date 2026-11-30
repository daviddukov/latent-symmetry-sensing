"""Models for the radius of an intruder at a known position: a fitted
stretched exponential, and Gaussian process regression for noisy
observations.

Example
-------
F_15 at (3, 0) for the five-resonator chain::

    params = Parameters()
    r = np.linspace(0, 0.8, 201)            # r_Omega = eps * r in [0, 0.08]
    F15 = sensing_radius(params, [(0, 4)], (3, 0), r)[0]
    theta, cov = fit_stretched_exponential(r, F15)

    # GP trained on ten noisy samples, with log-noise of standard deviation 0.2
    rng = np.random.RandomState(16)
    noise = rng.normal(0, 0.2, len(r))
    r_train = r[19::20]
    log_F_train = np.log(F15[19::20]) + noise[19::20]
    amplitude, length_scale = fit_gp(r_train, log_F_train, 0.2)
    mu, std = gp_predict(r_train, log_F_train, r, amplitude, length_scale,
                         0.2)
    F_mean = np.exp(mu + std**2 / 2)        # mean of the log-normal
    F_low, F_high = np.exp(mu - 1.96 * std), np.exp(mu + 1.96 * std)
"""

import jax.numpy as jnp
import numpy as np
from jaxopt import ScipyMinimize
from scipy.optimize import curve_fit
from tinygp import GaussianProcess, kernels


def stretched_exponential(r, a, b, c):
    """Guess function f(r; theta) = a exp(b r^c), theta = (a, b, c)."""
    return a * np.exp(b * r**c)


def fit_stretched_exponential(r, F, p0=(1.0, 1.0, 1.0)):
    """Least-squares fit of ``stretched_exponential`` to F(r).

    Uses ``scipy.optimize.curve_fit``, which for this unconstrained problem
    uses the Levenberg-Marquardt algorithm.

    Parameters
    ----------
    r : array_like
        Intruder radii before scaling by ``eps``.
    F : array_like
        F_pq at these radii.
    p0 : tuple
        Initial guess for (a, b, c).

    Returns
    -------
    theta : ndarray, shape (3,)
        Optimal (a, b, c).
    cov : ndarray, shape (3, 3)
        Estimated covariance of ``theta``.
    """
    return curve_fit(stretched_exponential, r, F, p0=p0)


def _gp(r_train, amplitude, length_scale, noise_std):
    """GP with a squared exponential kernel and Gaussian observation noise."""
    kernel = amplitude * kernels.ExpSquared(scale=length_scale)
    return GaussianProcess(kernel, jnp.asarray(r_train), diag=noise_std**2)


def fit_gp(r_train, log_F_train, noise_std, init=(1.0, 0.2), min_scale=0.2):
    """MAP estimate of the GP hyperparameters (amplitude, length scale).

    Minimises the negative log-likelihood of ``log_F_train`` with the BFGS
    algorithm (``jaxopt.ScipyMinimize``). The hyperparameters are optimised
    in log space, and the length scale is ``min_scale + exp(theta)``, so it
    stays above ``min_scale``.

    Parameters
    ----------
    r_train : array_like
        Training radii.
    log_F_train : array_like
        Noisy log-observations, log F + eta.
    noise_std : float
        Standard deviation of eta.
    init : tuple
        Initial (amplitude, length scale - min_scale).
    min_scale : float
        Lower bound of the length scale.

    Returns
    -------
    amplitude, length_scale : float
    """
    log_F_train = jnp.asarray(log_F_train)

    def neg_log_likelihood(log_theta):
        amplitude, scale = jnp.exp(log_theta)
        gp = _gp(r_train, amplitude, min_scale + scale, noise_std)
        return -gp.log_probability(log_F_train)

    solver = ScipyMinimize(fun=neg_log_likelihood)
    solution = solver.run(jnp.log(jnp.array(init)))
    amplitude, scale = jnp.exp(solution.params)
    return float(amplitude), float(min_scale + scale)


def gp_predict(r_train, log_F_train, r_test, amplitude, length_scale,
               noise_std):
    """Posterior mean and standard deviation of log F at ``r_test``.

    In terms of F, the predicted mean is ``exp(mu + std**2 / 2)`` (the mean
    of a log-normal variable) and a 95% confidence interval is
    ``exp(mu -+ 1.96 std)``.

    Returns
    -------
    mu, std : ndarray, shape (len(r_test),)
    """
    gp = _gp(r_train, amplitude, length_scale, noise_std)
    _, conditioned = gp.condition(jnp.asarray(log_F_train),
                                  jnp.asarray(r_test))
    return (np.asarray(conditioned.mean),
            np.sqrt(np.asarray(conditioned.variance)))
