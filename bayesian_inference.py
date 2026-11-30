"""Bayesian inference for the position of an intruder from noisy
observations, sampled with the affine-invariant ensemble sampler of emcee.

Example
-------
Five-resonator chain, intruder radius 0.6 at (2, 1), noise standard
deviation 0.1, Gaussian prior (seed 567; the uniform prior used seed 7)::

    params = FIVE_CHAIN
    pairs = [(0, 4), (1, 3)]
    r = 0.6
    domain = (0.1, 4.0, 0.1, 3.0)
    seed = 567
    rng = np.random.default_rng(seed)

    log_obs = log_sensing(params, pairs, (2.0, 1.0), r) + rng.normal(0, 0.1, 2)
    posterior = PositionPosterior(params, pairs, r, log_obs, 0.1, domain,
                                  prior_mean=(2.0, 1.0), prior_cov=np.eye(2))
    sampler = run_mcmc(posterior, domain, rng, seed)
    result = summarise_chain(sampler)
    result["mean_prediction"], result["probability_prediction"]
"""

import emcee
import numpy as np

from simulation import sensing_points


def log_sensing(params, pairs, intruder_position, intruder_radius):
    """log F_pq for every pair, with the intruder at ``intruder_position``.

    NaN where the intruder overlaps a resonator.
    """
    return np.log(
        sensing_points(params, pairs, [intruder_position], intruder_radius)[:, 0]
    )


def _bounds(domain):
    """Lower and upper corners (x_min, y_min), (x_max, y_max) of a domain
    (x_min, x_max, y_min, y_max)."""
    x_min, x_max, y_min, y_max = domain
    return np.array([x_min, y_min]), np.array([x_max, y_max])


class PositionPosterior:
    """Log posterior of the intruder position (x, y).

    The log-observations are modelled as log f = log F(x, y) + eta with
    eta ~ N(0, sigma^2 I), which gives a Gaussian likelihood. The prior is
    uniform on the domain, or a Gaussian truncated to the domain if
    ``prior_mean`` is given. Positions where the intruder overlaps a
    resonator have zero probability.

    Parameters
    ----------
    params : Parameters
    pairs : list of (int, int)
        Pairs (p, q), 0-indexed.
    intruder_radius : float
        Known intruder radius before scaling by ``eps``.
    log_obs : array_like, shape (len(pairs),)
        Log-observations log f_pq.
    sigma : float
        Standard deviation of eta.
    domain : tuple (x_min, x_max, y_min, y_max)
        Support of the prior.
    prior_mean, prior_cov : array_like, optional
        Mean, shape (2,), and covariance, shape (2, 2), of a Gaussian prior.
    """

    def __init__(self, params, pairs, intruder_radius, log_obs, sigma, domain,
                 prior_mean=None, prior_cov=None):
        self.params = params
        self.pairs = pairs
        self.intruder_radius = intruder_radius
        self.log_obs = np.asarray(log_obs, dtype=float)
        self.sigma = sigma
        self.lo, self.hi = _bounds(domain)
        self.prior_mean = prior_mean
        if prior_mean is not None:
            self.prior_mean = np.asarray(prior_mean, dtype=float)
            self._inv_cov = np.linalg.inv(prior_cov)
            self._logdet = np.linalg.slogdet(prior_cov)[1]

    def log_prior(self, xy):
        if not (np.all(xy > self.lo) and np.all(xy <= self.hi)):
            return -np.inf
        if self.prior_mean is None:
            return 0.0
        diff = xy - self.prior_mean
        return -0.5 * (len(xy) * np.log(2 * np.pi) + self._logdet
                       + diff @ self._inv_cov @ diff)

    def log_likelihood(self, xy):
        diff = self.log_obs - log_sensing(self.params, self.pairs, xy,
                                          self.intruder_radius)
        if np.any(np.isnan(diff)):
            return -np.inf
        return (-0.5 * diff @ diff / self.sigma**2
                - 0.5 * len(diff) * np.log(2 * np.pi * self.sigma**2))

    def __call__(self, xy):
        lp = self.log_prior(xy)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(xy)


def run_mcmc(log_prob, domain, rng, seed, n_walkers=16, a=6.0, burn_in=100,
             n_steps=10000, progress=True):
    """Run the stretch-move ensemble sampler.

    The walkers start uniformly on the domain, are run for ``burn_in``
    steps, and the chain is then reset and run for ``n_steps``.

    Parameters
    ----------
    log_prob : callable
        Log probability of a position, e.g. a ``PositionPosterior``.
    domain : tuple (x_min, x_max, y_min, y_max)
        Domain of the initial walker positions.
    rng : numpy.random.Generator or numpy.random.RandomState
        Generator for the initial walker positions.
    seed : int
        Seed of the sampler's own random number generator.
    n_walkers : int
    a : float
        Scale parameter of the stretch move.
    burn_in, n_steps : int
    progress : bool
        Show a progress bar.

    Returns
    -------
    emcee.EnsembleSampler
    """
    lo, hi = _bounds(domain)
    sampler = emcee.EnsembleSampler(
        n_walkers, len(lo), log_prob, moves=emcee.moves.StretchMove(a=a)
    )
    sampler.random_state = np.random.RandomState(seed).get_state()
    p0 = rng.uniform(low=lo, high=hi, size=(n_walkers, len(lo)))
    p0 = sampler.run_mcmc(p0, burn_in, progress=False).coords
    sampler.reset()
    sampler.run_mcmc(p0, n_steps, progress=progress)
    return sampler


def tune_stretch(log_prob, domain, rng, seed, candidates=(2.0, 4.0, 6.0, 8.0),
                 n_steps=2000, **kwargs):
    """Choose the stretch scale ``a`` from short runs.

    Picks the candidate with the smallest autocorrelation time among those
    with mean acceptance rate in [0.2, 0.5], or among all of them if none
    is in that range.

    Returns
    -------
    a : float
        The chosen scale.
    results : list of (a, acceptance, tau)
    """
    results = []
    for i, a in enumerate(candidates):
        sampler = run_mcmc(log_prob, domain, rng, seed + i + 1, a=a,
                           n_steps=n_steps, **kwargs)
        results.append((a, np.mean(sampler.acceptance_fraction),
                        sampler.get_autocorr_time(tol=0).max()))
    in_range = [res for res in results if 0.2 <= res[1] <= 0.5]
    return min(in_range or results, key=lambda res: res[2])[0], results


def summarise_chain(sampler, discard_taus=5, n_top=10):
    """Thinned samples, diagnostics and predictions from a chain.

    With tau the largest integrated autocorrelation time, the first
    ``discard_taus * tau`` steps are discarded and every tau-th sample is
    kept, so that the samples are approximately independent.

    Returns
    -------
    dict with keys
        ``acceptance`` (mean acceptance rate), ``tau`` (autocorrelation time
        per coordinate), ``samples`` and ``log_probs`` (thinned),
        ``mean_prediction`` (sample mean), ``std`` (sample standard
        deviation) and ``probability_prediction`` (mean of the ``n_top``
        samples with the highest log probability).
    """
    tau = sampler.get_autocorr_time(tol=0)
    discard = int(np.ceil(discard_taus * tau.max()))
    thin = int(np.ceil(tau.max()))
    samples = sampler.get_chain(discard=discard, thin=thin, flat=True)
    log_probs = sampler.get_log_prob(discard=discard, thin=thin, flat=True)
    top = np.argsort(log_probs)[-n_top:]
    return {
        "acceptance": np.mean(sampler.acceptance_fraction),
        "tau": tau,
        "samples": samples,
        "log_probs": log_probs,
        "mean_prediction": samples.mean(axis=0),
        "std": samples.std(axis=0),
        "probability_prediction": samples[top].mean(axis=0),
    }
