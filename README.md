# Latent symmetry sensing

Code accompanying the paper

> D. Dukov, M. Röntgen and B. Davies, *Target localization, identification and sensing using latent symmetries*, [arXiv:2606.01421v2](https://arxiv.org/abs/2606.01421).

An array of spherical resonators is modelled by its dilute capacitance matrix. Pairs of resonators that are latently symmetric have eigenvector entries of equal magnitude, and an intruder added to the array breaks this. The sensing function F_pq measures the perturbation and is used to recover the intruder's position and radius.

## Contents

| File | Description |
|---|---|
| `capacitance_matrix.py` | Dilute capacitance matrix, latent symmetry check, and sensing function F_pq |
| `parameters.py` | Parameters of the resonator array and the grid of intruder positions |
| `geometries.py` | The resonator arrays studied in the paper: five-resonator chain, horseshoe, asymmetric ten-resonator array and sparse array |
| `simulation.py` | F_pq over the grid of intruder positions, over intruder radii and positions jointly, as a function of the intruder radius, and at given positions; random intruder positions and measurement noise; saving and loading of the results |
| `dictionary_model.py` | Dictionary-based model for the intruder position, or its radius and position jointly, with confidence regions for noisy observations |
| `radius_models.py` | Stretched exponential fit and Gaussian process regression for the intruder radius at a known position |
| `mlp.py` | Multi-layer perceptron for the intruder position from noisy observations |
| `bayesian_inference.py` | Posterior of the intruder position, sampled by MCMC with emcee |
| `plotting.py` | Plotting of resonator arrays and heatmaps of F_pq |

Each module's docstring has an example with the settings used in the paper.

## Installation

Developed with Python 3.13. Install the dependencies with

```
pip install -r requirements.txt
```

Only NumPy and tqdm are needed for the forward problem (`capacitance_matrix.py`, `parameters.py`, `geometries.py`, `simulation.py`). The other packages are used by the predictive models and the plots.

**Plot style.** `plotting.use_paper_style()` applies the style of the paper's figures, which uses SciencePlots, and the heatmaps use a cmocean colour map. Both are optional: skip `use_paper_style()` for the default matplotlib style, and pass any matplotlib colour map as `cmap`.

**Random numbers.** Functions that draw random numbers take an `rng` argument. Create one generator at the start of a script, e.g. `rng = np.random.RandomState(1)`, and pass it to each of them. The seeds used in the paper are in the module docstrings.

## Usage

```python
import numpy as np

from capacitance_matrix import CapacitanceMatrix, dilute_capacitance_matrix
from parameters import Parameters
from simulation import (add_intruder, load_results, save_results,
                        sensing_heatmap, sensing_radius)

params = Parameters()   # five-resonator chain

# Latently symmetric pairs, here [(0, 4), (1, 3)]
C = CapacitanceMatrix(dilute_capacitance_matrix(params.positions, params.radii, params.eps))
pairs = C.get_latently_symmetric_pairs()

# Add an intruder at (3, 0) and measure F_15
r = 0.6                 # intruder radius
positions, radii = add_intruder(params.positions, params.radii, (3.0, 0.0), r)
C_tilde = CapacitanceMatrix(dilute_capacitance_matrix(positions, radii, params.eps))
F15 = C_tilde.sensing_function(0, 4)

# F_15 and F_24 over the grid of intruder positions, shape (2, nx, ny),
# saved together with the parameters, pairs and intruder radius used
F = sensing_heatmap(params, pairs, r)
save_results("five_chain.npz", F, params, pairs, intruder_radius=r)
F, params, pairs, extra = load_results("five_chain.npz")   # extra["intruder_radius"]

# F_15 and F_24 at (3, 0) as functions of the intruder radius, shape (2, 100)
radii = np.linspace(0.1, 2, 100)
F_r = sensing_radius(params, pairs, (3.0, 0.0), radii)
```

`sensing_heatmap` builds and diagonalises one matrix per grid point (481,401 for the default grid) and shows a progress bar. Grid points where the intruder would overlap a resonator are NaN.

The resonator arrays of the paper are ready-made in `geometries.py`, e.g. `from geometries import HORSESHOE`. Use `dataclasses.replace` for variants, e.g. `replace(HORSESHOE, eps=0.05)`.

**Intruder radius.** The intruder radius is one of the unknowns, so it is not part of `Parameters`. Pass it to each function that needs it, e.g. `sensing_heatmap(params, pairs, 0.6)`. `sample_positions(params, n, r)` only returns positions where an intruder of radius r overlaps no resonator.

**Indexing.** Resonators are indexed from 0, whereas the paper labels them from 1. For example, the paper's F_15 is `sensing_function(0, 4)`.

**Other resonator systems.** Only the `dilute_capacitance_matrix` function creates the dilute model studied in the paper. To study a different system, replace it with a function that returns that system's real symmetric capacitance matrix; `CapacitanceMatrix` works with any such matrix.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{dukov2026latent,
  title         = {Target localization, identification and sensing using latent symmetries},
  author        = {Dukov, David and R{\"o}ntgen, Malte and Davies, Bryn},
  year          = {2026},
  eprint        = {2606.01421},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2606.01421},
}
```

## License

[MIT](LICENSE)
