"""Multi-layer perceptron (MLP) for the position of an intruder from noisy
observations.

Example
-------
Five-resonator chain, intruder radius 0.6, noise standard deviation 0.1::

    params = FIVE_CHAIN
    pairs = [(0, 4), (1, 3)]
    rng = np.random.RandomState(1)
    z = sample_positions(params, 2000, 0.6, domain=(0.1, 4.0, 0.0, 3.0),
                         rng=rng)
    f = add_noise(sensing_points(params, pairs, z, 0.6), 0.1, rng)

    data = split_data(np.sqrt(f).T, z)           # inputs sqrt(f_pq)
    model, losses, best_epoch = train_mlp(*data[:4])
    z_pred = predict(model, data[4])
    mean_distance(data[5], z_pred)
"""

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange


def make_mlp(n_in=2, n_out=2, width=32, n_hidden=4):
    """Fully connected network with ReLU activations.

    The default is 2 -> 32 -> 32 -> 32 -> 32 -> 2: four hidden layers of 32
    neurons and 3330 trainable parameters.
    """
    layers = [nn.Linear(n_in, width), nn.ReLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


def squared_distance_loss(y, y_pred):
    """Mean squared Euclidean distance between true and predicted points."""
    return torch.mean(torch.sum((y - y_pred) ** 2, dim=1))


def split_data(X, y, seed=42):
    """Split into 70% training, 20% validation and 10% test data.

    Returns
    -------
    X_train, y_train, X_valid, y_valid, X_test, y_test : ndarray
    """
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, random_state=seed
    )
    n_test = len(X_rest) // 3
    return (X_train, y_train, X_rest[:-n_test], y_rest[:-n_test],
            X_rest[-n_test:], y_rest[-n_test:])


def _tensor(a):
    return torch.tensor(np.asarray(a, dtype=np.float32))


def _loader(X, y, batch_size):
    """Batches of (input, target) pairs, in order."""
    return DataLoader(TensorDataset(_tensor(X), _tensor(y)),
                      batch_size=batch_size)


def train_mlp(X_train, y_train, X_valid, y_valid, epochs=4000,
              batch_size=30, lr=1e-3, seed=1, **mlp_kwargs):
    """Train an MLP with Adam, keeping the model with the lowest validation
    loss (early stopping).

    Parameters
    ----------
    X_train, y_train, X_valid, y_valid : array_like
        Inputs and target positions, e.g. from ``split_data``.
    epochs : int
        Number of passes over the training data.
    batch_size : int
    lr : float
        Learning rate.
    seed : int
        Seed for ``torch.manual_seed``, which sets the initial weights.
    **mlp_kwargs
        Passed to ``make_mlp``.

    Returns
    -------
    model : torch.nn.Sequential
        The network with the lowest validation loss.
    losses : ndarray, shape (epochs, 2)
        Training and validation loss in each epoch.
    best_epoch : int
    """
    torch.manual_seed(seed)
    model = make_mlp(**mlp_kwargs)
    train_loader = _loader(X_train, y_train, batch_size)
    valid_loader = _loader(X_valid, y_valid, batch_size)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    losses = np.empty((epochs, 2))
    best_epoch, best_state = None, None
    for epoch in trange(epochs):
        train_loss = 0.0
        for x, y in train_loader:
            optimiser.zero_grad()
            loss = squared_distance_loss(y, model(x))
            loss.backward()
            optimiser.step()
            train_loss += loss.item()

        with torch.no_grad():
            valid_loss = sum(squared_distance_loss(y, model(x)).item()
                             for x, y in valid_loader)

        losses[epoch] = (train_loss / len(train_loader),
                         valid_loss / len(valid_loader))
        if best_epoch is None or losses[epoch, 1] < losses[best_epoch, 1]:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, losses, best_epoch


def predict(model, X):
    """Predicted positions for inputs X, as a NumPy array."""
    with torch.no_grad():
        return model(_tensor(X)).numpy()
