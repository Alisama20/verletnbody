"""Averages over the frames of a simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.fft import irfft, next_fast_len, rfft
from scipy.spatial import cKDTree
from scipy.special import gamma

from verletnbody.forces import Array

__all__ = ["mean_square_displacement", "radial_distribution"]


def radial_distribution(
    positions: ArrayLike, box: ArrayLike, bins: int = 100, reach: float | None = None
) -> tuple[Array, Array]:
    r"""Density around a particle over the mean density, :math:`g(r)`.

    Parameters
    ----------
    positions
        Positions in a periodic box: one frame, or several along the first axis.
    box
        Length of the box: one number, or one per axis.
    bins
        Number of intervals of the distance.
    reach
        Largest distance. By default, half of the box.

    Returns
    -------
    distance : ndarray
        Centre of each interval.
    density : ndarray
        Mean of :math:`g` in each one.
    """
    frames = np.asarray(positions, dtype=np.float64)
    if frames.ndim == 2:
        frames = frames[None]
    count, ndim = frames.shape[1:]
    lengths = np.array(np.broadcast_to(box, ndim), dtype=np.float64)
    reach = float(lengths.min()) / 2 if reach is None else reach
    if not 0 < reach <= lengths.min() / 2:
        raise ValueError(f"reach must be positive and at most half of the box, got {reach}")
    edges = np.linspace(0, reach, bins + 1)
    total = np.zeros(bins)
    for frame in frames:
        wrapped = frame % lengths
        wrapped = np.where(wrapped < lengths, wrapped, 0)
        i, j = cKDTree(wrapped, boxsize=lengths).query_pairs(reach, output_type="ndarray").T
        separation = wrapped[i] - wrapped[j]
        separation -= lengths * np.round(separation / lengths)
        total += np.histogram(np.linalg.norm(separation, axis=1), edges)[0]
    volume = np.pi ** (ndim / 2) / gamma(ndim / 2 + 1) * np.diff(edges**ndim)
    pairs = count * (count - 1) / 2 * volume / np.prod(lengths)
    return (edges[1:] + edges[:-1]) / 2, total / len(frames) / pairs


def mean_square_displacement(positions: ArrayLike) -> Array:
    r"""Mean square of the distance that the particles move in each number of frames.

    In a fluid it grows as :math:`2 d D t`, where :math:`d` is the number of dimensions and
    :math:`D` the diffusion coefficient.

    Parameters
    ----------
    positions
        Array with axes for the frame, the particle and the coordinate. In a periodic box,
        the positions must go on outside it, as the ones of :class:`Trajectory`.

    Returns
    -------
    ndarray
        Mean over the particles and over all the pairs of frames with the same separation.
    """
    x = np.asarray(positions, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"the positions must have three axes, got {x.ndim}")
    frames = len(x)
    x = x - x.mean(axis=0)
    # The sum of x(t) x(t + lag) for every lag is a convolution.
    size = next_fast_len(2 * frames, real=True)
    products = irfft(np.abs(rfft(x, size, axis=0)) ** 2, size, axis=0)[:frames].sum(axis=(1, 2))
    squares = np.append(0, np.cumsum(np.einsum("fpk,fpk->f", x, x)))
    count = frames - np.arange(frames)
    # The squares of the frames that start a pair, and of the ones that end it.
    both = squares[count] + squares[-1] - squares[np.arange(frames)]
    result = (both - 2 * products) / (count * x.shape[1])
    result[0] = 0
    return np.asarray(result)
