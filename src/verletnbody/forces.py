"""Forces between particles and forces from outside."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

__all__ = ["External", "Gravity", "LennardJones", "Pair"]

Array = NDArray[np.float64]


class Result(NamedTuple):
    """Force on each particle, potential energy and virial of some positions."""

    forces: Array
    energy: float
    virial: float


class Force(ABC):
    """Something that pushes the particles."""

    @abstractmethod
    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial.

        Parameters
        ----------
        positions
            Positions, with one row per particle.
        masses
            Mass of each particle.
        box
            Length of the periodic box along each axis, or None if it is open.
        """


class _Pairwise(Force):
    """Force along the line between two particles, which depends on their distance."""

    def __init__(self, cutoff: float = np.inf, skin: float | None = None) -> None:
        if not cutoff > 0:
            raise ValueError(f"the cutoff must be positive, got {cutoff}")
        self.cutoff = float(cutoff)
        self._skin = 0.1 * self.cutoff if skin is None else skin
        self._pairs: tuple[NDArray[np.intp], NDArray[np.intp]] | None = None
        self._reference: Array | None = None
        self._box: Array | None = None

    @abstractmethod
    def _profile(self, squares: Array, first: Array, second: Array) -> tuple[Array, Array]:
        """Energy, and force over distance, of some pairs.

        The arguments are the square of the distance and the mass of both particles.
        """

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial."""
        if box is not None and self.cutoff > box.min() / 2:
            raise ValueError(
                f"the cutoff {self.cutoff:g} is more than half of the box, {box.min() / 2:g}"
            )
        if not np.isfinite(self.cutoff):
            return self._evaluate_all(positions, masses)
        i, j = self._neighbours(positions, box)
        count, ndim = positions.shape
        # One coordinate at a time is faster than arrays with several columns.
        separation = [positions[:, k].take(i) - positions[:, k].take(j) for k in range(ndim)]
        if box is not None:
            for column, length in zip(separation, box, strict=True):
                column -= length * np.rint(column / length)
        squares = np.sum([column * column for column in separation], axis=0)
        near = np.flatnonzero(squares < self.cutoff**2)
        i, j, squares = i.take(near), j.take(near), squares.take(near)
        energy, strength = self._profile(squares, masses.take(i), masses.take(j))
        forces = np.empty_like(positions)
        for k, column in enumerate(separation):
            push = strength * column.take(near)
            forces[:, k] = np.bincount(i, push, count) - np.bincount(j, push, count)
        return Result(forces, float(np.sum(energy)), float(strength @ squares))

    def _evaluate_all(self, positions: Array, masses: Array) -> Result:
        """Add all the pairs, by blocks of rows that fit in the cache."""
        count, ndim = positions.shape
        forces = np.empty_like(positions)
        energy = virial = 0.0
        rows = max(1, 2**14 // count)
        for start in range(0, count, rows):
            block = np.arange(start, min(start + rows, count))
            separation = [positions[block, k, None] - positions[:, k] for k in range(ndim)]
            squares = np.sum([column * column for column in separation], axis=0)
            itself = block - start, block
            squares[itself] = 1.0
            values, strength = self._profile(squares, masses[block, None], masses)
            values[itself] = strength[itself] = 0.0
            for k, column in enumerate(separation):
                forces[block, k] = np.einsum("ij,ij->i", strength, column)
            energy += float(np.sum(values)) / 2
            virial += float(np.sum(strength * squares)) / 2
        return Result(forces, energy, virial)

    def _neighbours(
        self, positions: Array, box: Array | None
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Pairs that can be closer than the cutoff.

        The list includes a margin. It is valid until a particle has moved by half of it.
        """
        known = self._reference
        if self._pairs is not None and known is not None and known.shape == positions.shape:
            same = box is self._box or np.array_equal(box, self._box)  # type: ignore[arg-type]
            moved = np.einsum("pk,pk->p", positions - known, positions - known).max(initial=0)
            if same and moved < (self._skin / 2) ** 2:
                return self._pairs
        reach = self.cutoff + self._skin
        if box is None:
            tree = cKDTree(positions)
        else:
            reach = min(reach, float(box.min()) / 2)
            wrapped = positions % box
            tree = cKDTree(np.where(wrapped < box, wrapped, 0), boxsize=box)
        pairs = tree.query_pairs(reach, output_type="ndarray")
        pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]  # in order, memory is faster
        self._pairs = pairs[:, 0].copy(), pairs[:, 1].copy()
        # If the margin did not fit in the box, the list is valid only for these positions.
        self._reference = positions.copy() if reach >= self.cutoff + self._skin else None
        self._box = box
        return self._pairs


class Gravity(_Pairwise):
    r"""Newtonian gravity, :math:`V = -G m_i m_j / \sqrt{r^2 + b^2}`.

    Parameters
    ----------
    constant
        Constant :math:`G` in the units of the simulation. :data:`verletnbody.GRAVITY` is
        the one for astronomical units, days and solar masses.
    softening
        Length :math:`b`. It avoids the very strong forces between two particles that pass
        close to each other, when they stand for many bodies.
    light
        Speed of light, to include the main effect of general relativity on an orbit: the
        advance of its closest point. It adds
        :math:`-3 G^2 m_i m_j (m_i + m_j) / (c r)^2` to the energy (Nobili and Roxburgh,
        1986). The orbit turns as it should, but the time to go around it has an error of
        the same size as the effect. :data:`verletnbody.LIGHT` is the value in astronomical
        units per day.
    """

    def __init__(
        self, constant: float = 1.0, softening: float = 0.0, light: float = np.inf
    ) -> None:
        super().__init__()
        self.constant = float(constant)
        self.softening = float(softening)
        self.light = float(light)

    def _profile(self, squares: Array, first: Array, second: Array) -> tuple[Array, Array]:
        squares = squares + self.softening**2
        energy = -self.constant * first * second / np.sqrt(squares)
        strength = energy / squares
        if np.isfinite(self.light):
            scale = 3 * (self.constant / self.light) ** 2
            extra = -scale * first * second * (first + second) / squares
            energy += extra
            strength += 2 * extra / squares
        return energy, strength


class LennardJones(_Pairwise):
    r"""Lennard-Jones potential, :math:`4\varepsilon[(\sigma/r)^{12} - (\sigma/r)^6]`.

    Parameters
    ----------
    epsilon
        Depth of the well.
    sigma
        Distance where the energy is zero.
    cutoff
        Distance from which there is no force, in the same units as ``sigma``. By default,
        ``2.5 * sigma``.
    smooth
        If true, a line is added to the potential so that its value and the force are zero
        at the cutoff. If false, only a constant is added: the force jumps at the cutoff, and
        the energy is not conserved so well.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        sigma: float = 1.0,
        cutoff: float | None = None,
        smooth: bool = True,
    ) -> None:
        super().__init__(2.5 * sigma if cutoff is None else cutoff)
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        self.smooth = smooth
        self._level = self._slope = 0.0
        if np.isfinite(self.cutoff):
            one = np.ones(1)
            energy, strength = self._profile(self.cutoff**2 * one, one, one)
            self._level = float(energy[0])
            self._slope = float(strength[0]) * self.cutoff if smooth else 0.0

    def _profile(self, squares: Array, first: Array, second: Array) -> tuple[Array, Array]:
        inverse = 1 / squares
        sixth = (self.sigma**2 * inverse) ** 3
        energy = 4 * self.epsilon * sixth * (sixth - 1) - self._level
        strength = 24 * self.epsilon * sixth * (2 * sixth - 1) * inverse
        if self._slope:
            distance = np.sqrt(squares)
            energy += self._slope * (distance - self.cutoff)
            strength -= self._slope / distance
        return energy, strength

    def tail(self, density: float) -> tuple[float, float]:
        """Mean effect of what the cutoff leaves out, for a uniform fluid in three dimensions.

        Only for ``smooth=False``. The energy also takes out the constant that was added to
        each pair.

        Parameters
        ----------
        density
            Number of particles over volume.

        Returns
        -------
        energy : float
            Energy per particle, to add to the one of the simulation.
        pressure : float
            Pressure to add.
        """
        third = (self.sigma / self.cutoff) ** 3
        scale = np.pi * self.epsilon * self.sigma**3 * density
        inside = 2 / 3 * np.pi * density * self.cutoff**3 * self._level
        energy = scale * (8 / 9 * third**3 - 8 / 3 * third) + inside
        return energy, scale * density * (32 / 9 * third**3 - 16 / 3 * third)


class Pair(_Pairwise):
    """Force between particles from a function of the distance.

    Parameters
    ----------
    function
        Function of an array of distances. It returns the energy of each pair, and the force
        on each one, which is positive if they repel each other.
    cutoff
        Distance from which there is no force. By default there is none.

    Examples
    --------
    Springs between all the particles:

    >>> import numpy as np
    >>> springs = Pair(lambda r: (r**2 / 2, -r))
    >>> springs.evaluate(np.array([[0.0], [3.0]]), np.ones(2), None).energy
    4.5
    """

    def __init__(
        self, function: Callable[[Array], tuple[Array, Array]], cutoff: float = np.inf
    ) -> None:
        super().__init__(cutoff)
        self.function = function

    def _profile(self, squares: Array, first: Array, second: Array) -> tuple[Array, Array]:
        distance = np.sqrt(squares)
        energy, force = self.function(distance)
        return np.asarray(energy), np.asarray(force) / distance


class External(Force):
    """Force that depends only on the position of each particle, like a trap or a fixed star.

    Parameters
    ----------
    function
        Function of the positions, with one row per particle. It returns the energy of each
        particle, and the force on each one with the shape of the positions.
    """

    def __init__(self, function: Callable[[Array], tuple[Array, Array]]) -> None:
        self.function = function

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces and the potential energy. The virial is zero."""
        if box is not None:
            positions = positions % box
        energy, forces = self.function(positions)
        return Result(np.asarray(forces, dtype=np.float64), float(np.sum(energy)), 0.0)
