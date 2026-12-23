"""Motion of the particles with symplectic integrators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from verletnbody.forces import Array, Force, Result

__all__ = ["Langevin", "Simulation", "Trajectory"]

# Fractions of the step. Each one is a step of velocity Verlet, and the sequence is
# symmetric. Order 4: Suzuki (1990). Orders 6 and 8: Kahan and Li (1997).
_FOURTH = 1 / (4 - 4 ** (1 / 3))
_HALVES = {
    2: [1.0],
    4: [_FOURTH, _FOURTH, 1 - 4 * _FOURTH],
    6: [
        0.39216144400731413928,
        0.33259913678935943860,
        -0.70624617255763935981,
        0.082213596293550800230,
        0.79854399093482996340,
    ],
    8: [
        0.13020248308889008088,
        0.56116298177510838456,
        -0.38947496264484728641,
        0.15884190655515560090,
        -0.39590389413323757734,
        0.18453964097831570709,
        0.25837438768632204729,
        0.29501172360931029887,
        -0.60550853383003451170,
    ],
}
_FRACTIONS = {order: half[:-1] + half[::-1] for order, half in _HALVES.items()}


@dataclass(frozen=True)
class Langevin:
    r"""Heat bath: friction and random kicks, :math:`-\gamma m v` and noise.

    Parameters
    ----------
    temperature
        Temperature :math:`k_B T`, in units of energy.
    friction
        Rate :math:`\gamma`. Its inverse is the time to forget the velocities.
    """

    temperature: float
    friction: float


@dataclass(frozen=True)
class Trajectory:
    """What a simulation saves. The first axis of each array is the time.

    Attributes
    ----------
    times
        Time of each frame.
    positions, velocities
        Arrays with axes for the frame, the particle and the coordinate. In a periodic box
        the positions go on outside it: use ``positions % box`` to plot them.
    potential, virial
        Potential energy, and the sum of distance times force of the pairs.
    masses, box
        As in :class:`Simulation`.
    """

    times: Array
    positions: Array
    velocities: Array
    potential: Array
    virial: Array
    masses: Array
    box: Array | None

    @property
    def kinetic(self) -> Array:
        """Kinetic energy."""
        squares = np.einsum("fpk,fpk->fp", self.velocities, self.velocities)
        return np.asarray(squares @ self.masses / 2)

    @property
    def energy(self) -> Array:
        """Total energy."""
        return self.kinetic + self.potential

    @property
    def momentum(self) -> Array:
        """Total momentum, with one row per frame."""
        return np.asarray(np.einsum("p,fpk->fk", self.masses, self.velocities))

    @property
    def angular_momentum(self) -> Array:
        """Total angular momentum around the origin: a vector in 3D, and a number in 2D."""
        if self.positions.shape[2] not in (2, 3):
            raise ValueError("the angular momentum needs two or three dimensions")
        x, p = self.positions, self.masses[:, None] * self.velocities
        parts = [
            (x[..., i] * p[..., j] - x[..., j] * p[..., i]).sum(axis=1)
            for i, j in ((1, 2), (2, 0), (0, 1))[-1 if x.shape[2] == 2 else 0 :]
        ]
        return np.asarray(parts[0] if len(parts) == 1 else np.stack(parts, axis=1))

    @property
    def temperature(self) -> Array:
        """Temperature of each frame, in units of energy.

        In a periodic box the total momentum is taken out, with its degrees of freedom.
        """
        _, count, ndim = self.positions.shape
        if self.box is None:
            return np.asarray(2 * self.kinetic / (count * ndim))
        drift = np.einsum("fk,fk->f", self.momentum, self.momentum) / (2 * self.masses.sum())
        return np.asarray(2 * (self.kinetic - drift) / (max(count - 1, 1) * ndim))

    @property
    def pressure(self) -> Array:
        """Pressure of each frame, from the temperature and the virial. It needs a box."""
        if self.box is None:
            raise ValueError("the pressure needs a periodic box")
        _, count, ndim = self.positions.shape
        volume = np.prod(self.box)
        return np.asarray((count * self.temperature + self.virial / ndim) / volume)


class Simulation:
    """Particles that move with some forces.

    The integrator is velocity Verlet, or a sequence of its steps with a higher order. All of
    them are symplectic: the error of the energy stays bounded, and does not grow with time.

    Parameters
    ----------
    positions, velocities
        Arrays with one row per particle, in any number of dimensions.
    masses
        Mass of each particle, or one number for all.
    forces
        One force, or a list of them: :class:`Gravity`, :class:`LennardJones`,
        :class:`Pair` or :class:`External`.
    box
        Length of a periodic box: one number, or one per axis. None is an open space.
    order
        Order of the integrator: 2, 4, 6 or 8. They compute the forces 1, 5, 9 and 17 times
        per step.
    bath
        Heat bath. It needs order 2.
    seed
        Seed of the random numbers of the bath.

    Attributes
    ----------
    positions, velocities, masses, time
        The present state.

    Examples
    --------
    A planet around a star:

    >>> import numpy as np
    >>> from verletnbody import Gravity
    >>> sun_and_planet = Simulation(
    ...     [[0, 0], [1, 0]], [[0, 0], [0, 1]], [1, 1e-9], Gravity(), order=4
    ... )
    >>> orbit = sun_and_planet.run(step=2 * np.pi / 100, steps=100)
    >>> print(orbit.positions[-1, 1].round(5) + 0.0)
    [1. 0.]
    """

    def __init__(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        masses: ArrayLike,
        forces: Force | Sequence[Force],
        *,
        box: ArrayLike | None = None,
        order: int = 2,
        bath: Langevin | None = None,
        seed: int | None = None,
    ) -> None:
        self.positions = np.array(positions, dtype=np.float64)
        self.velocities = np.array(velocities, dtype=np.float64)
        if self.positions.ndim != 2 or self.positions.shape != self.velocities.shape:
            raise ValueError(
                "positions and velocities must have one row per particle, got shapes "
                f"{self.positions.shape} and {self.velocities.shape}"
            )
        count, ndim = self.positions.shape
        self.masses = np.array(np.broadcast_to(masses, count), dtype=np.float64)
        if not np.all(self.masses > 0):
            raise ValueError("the masses must be positive")
        if not (np.all(np.isfinite(self.positions)) and np.all(np.isfinite(self.velocities))):
            raise ValueError("the positions and the velocities must be finite")
        self.forces = [forces] if isinstance(forces, Force) else list(forces)
        self.box = None if box is None else np.array(np.broadcast_to(box, ndim), dtype=np.float64)
        if self.box is not None and not np.all(self.box > 0):
            raise ValueError("the box must be positive")
        if order not in _FRACTIONS:
            raise ValueError(f"order must be 2, 4, 6 or 8, got {order}")
        if bath is not None and order != 2:
            raise ValueError("a heat bath needs order 2")
        self.order = order
        self.bath = bath
        self.time = 0.0
        self._random = np.random.default_rng(seed)
        self._now = self._evaluate()
        if not np.isfinite(self._now.energy):
            raise ValueError("two particles are at the same point")

    def run(self, step: float, steps: int, every: int = 1) -> Trajectory:
        """Move the particles, and save the state from time to time.

        A second call goes on from the last state.

        Parameters
        ----------
        step
            Time step.
        steps
            Number of steps.
        every
            Steps between two frames of the trajectory. The first one is the present state.

        Returns
        -------
        Trajectory
            The frames.

        Raises
        ------
        FloatingPointError
            If the energy is not finite, because the step is too long.
        """
        if steps < 0 or every < 1:
            raise ValueError("steps must be zero or more, and every one or more")
        frames = steps // every + 1
        shape = (frames, *self.positions.shape)
        positions, velocities = np.empty(shape), np.empty(shape)
        times, potential, virial = np.empty((3, frames))
        for index in range(steps + 1):
            if index:
                self._advance(step)
            if index % every == 0:
                frame = index // every
                times[frame] = self.time
                positions[frame], velocities[frame] = self.positions, self.velocities
                potential[frame], virial[frame] = self._now.energy, self._now.virial
        return Trajectory(
            times, positions, velocities, potential, virial, self.masses.copy(), self.box
        )

    def merge(self, radii: ArrayLike) -> Array:
        """Join the particles that touch. The total mass and momentum do not change.

        A new particle takes the place of the first one of its group, so the order is kept.

        Parameters
        ----------
        radii
            Radius of each particle.

        Returns
        -------
        ndarray
            Radius of each particle that is left. The volumes are added, so the density does
            not change.
        """
        radii = np.array(np.broadcast_to(radii, len(self.masses)), dtype=np.float64)
        if self.box is not None:
            raise ValueError("the particles of a periodic box cannot be joined")
        tree = cKDTree(self.positions)
        i, j = tree.query_pairs(2 * float(radii.max()), output_type="ndarray").T
        distance = np.linalg.norm(self.positions[i] - self.positions[j], axis=1)
        touch = distance <= radii[i] + radii[j]
        if not np.any(touch):
            return radii
        i, j = i[touch], j[touch]
        links = coo_array((np.ones(len(i)), (i, j)), shape=(len(radii),) * 2)
        count, group = connected_components(links, directed=False)
        masses = np.bincount(group, self.masses, count)

        def mean(values: Array) -> Array:
            columns = [np.bincount(group, self.masses * x, count) / masses for x in values.T]
            return np.stack(columns, axis=1)

        self.positions, self.velocities = mean(self.positions), mean(self.velocities)
        self.masses = masses
        self._now = self._evaluate()
        return np.asarray(np.cbrt(np.bincount(group, radii**3, count)))

    def _evaluate(self) -> Result:
        total = np.zeros_like(self.positions)
        energy = virial = 0.0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for force in self.forces:
                result = force.evaluate(self.positions, self.masses, self.box)
                total += result.forces
                energy += result.energy
                virial += result.virial
        return Result(total, energy, virial)

    def _kick(self, time: float) -> None:
        self.velocities += time * self._now.forces / self.masses[:, None]

    def _advance(self, step: float) -> None:
        for fraction in _FRACTIONS[self.order]:
            part = fraction * step
            self._kick(part / 2)
            if self.bath is None:
                self.positions = self.positions + part * self.velocities
            else:
                self.positions = self.positions + part / 2 * self.velocities
                self._exchange_heat(self.bath, part)
                self.positions = self.positions + part / 2 * self.velocities
            self._now = self._evaluate()
            if not np.isfinite(self._now.energy):
                raise FloatingPointError("the simulation is not stable: use a shorter step")
            self._kick(part / 2)
        self.time += step

    def _exchange_heat(self, bath: Langevin, time: float) -> None:
        """Exact solution of the friction and the noise (Leimkuhler and Matthews, 2013)."""
        keep = np.exp(-bath.friction * time)
        width = np.sqrt((1 - keep**2) * bath.temperature / self.masses)
        noise: NDArray[np.float64] = self._random.standard_normal(self.velocities.shape)
        self.velocities = keep * self.velocities + width[:, None] * noise
