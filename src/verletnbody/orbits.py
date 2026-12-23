"""Orbits around a mass, and the planets of the Solar System."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from verletnbody.forces import Array

__all__ = [
    "GRAVITY",
    "LIGHT",
    "PLANETS",
    "Orbit",
    "SolarSystem",
    "orbit_of",
    "solar_system",
    "state_of",
]

GRAVITY = 0.01720209895**2
"""Constant of gravity with astronomical units, days and solar masses (Gauss)."""

LIGHT = 173.1446326847
"""Speed of light in astronomical units per day."""


class Orbit(NamedTuple):
    """Elements of an elliptic orbit. The angles are in radians."""

    semimajor: Array
    eccentricity: Array
    inclination: Array
    node: Array
    """Longitude of the ascending node."""
    periapsis: Array
    """Angle from the node to the closest point."""
    anomaly: Array
    """Mean anomaly: zero at the closest point, and it grows at a constant rate."""


class SolarSystem(NamedTuple):
    """The Sun and some planets, ready for :class:`Simulation`."""

    names: tuple[str, ...]
    positions: Array
    velocities: Array
    masses: Array


# Mass of the Sun over the one of each body with its moons (ephemeris DE440), and its position
# (au) and velocity (au per day) on 1 January 2000 at noon (J2000, day 2451545.0). The plane
# "xy" is the ecliptic. Source: Jet Propulsion Laboratory, https://ssd.jpl.nasa.gov/horizons/
_BODIES = {
    "Sun": (
        1.0,
        (-0.007137179161607904, -0.002795997495567612, 0.0002062985061910257),
        (5.378460339618783e-06, -7.406916207973516e-06, -9.43429343213747e-08),
    ),
    "Mercury": (
        6023657.9449,
        (-0.1372307845370601, -0.450083615630924, -0.02439200845186075),
        (0.02137177412835578, -0.006455396660044872, -0.002487957757771483),
    ),
    "Venus": (
        408523.7186,
        (-0.725439475506997, -0.03545030569537367, 0.04122048053303724),
        (0.0008034959761149407, -0.02030262561844178, -0.0003235458586621571),
    ),
    "Earth": (
        328900.5598,
        (-0.1842959633455135, 0.9644233549653828, 0.0002051592306825703),
        (-0.01719773059488726, -0.003171318776957088, -7.01012629730178e-08),
    ),
    "Mars": (
        3098703.5903,
        (1.383578742584679, -0.01621231564790753, -0.03426136426966323),
        (0.0006768779813732038, 0.01517984117494233, 0.0003015574196696519),
    ),
    "Jupiter": (
        1047.348625,
        (3.994039981964449, 2.935780109470535, -0.1015789781275531),
        (-0.004562935066413099, 0.006435799094013335, 7.548517732342305e-05),
    ),
    "Saturn": (
        3497.9018,
        (6.399271680371201, 6.567193619416989, -0.3688701277386623),
        (-0.004286973413503631, 0.003882908781806891, 0.0001028535064646593),
    ),
    "Uranus": (
        22902.9507,
        (14.42471943522018, -13.73711746626653, -0.2379353892930592),
        (0.002683484051759769, 0.002665288979504713, -2.486640648937235e-05),
    ),
    "Neptune": (
        19412.2598,
        (16.80490978889128, -24.99455888678026, 0.1274291784264387),
        (0.002584652719387356, 0.001769493903808153, -9.600395792023743e-05),
    ),
}

PLANETS = tuple(name for name in _BODIES if name != "Sun")
"""Names of the planets, from the closest one to the Sun."""


def state_of(orbit: Orbit, parameter: ArrayLike) -> tuple[Array, Array]:
    """Position and velocity of a body, relative to the one it moves around.

    Parameters
    ----------
    orbit
        Elements of the orbit. They can be arrays, for several bodies.
    parameter
        Constant of gravity times the sum of both masses.

    Returns
    -------
    position, velocity : ndarray
        Arrays with the three coordinates along the last axis.
    """
    a, e, inclination, node, periapsis, mean = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in orbit)
    )
    if not np.all((a > 0) & (e >= 0) & (e < 1)):
        raise ValueError("the orbit must be an ellipse: a positive axis and e from 0 to 1")
    mean = np.remainder(mean + np.pi, 2 * np.pi) - np.pi
    # Kepler's equation with the method of Newton. This start converges for any e.
    angle = np.where(e < 0.8, mean, np.pi * np.sign(mean))
    for _ in range(50):
        change = (angle - e * np.sin(angle) - mean) / (1 - e * np.cos(angle))
        angle = angle - change
        if np.all(np.abs(change) < 1e-14):
            break
    root = np.sqrt(1 - e**2)
    speed = np.sqrt(np.asarray(parameter) / a) / (1 - e * np.cos(angle))
    # Axes of the ellipse: towards the closest point, and a quarter of a turn later.
    cos_n, sin_n = np.cos(node), np.sin(node)
    cos_p, sin_p = np.cos(periapsis), np.sin(periapsis)
    cos_i, sin_i = np.cos(inclination), np.sin(inclination)
    first = np.stack(
        [
            cos_n * cos_p - sin_n * sin_p * cos_i,
            sin_n * cos_p + cos_n * sin_p * cos_i,
            sin_p * sin_i,
        ],
        axis=-1,
    )
    second = np.stack(
        [
            -cos_n * sin_p - sin_n * cos_p * cos_i,
            -sin_n * sin_p + cos_n * cos_p * cos_i,
            cos_p * sin_i,
        ],
        axis=-1,
    )
    x, y = a * (np.cos(angle) - e), a * root * np.sin(angle)
    u, v = -speed * np.sin(angle), speed * root * np.cos(angle)
    position = x[..., None] * first + y[..., None] * second
    return position, u[..., None] * first + v[..., None] * second


def orbit_of(position: ArrayLike, velocity: ArrayLike, parameter: ArrayLike) -> Orbit:
    """Elements of the ellipse of a body, relative to the one it moves around.

    It is the inverse of :func:`state_of`. If other bodies change the orbit, these are the
    elements of the ellipse that it would follow without them from now on.

    Parameters
    ----------
    position, velocity
        Arrays with the three coordinates along the last axis.
    parameter
        Constant of gravity times the sum of both masses.
    """
    x, v = np.asarray(position, dtype=np.float64), np.asarray(velocity, dtype=np.float64)
    mu = np.asarray(parameter, dtype=np.float64)
    r = np.linalg.norm(x, axis=-1)
    a = 1 / (2 / r - np.sum(v * v, axis=-1) / mu)
    if not np.all(a > 0):
        raise ValueError("the orbit is not an ellipse")
    spin = np.cross(x, v)
    pointer = np.cross(v, spin) / mu[..., None] - x / r[..., None]
    e = np.linalg.norm(pointer, axis=-1)
    flat = np.hypot(spin[..., 0], spin[..., 1])
    inclination = np.arctan2(flat, spin[..., 2])
    node = np.where(flat > 0, np.arctan2(spin[..., 0], -spin[..., 1]), 0.0)
    along = np.stack([np.cos(node), np.sin(node), np.zeros_like(node)], axis=-1)
    across = np.cross(spin / np.linalg.norm(spin, axis=-1, keepdims=True), along)
    periapsis = np.arctan2(np.sum(pointer * across, axis=-1), np.sum(pointer * along, axis=-1))
    angle = np.arctan2(np.sum(x * v, axis=-1) / np.sqrt(mu * a), 1 - r / a)
    turn = 2 * np.pi
    anomaly = angle - e * np.sin(angle)
    return Orbit(a, e, inclination, node % turn, periapsis % turn, anomaly % turn)


def solar_system(planets: Sequence[str] = PLANETS) -> SolarSystem:
    """Positions and velocities of the Sun and the planets on 1 January 2000 at noon.

    They come from the ephemeris of the Jet Propulsion Laboratory. The centre of mass is at
    rest at the origin, and the plane ``xy`` is the one of the orbit of the Earth.

    Parameters
    ----------
    planets
        Names from :data:`PLANETS`. ``"Earth"`` is the centre of mass with the Moon.

    Returns
    -------
    SolarSystem
        Names, positions (au), velocities (au per day) and masses (solar masses). The Sun is
        the first one. Use :data:`GRAVITY` as the constant of :class:`Gravity`.
    """
    unknown = [name for name in planets if name not in PLANETS]
    if unknown:
        raise ValueError(f"unknown planets: {', '.join(unknown)}")
    names = ("Sun", *planets)
    masses = np.array([1 / _BODIES[name][0] for name in names])
    positions, velocities = np.array([_BODIES[name][1:] for name in names]).transpose(1, 0, 2)
    positions = positions - masses @ positions / masses.sum()
    velocities = velocities - masses @ velocities / masses.sum()
    return SolarSystem(names, positions, velocities, masses)
