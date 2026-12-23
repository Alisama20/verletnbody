"""Small bodies around the Sun that collide and grow until a few planets are left.

They move in a plane, with the gravity of the Sun and of each other. Two that touch become one.
The disc is heavy and the radii are larger than the real ones, so that the planets grow in
centuries and not in millions of years.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verletnbody import GRAVITY, Gravity, Simulation

IMAGES = Path(__file__).parent.parent / "docs" / "images"
YEAR = 365.25
EARTH = 3.0035e-6  # solar masses
DENSITY = 5.05e6  # solar masses per cubic au: 3 g/cm3
ENLARGED = 30
BODIES, MASS = 1000, 80.0  # in Earth masses
STEP = 0.01
TIMES = [0, 10, 100, 2000]


def disc(rng):
    """Bodies with almost circular orbits between 0.4 and 1.6 au, after the Sun."""
    constant = GRAVITY * YEAR**2
    r = rng.uniform(0.4, 1.6, BODIES)
    angle = rng.uniform(0, 2 * np.pi, BODIES)
    out = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    along = np.stack([-np.sin(angle), np.cos(angle)], axis=1)
    speed = np.sqrt(constant / r)[:, None]
    v = speed * (along + rng.normal(scale=0.01, size=(BODIES, 2)))
    masses = np.r_[1.0, np.full(BODIES, MASS * EARTH / BODIES)]
    x = np.vstack([[0, 0], r[:, None] * out])
    return Simulation(x, np.vstack([[0, 0], v]), masses, Gravity(constant))


def draw(ax, simulation, year):
    x = simulation.positions[1:] - simulation.positions[0]
    masses = simulation.masses[1:] / EARTH
    ax.scatter(*x.T, s=14 * masses ** (2 / 3), color="#2a78d6", lw=0)
    ax.plot(0, 0, "o", color="#eda100", ms=9)
    ax.set(aspect="equal", xlim=(-2, 2), ylim=(-2, 2), xticks=[], yticks=[])
    ax.set_title(f"{year} years: {len(x)} bodies", fontsize=11)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    simulation = disc(np.random.default_rng(2026))
    radii = ENLARGED * np.cbrt(3 * simulation.masses / (4 * np.pi * DENSITY))
    radii[0] = 0.005  # the Sun
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    draw(axes[0], simulation, 0)
    for ax, start, end in zip(axes[1:], TIMES, TIMES[1:], strict=False):
        for _ in range(round((end - start) / STEP)):
            simulation.run(STEP, 1, 1)
            radii = simulation.merge(radii)
        draw(ax, simulation, end)
        print(end, len(radii) - 1)
    fig.savefig(IMAGES / "planets.png", dpi=110)

    distance = np.linalg.norm(simulation.positions[1:] - simulation.positions[0], axis=1)
    masses = simulation.masses[1:] / EARTH
    for k in np.argsort(distance):
        print(f"{masses[k]:.3f} Earth masses at {distance[k]:.2f} au")
    print(f"{masses.sum():.2f} Earth masses of the {MASS:.0f} at the start")


if __name__ == "__main__":
    main()
