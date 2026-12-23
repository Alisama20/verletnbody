"""The orbit of Mercury turns slowly, and Newton cannot explain all of it.

The pull of the other planets gives most of the turn. The rest, 43 seconds of arc per century,
was the first evidence for general relativity in 1915. The points are the ephemeris of the Jet
Propulsion Laboratory (https://ssd.jpl.nasa.gov/horizons/).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verletnbody import GRAVITY, LIGHT, Gravity, Simulation, orbit_of, solar_system

IMAGES = Path(__file__).parent.parent / "docs" / "images"
# Longitude of the perihelion every ten years from 2000, in seconds of arc from the first one.
EPHEMERIS = [0, 63.89, 123.28, 173.88, 234.06, 295.56, 341.57, 406.85, 474.43, 510.43, 565.91]


def perihelion(light):
    """Longitude of the perihelion of Mercury in 100 years, twice a year."""
    system = solar_system()
    forces = Gravity(GRAVITY, light=light)
    simulation = Simulation(system.positions, system.velocities, system.masses, forces, order=8)
    run = simulation.run(182.625 / 120, 24_000, 120)
    orbit = orbit_of(
        run.positions[:, 1] - run.positions[:, 0],
        run.velocities[:, 1] - run.velocities[:, 0],
        GRAVITY * (1 + system.masses[1]),
    )
    longitude = np.degrees(np.unwrap(orbit.node + orbit.periapsis)) * 3600
    return 2000 + run.times / 365.25, longitude - longitude[0]


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for name, light, colour in (
        ("Newton", np.inf, "#eb6834"),
        ("with general relativity", LIGHT, "#2a78d6"),
    ):
        year, turn = perihelion(light)
        ax.plot(year, turn, color=colour, lw=2, label=name)
        print(f"{name}: {turn[-1]:.1f} seconds of arc in 100 years, JPL {EPHEMERIS[-1]:.1f}")
    ax.plot(2000 + 10 * np.arange(11), EPHEMERIS, "o", color="0.15", ms=5, label="JPL ephemeris")
    ax.set(xlabel="Year", ylabel="Turn of the orbit of Mercury (arcsec)", xlim=(2000, 2101))
    ax.grid(color="0.92")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(IMAGES / "mercury.png", dpi=150)


if __name__ == "__main__":
    main()
