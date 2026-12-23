"""A Lennard-Jones liquid against the reference data of the NIST.

The state is the one of a liquid close to its triple point: temperature 0.85 and density 0.82.
https://mmlapps.nist.gov/srs/LJ_PURE/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verletnbody import (
    Langevin,
    LennardJones,
    Simulation,
    mean_square_displacement,
    radial_distribution,
)

IMAGES = Path(__file__).parent.parent / "docs" / "images"
TEMPERATURE, DENSITY = 0.85, 0.82
CELLS = 6
STEP = 0.005


def crystal():
    """Cubic crystal with an atom at each corner and at the centre of each face."""
    corners = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    cells = np.stack(np.meshgrid(*[np.arange(CELLS)] * 3), axis=-1).reshape(-1, 1, 3)
    return (cells + corners).reshape(-1, 3) * (4 / DENSITY) ** (1 / 3)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    x = crystal()
    box = CELLS * (4 / DENSITY) ** (1 / 3)
    fluid = LennardJones(cutoff=3.0, smooth=False)
    bath = Langevin(TEMPERATURE, friction=0.5)
    simulation = Simulation(x, 0 * x, 1.0, fluid, box=box, bath=bath, seed=1)
    simulation.run(STEP, 2000, 2000)
    run = simulation.run(STEP, 5000, 20)
    energy, pressure = fluid.tail(DENSITY)
    print(f"energy per atom {run.potential.mean() / len(x) + energy:.3f}, NIST -5.795")
    print(f"pressure {run.pressure.mean() + pressure:.2f}, NIST 0.55")
    distance, density = radial_distribution(run.positions[::5], box, bins=150)

    # The heat bath changes the diffusion, so it is off to measure it.
    simulation.bath = None
    free = simulation.run(STEP, 3000, 10)
    moved = mean_square_displacement(free.positions - free.positions.mean(axis=1, keepdims=True))
    time = free.times - free.times[0]
    part = (time > 1) & (time < 5)
    slope, start = np.polyfit(time[part], moved[part], 1)
    print(f"diffusion {slope / 6:.3f} at T = {free.temperature.mean():.2f}, NIST 0.048")

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    left.plot(distance, density, color="#2a78d6", lw=2)
    left.axhline(1, color="0.7", lw=1)
    left.set(xlabel=r"Distance ($\sigma$)", ylabel="Density around an atom, $g(r)$")
    left.set(xlim=(0, box / 2), ylim=(0, None))
    right.plot(time, moved, color="#2a78d6", lw=2, label="simulation")
    right.plot(time, start + slope * time, "--", color="#eb6834", label=r"$6Dt$ + constant")
    right.set(xlabel=r"Time ($\sigma\sqrt{m/\varepsilon}$)", xlim=(0, 5), ylim=(0, 1.7))
    right.set_ylabel(r"Mean square displacement ($\sigma^2$)")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(color="0.92")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "liquid.png", dpi=150)


if __name__ == "__main__":
    main()
