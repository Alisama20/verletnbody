"""A two-dimensional crystal that melts and evaporates when a heat bath warms it.

The colour is the number of neighbours of each atom: six inside the crystal, fewer in the
liquid, and none or one in the gas.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree

from verletnbody import Langevin, LennardJones, Simulation

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BOX = 44.0
STEP = 0.01
FRAMES = 110
TEMPERATURES = np.linspace(0.15, 0.75, FRAMES)


def crystal(radius):
    """Atoms of a hexagonal crystal inside a circle at the centre of the box."""
    i, j = np.meshgrid(np.arange(-30, 31), np.arange(-30, 31))
    x = 2 ** (1 / 6) * np.stack([(i + j / 2).ravel(), (np.sqrt(3) / 2 * j).ravel()], axis=1)
    return x[np.linalg.norm(x, axis=1) < radius] + BOX / 2


def neighbours(x):
    wrapped = x % BOX
    return cKDTree(wrapped, boxsize=BOX).query_ball_point(wrapped, 1.5, return_length=True) - 1


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    x = crystal(12.5)
    rng = np.random.default_rng(1)
    simulation = Simulation(
        x,
        rng.normal(scale=np.sqrt(TEMPERATURES[0]), size=x.shape),
        1.0,
        LennardJones(),
        box=BOX,
        bath=Langevin(TEMPERATURES[0], friction=0.5),
        seed=1,
    )
    frames = []
    for temperature in TEMPERATURES:
        simulation.bath = Langevin(temperature, friction=0.5)
        simulation.run(STEP, 160, 160)
        frames.append((simulation.positions % BOX, neighbours(simulation.positions)))
    print(f"{len(x)} atoms, {frames[-1][1].mean():.1f} neighbours at the end")

    fig, ax = plt.subplots(figsize=(4.6, 5.0), layout="constrained")
    dots = ax.scatter(*frames[0][0].T, c=frames[0][1], s=26, cmap="viridis_r", vmin=0, vmax=6)
    ax.set(aspect="equal", xlim=(0, BOX), ylim=(0, BOX), xticks=[], yticks=[])
    bar = fig.colorbar(dots, orientation="horizontal", shrink=0.8, pad=0.02)
    bar.set_label("Neighbours")
    title = ax.set_title(" ")

    def draw(frame):
        dots.set_offsets(frames[frame][0])
        dots.set_array(frames[frame][1])
        title.set_text(rf"$k_B T = {TEMPERATURES[frame]:.2f}\,\varepsilon$")

    movie = FuncAnimation(fig, draw, frames=FRAMES)
    movie.save(IMAGES / "melting.gif", writer=PillowWriter(fps=12), dpi=70)


if __name__ == "__main__":
    main()
