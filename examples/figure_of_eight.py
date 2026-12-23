"""Three equal masses that follow each other along a figure of eight.

A. Chenciner and R. Montgomery found this orbit in 2000. The second image compares the
integrators on it: the error of the energy with the number of times that the forces are computed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from verletnbody import Gravity, Simulation

IMAGES = Path(__file__).parent.parent / "docs" / "images"
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
POSITIONS = [[0.97000436, -0.24308753], [-0.97000436, 0.24308753], [0, 0]]
VELOCITIES = [[0.466203685, 0.43236573], [0.466203685, 0.43236573], [-0.93240737, -0.86473146]]
PERIOD = 6.32591398
FORCES_PER_STEP = {2: 1, 4: 5, 6: 9, 8: 17}


def simulation(order):
    return Simulation(POSITIONS, VELOCITIES, 1.0, Gravity(), order=order)


def animate():
    run = simulation(8).run(PERIOD / 90, 90)
    fig, ax = plt.subplots(figsize=(5.4, 2.4), layout="constrained")
    ax.plot(*run.positions[:, 0].T, color="0.85", lw=1.5)
    ax.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-0.5, 0.5))
    ax.axis("off")
    tails = [ax.plot([], [], color=c, lw=2.5, alpha=0.5)[0] for c in COLOURS[:3]]
    bodies = [ax.plot([], [], "o", color=c, ms=11)[0] for c in COLOURS[:3]]

    def draw(frame):
        for k in range(3):
            path = run.positions[np.arange(frame - 10, frame + 1) % 90, k]
            tails[k].set_data(*path.T)
            bodies[k].set_data(*path[-1:].T)

    movie = FuncAnimation(fig, draw, frames=90)
    movie.save(IMAGES / "figure_of_eight.gif", writer=PillowWriter(fps=25), dpi=80)


def compare():
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for (order, forces), colour in zip(FORCES_PER_STEP.items(), COLOURS, strict=True):
        cost, error = [], []
        for evaluations in np.geomspace(100, 12_800, 15):
            steps = round(evaluations / forces)
            if steps < 12:
                continue
            energy = simulation(order).run(PERIOD / steps, steps).energy
            cost.append(steps * forces)
            error.append(np.abs(energy / energy[0] - 1).max())
        ax.loglog(cost, error, "o-", color=colour, ms=4, label=f"order {order}")
        print(f"order {order}: {error[-1]:.1e} with {cost[-1]} forces per turn")
    ax.set(xlabel="Forces computed in one turn", ylabel="Largest relative error of the energy")
    ax.grid(color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(IMAGES / "orders.png", dpi=150)


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    animate()
    compare()
