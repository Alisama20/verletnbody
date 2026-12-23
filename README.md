# verletnbody

[![CI](https://github.com/Alisama20/verletnbody/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/verletnbody/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/verletnbody)](https://pypi.org/project/verletnbody/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="260" alt="A crystal of 451 atoms melts and evaporates as its temperature rises" src="docs/images/melting.gif">

A small Python library that moves particles, from atoms to planets:

```math
m_i\,\ddot{\mathbf r}_i = -\nabla_i V(\mathbf r_1, \dots, \mathbf r_N)
```

- **Forces:** gravity, Lennard-Jones, any function of the distance, and forces from outside. They can be added.
- **Symplectic integrators** of order 2, 4, 6 and 8. The error of the energy stays bounded in long simulations.
- **Molecular dynamics:** periodic boxes, lists of neighbours, a heat bath, temperature, pressure, radial distribution and diffusion.
- **Orbits:** the Solar System from the ephemeris of the Jet Propulsion Laboratory, orbital elements, the advance of the perihelion in general relativity, and bodies that collide and join.

It only needs NumPy and SciPy. The tests compare it with closed forms, with the ephemeris of the planets and with the reference data of the NIST for a liquid.

<br clear="right">

## Installation

```bash
pip install verletnbody
```

## Quick start

The Solar System for 20 years, with steps of two days:

```python
import numpy as np
from verletnbody import GRAVITY, Gravity, Simulation, solar_system

system = solar_system()  # the Sun and eight planets on 1 January 2000
simulation = Simulation(
    system.positions, system.velocities, system.masses, Gravity(GRAVITY), order=8
)
run = simulation.run(step=2.0, steps=3650, every=10)

run.positions[:, 3]  # the path of the Earth, in astronomical units
np.ptp(run.energy) / abs(run.energy[0])  # 1e-13, the change of the energy
```

A liquid of 256 atoms in a periodic box, in contact with a heat bath:

```python
from verletnbody import Langevin, LennardJones, radial_distribution

corners = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
cells = np.stack(np.meshgrid(*[np.arange(4)] * 3), axis=-1).reshape(-1, 1, 3)
atoms = 1.7 * (cells + corners).reshape(-1, 3)
liquid = Simulation(
    atoms, 0 * atoms, 1.0, LennardJones(), box=6.8, bath=Langevin(0.85, friction=1.0), seed=1
)
liquid.run(step=0.005, steps=2000)
run = liquid.run(step=0.005, steps=4000, every=20)

run.temperature.mean()  # 0.86
run.pressure.mean()  # 1.7
distance, density = radial_distribution(run.positions, liquid.box)
```

The force can be any function of the distance. It returns the energy and the force of each pair, which is positive if they repel each other. Here, a molecule of two atoms joined by a spring:

```python
from verletnbody import Pair

spring = Pair(lambda r: (50 * (r - 1) ** 2, -100 * (r - 1)))
molecule = Simulation([[0.0, 0.0], [1.2, 0.0]], np.zeros((2, 2)), 1.0, spring)
run = molecule.run(step=0.01, steps=100)
```

`External` is a force that depends only on the position, such as a trap or gravity at the surface of the Earth.

## Examples

**The orbit of Mercury** ([`mercury.py`](examples/mercury.py)). It turns because the other planets pull it, but Newton is 43 seconds of arc short after a century. With general relativity, the simulation gives 565.7 and the ephemeris 565.9.

<img width="520" alt="Turn of the orbit of Mercury from 2000 to 2100: the simulation with relativity follows the points of the ephemeris, and the one of Newton falls behind" src="docs/images/mercury.png">

**A liquid** ([`liquid.py`](examples/liquid.py)), near its triple point. The energy, the pressure and the diffusion agree with the ones of the NIST:

| | verletnbody | NIST |
|---|---|---|
| Energy per atom ($`\varepsilon`$) | -5.794 | -5.795 |
| Pressure ($`\varepsilon/\sigma^3`$) | 0.57 ± 0.03 | 0.55 |
| Diffusion ($`\sigma\sqrt{\varepsilon/m}`$) | 0.049 | 0.048 |

<img width="720" alt="Radial distribution of the liquid, with peaks at each layer of neighbours, and its mean square displacement, which grows as a straight line" src="docs/images/liquid.png">

**Three bodies in a figure of eight** ([`figure_of_eight.py`](examples/figure_of_eight.py)), and the error of each integrator on that orbit:

<img width="330" alt="Three bodies that follow each other along a figure of eight" src="docs/images/figure_of_eight.gif"> <img width="400" alt="Error of the energy with the number of forces computed, for the orders 2, 4, 6 and 8" src="docs/images/orders.png">

**The growth of planets** ([`planets.py`](examples/planets.py)). A thousand bodies around the Sun attract each other, collide and join until six planets and some small bodies are left:

<img width="820" alt="A disc of a thousand bodies at 0, 10, 100 and 2000 years" src="docs/images/planets.png">

**A crystal that melts** ([`melting.py`](examples/melting.py)) is the animation at the top.

## Choosing the step

- With order 2, use a step below 1/50 of the fastest period. For Lennard-Jones, 0.005 in units of $`\sigma\sqrt{m/\varepsilon}`$ is usual.
- For orbits without close encounters, order 8 is the fastest if the error has to be below 1e-5.
- If the energy of a simulation without a heat bath drifts, the step is too long.

## Limits

- The step is fixed. Two bodies that pass very close to each other need a shorter one, or a softened gravity.
- Gravity adds all the pairs: a step takes 20 ms with 1500 bodies. A step of a liquid with 864 atoms takes 3 ms.
- The relativistic term gives the right turn of an orbit, but not the small change of its period.

[How it works](docs/method.md) explains the integrators, the forces and the measurements.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/verletnbody/tree/coursework).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Physics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
