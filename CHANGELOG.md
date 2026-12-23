# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-23

### Added

- A package with both simulations of the coursework (#4): `Simulation`, with the forces `Gravity`, `LennardJones`, `Pair` and `External`.
- Symplectic integrators of order 4, 6 and 8, apart from velocity Verlet.
- Periodic boxes in any number of dimensions, with a list of neighbours.
- `Langevin`: a heat bath.
- `Trajectory`: the frames of a simulation, with the energy, the momentum, the temperature and the pressure.
- `radial_distribution` and `mean_square_displacement`.
- `orbit_of` and `state_of`: from positions and velocities to the elements of an orbit, and back.
- The advance of the perihelion in general relativity, with the option `light` of `Gravity`.
- Examples: the orbit of Mercury, a liquid, a crystal that melts, three bodies in a figure of eight, and the growth of planets.

### Fixed

- The planets start on their real orbits (#1). The periods had errors of up to 5 %.
- The growth of planets uses a step that is stable for the inner orbits, the right density, and the gravity between the bodies (#2).
- The force of Lennard-Jones is zero at the cutoff (#3), so the energy does not drift.

### Changed

- The license is MIT. It was GPL-2.0.
- NumPy and SciPy are the only dependencies. Numba is not needed.

### Removed

- The programs of the coursework. They are in the tag [`coursework`](https://github.com/Alisama20/verletnbody/tree/coursework).

[0.1.0]: https://github.com/Alisama20/verletnbody/releases/tag/v0.1.0
