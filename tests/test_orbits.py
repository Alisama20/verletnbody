import numpy as np
import pytest

from verletnbody import (
    GRAVITY,
    PLANETS,
    Gravity,
    Langevin,
    LennardJones,
    Orbit,
    Simulation,
    orbit_of,
    solar_system,
    state_of,
)

# Positions (au) 20 years after the start, on day 2458850.0, with the ecliptic as the plane xy.
# Jet Propulsion Laboratory, https://ssd.jpl.nasa.gov/horizons/
IN_2020 = {
    "Sun": (-0.00380351, 0.00743863, 0.00002324),
    "Mercury": (-0.05600253, -0.45443823, -0.03293021),
    "Venus": (0.71855335, 0.07002227, -0.04080315),
    "Earth": (-0.17872972, 0.97502587, -0.00002072),
    "Mars": (-1.31973854, -0.88352205, 0.01364091),
    "Jupiter": (0.52605564, -5.19302486, 0.00976834),
    "Saturn": (3.79587091, -9.27960899, 0.01024147),
    "Uranus": (16.22055362, 11.38799419, -0.16784486),
    "Neptune": (29.23933700, -6.35820596, -0.54291549),
}


def angles(first, second):
    """Angle between the directions of some vectors, in seconds of arc."""
    cross = np.linalg.norm(np.cross(first, second), axis=1)
    return np.degrees(np.arctan2(cross, np.sum(first * second, axis=1))) * 3600


def test_planets_against_the_ephemeris():
    system = solar_system()
    assert system.names == ("Sun", *PLANETS) == tuple(IN_2020)
    simulation = Simulation(
        system.positions, system.velocities, system.masses, Gravity(GRAVITY), order=8
    )
    simulation.run(2.5, 2922, 2922)
    x, real = simulation.positions, np.array(list(IN_2020.values()))
    error = angles(x[1:] - x[0], real[1:] - real[0])
    # The simulation has no asteroids, no Moon and no relativity.
    assert np.all(error < [5, 5, 3, 2, 0.1, 0.1, 0.1, 0.1])


def test_periods_of_the_planets():
    system = solar_system()
    apart = system.positions[1:] - system.positions[0]
    speed = system.velocities[1:] - system.velocities[0]
    parameter = GRAVITY * (1 + system.masses[1:])
    period = 2 * np.pi * np.sqrt(orbit_of(apart, speed, parameter).semimajor ** 3 / parameter)
    # The others change the ellipse of each planet, so it is not exactly the mean one.
    days = [87.969, 224.701, 365.256, 686.980, 4332.6, 10759.2, 30685.4, 60189.0]
    np.testing.assert_allclose(period[:4], days[:4], rtol=1e-3)
    np.testing.assert_allclose(period[4:], days[4:], rtol=0.02)


def test_centre_of_mass_is_at_rest():
    system = solar_system(["Jupiter", "Earth"])
    assert system.names == ("Sun", "Jupiter", "Earth")
    np.testing.assert_allclose(system.masses @ system.positions, 0, atol=1e-16)
    np.testing.assert_allclose(system.masses @ system.velocities, 0, atol=1e-18)
    with pytest.raises(ValueError, match="unknown planets: Pluto"):
        solar_system(["Earth", "Pluto"])


def test_orbit_there_and_back():
    rng = np.random.default_rng(0)
    turn = 2 * np.pi
    orbit = Orbit(
        rng.uniform(0.1, 10, 500),
        rng.uniform(0.01, 0.99, 500),
        rng.uniform(0.01, 3.1, 500),
        *rng.uniform(0, turn, (3, 500)),
    )
    back = orbit_of(*state_of(orbit, 1.7), 1.7)
    for name, before, after in zip(Orbit._fields, orbit, back, strict=True):
        difference = after - before
        if name in ("node", "periapsis", "anomaly"):
            difference = np.remainder(difference + np.pi, turn) - np.pi
        np.testing.assert_allclose(difference, 0, atol=1e-8, err_msg=name)


def test_state_at_the_closest_point():
    x, v = state_of(Orbit(2.0, 0.5, 0.0, 0.0, 0.0, 0.0), 1.0)
    np.testing.assert_allclose(x, [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(v, [0, np.sqrt(1.5), 0], atol=1e-15)


def test_circle_in_the_plane():
    orbit = orbit_of([0, 2, 0], [-1 / np.sqrt(2), 0, 0], 1.0)
    assert orbit.semimajor == pytest.approx(2)
    assert orbit.eccentricity == pytest.approx(0, abs=1e-15)
    assert orbit.inclination == orbit.node == 0


def test_orbits_that_are_not_ellipses():
    with pytest.raises(ValueError, match="must be an ellipse"):
        state_of(Orbit(1.0, 1.2, 0.0, 0.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="not an ellipse"):
        orbit_of([1, 0, 0], [0, 2, 0], 1.0)


def test_lennard_jones_liquid_of_the_nist():
    # NIST, Lennard-Jones fluid with the cutoff at 3 and tail corrections:
    # energy -5.7947 per particle and pressure 0.5536 at T = 0.85 and density 0.82.
    # https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm
    side = 4 * (4 / 0.82) ** (1 / 3)
    corners = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    cells = np.stack(np.meshgrid(*[np.arange(4)] * 3), axis=-1).reshape(-1, 1, 3)
    x = (cells + corners).reshape(-1, 3) * side / 4
    fluid = LennardJones(cutoff=3.0, smooth=False)
    bath = Langevin(temperature=0.85, friction=1.0)
    simulation = Simulation(x, 0 * x, 1.0, fluid, box=side, bath=bath, seed=8)
    simulation.run(0.005, 1500, 1500)
    run = simulation.run(0.005, 4000, 10)
    energy, pressure = fluid.tail(0.82)
    # Statistical errors: 0.01 in the energy and 0.05 in the pressure.
    assert run.potential.mean() / 256 + energy == pytest.approx(-5.7947, abs=0.03)
    assert run.pressure.mean() + pressure == pytest.approx(0.5536, abs=0.15)
