import numpy as np
import pytest

from verletnbody import (
    External,
    Gravity,
    Langevin,
    LennardJones,
    Orbit,
    Pair,
    Simulation,
    state_of,
)

SPRING = External(lambda x: (np.sum(x**2, axis=1) / 2, -x))

# Three equal masses that follow each other along a figure of eight.
# A. Chenciner and R. Montgomery (2000), with the digits of C. Simo.
EIGHT_POSITIONS = [[0.97000436, -0.24308753], [-0.97000436, 0.24308753], [0, 0]]
EIGHT_VELOCITIES = [
    [0.93240737 / 2, 0.86473146 / 2],
    [0.93240737 / 2, 0.86473146 / 2],
    [-0.93240737, -0.86473146],
]
EIGHT_PERIOD = 6.32591398


def kepler(steps, order, eccentricity=0.5):
    """Error after one turn of an orbit around two equal masses."""
    x, v = state_of(Orbit(1.0, eccentricity, 0.3, 0.4, 0.5, 0.0), 2.0)
    simulation = Simulation([x / 2, -x / 2], [v / 2, -v / 2], 1.0, Gravity(), order=order)
    simulation.run(2 * np.pi / np.sqrt(2) / steps, steps, steps)
    return np.linalg.norm(simulation.positions[0] - x / 2)


@pytest.mark.parametrize(("order", "steps"), [(2, 400), (4, 200), (6, 100), (8, 60)])
def test_order_of_the_integrator(order, steps):
    rate = np.log2(kepler(steps, order) / kepler(2 * steps, order))
    assert rate == pytest.approx(order, abs=0.35)


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_going_back_in_time(order):
    simulation = Simulation(EIGHT_POSITIONS, EIGHT_VELOCITIES, 1.0, Gravity(), order=order)
    simulation.run(0.01, 200)
    simulation.run(-0.01, 200)
    assert simulation.time == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(simulation.positions, EIGHT_POSITIONS, atol=1e-12)
    np.testing.assert_allclose(simulation.velocities, EIGHT_VELOCITIES, atol=1e-12)


def test_figure_of_eight():
    simulation = Simulation(EIGHT_POSITIONS, EIGHT_VELOCITIES, 1.0, Gravity(), order=8)
    third = simulation.run(EIGHT_PERIOD / 300, 100).positions[-1]
    # After a third of the period, each body is where another one was.
    np.testing.assert_allclose(third[[1, 2, 0]], EIGHT_POSITIONS, atol=1e-6)
    simulation.run(EIGHT_PERIOD / 300, 200)
    np.testing.assert_allclose(simulation.positions, EIGHT_POSITIONS, atol=1e-6)


def test_error_of_the_energy_does_not_grow():
    x, v = state_of(Orbit(1.0, 0.3, 0.0, 0.0, 0.0, 0.0), 1.0)
    simulation = Simulation([[0, 0, 0], x], [[0, 0, 0], v], [1, 1e-12], Gravity())
    energy = simulation.run(2 * np.pi / 100, 20_000).energy
    first, last = np.abs(energy / energy[0] - 1).reshape(-1)[1:].reshape(10, -1).max(axis=1)[[0, 9]]
    assert first < 5e-3
    assert last == pytest.approx(first, rel=0.01)


def test_conserved_quantities():
    rng = np.random.default_rng(1)
    x, v = rng.normal(size=(2, 12, 3))
    masses = rng.uniform(1, 2, 12)
    springs = Pair(lambda r: (r**2 / 2, -r))
    run = Simulation(x, v, masses, [springs, Gravity(softening=0.5)], order=6).run(0.01, 300, 100)
    np.testing.assert_allclose(run.energy, run.energy[0], rtol=1e-9)
    np.testing.assert_allclose(run.momentum, run.momentum[[0] * 4], atol=1e-10)
    spin = np.sum(masses[:, None] * np.cross(x, v), axis=0)
    np.testing.assert_allclose(run.angular_momentum, [spin] * 4, atol=1e-9)


def test_angular_momentum_in_two_dimensions():
    run = Simulation([[2.0, 0.0]], [[0.0, 3.0]], 5.0, []).run(0.1, 2)
    np.testing.assert_allclose(run.angular_momentum, 30)
    line = Simulation([[2.0]], [[0.0]], 5.0, []).run(0.1, 2)
    with pytest.raises(ValueError, match="two or three dimensions"):
        _ = line.angular_momentum


def test_perihelion_in_general_relativity():
    # The orbit turns 6 pi G M / (c^2 a (1 - e^2)) each time.
    light, e = 200.0, 0.3
    x, v = state_of(Orbit(1.0, e, 0.0, 0.0, 0.0, 0.0), 1.0)
    turns = 5
    simulation = Simulation(
        [[0, 0, 0], x], [[0, 0, 0], v], [1, 1e-12], Gravity(light=light), order=8
    )
    run = simulation.run(2 * np.pi / 200, 200 * turns + 40)
    apart = run.positions[:, 1] - run.positions[:, 0]
    distance = np.linalg.norm(apart, axis=1)
    last = 200 * turns - 20 + np.argmin(distance[200 * turns - 20 :])
    near = slice(last - 3, last + 4)
    angle = np.unwrap(np.arctan2(apart[near, 1], apart[near, 0]))
    curve = np.polyfit(angle, distance[near], 4)
    roots = np.roots(np.polyder(curve))
    closest = roots[np.argmin(np.abs(roots - angle[3]))].real
    expected = 6 * np.pi / (light**2 * (1 - e**2)) * turns
    assert closest == pytest.approx(expected, rel=0.01)


def test_frames_and_a_second_call():
    simulation = Simulation([[1.0]], [[0.0]], 1.0, SPRING)
    first = simulation.run(0.1, 25, 10)
    np.testing.assert_allclose(first.times, [0, 1, 2])
    second = simulation.run(0.1, 5, 5)
    np.testing.assert_allclose(second.times, [2.5, 3])
    whole = Simulation([[1.0]], [[0.0]], 1.0, SPRING).run(0.1, 30)
    np.testing.assert_allclose(second.positions[-1], whole.positions[-1], rtol=1e-12)


def test_ideal_gas_in_a_box():
    rng = np.random.default_rng(3)
    x, v = rng.uniform(0, 4, (50, 3)), rng.normal(size=(50, 3))
    run = Simulation(x, v + 100, 2.0, [], box=[4, 5, 6]).run(0.1, 1)
    rest = v - v.mean(axis=0)
    temperature = 2 * np.sum(rest**2) / (49 * 3)
    np.testing.assert_allclose(run.temperature, temperature, rtol=1e-9)
    np.testing.assert_allclose(run.pressure, 50 * temperature / 120, rtol=1e-9)
    still = Simulation(x, v, 2.0, []).run(0.1, 0)
    np.testing.assert_allclose(still.temperature, 2 * np.sum(v**2) / 150)
    with pytest.raises(ValueError, match="periodic box"):
        _ = still.pressure


def test_heat_bath():
    # Independent particles in a trap: <x^2> = T / k and <v^2> = T / m.
    trap = External(lambda x: (2 * np.sum(x**2, axis=1), -4 * x))
    start = np.zeros((4000, 1))
    bath = Langevin(temperature=1.5, friction=2.0)
    simulation = Simulation(start, start, 3.0, trap, bath=bath, seed=5)
    simulation.run(0.1, 60)
    run = simulation.run(0.1, 200, 20)
    # There are some 40,000 independent samples: the error of a variance is 0.7 %.
    assert np.mean(run.positions**2) == pytest.approx(1.5 / 4, rel=0.025)
    assert np.mean(run.velocities**2) == pytest.approx(1.5 / 3, rel=0.025)


def test_heat_bath_with_the_same_seed():
    def end(seed):
        bath = Langevin(1.0, 1.0)
        simulation = Simulation([[0.0]], [[0.0]], 1.0, SPRING, bath=bath, seed=seed)
        return simulation.run(0.1, 10).positions[-1, 0, 0]

    assert end(1) == end(1) != end(2)


def test_merge():
    x = [[0, 0], [1, 0], [5, 5], [2, 0], [9, 9], [5, 5.5]]
    v = [[1, 0], [0, 1], [2, 2], [0, 0], [3, 3], [0, 0]]
    masses = np.array([1.0, 2, 3, 4, 5, 6])
    simulation = Simulation(x, v, masses, Gravity())
    momentum = masses @ np.array(v)
    radii = simulation.merge([0.6, 0.6, 0.3, 0.6, 0.3, 0.3])
    np.testing.assert_allclose(simulation.masses, [7, 9, 5])
    np.testing.assert_allclose(simulation.positions, [[10 / 7, 0], [5, 16 / 3], [9, 9]])
    np.testing.assert_allclose(simulation.masses @ simulation.velocities, momentum)
    np.testing.assert_allclose(radii**3, [3 * 0.6**3, 2 * 0.3**3, 0.3**3])
    np.testing.assert_allclose(simulation.merge(radii), radii)
    simulation.run(0.01, 1)


def test_wrong_arguments():
    x = np.zeros((2, 3))
    x[1] = 1
    with pytest.raises(ValueError, match="one row per particle"):
        Simulation(x, x[:1], 1.0, [])
    with pytest.raises(ValueError, match="masses must be positive"):
        Simulation(x, x, [1, 0], [])
    with pytest.raises(ValueError, match="must be finite"):
        Simulation(x, x * np.nan, 1.0, [])
    with pytest.raises(ValueError, match="box must be positive"):
        Simulation(x, x, 1.0, [], box=0)
    with pytest.raises(ValueError, match="order must be"):
        Simulation(x, x, 1.0, [], order=3)
    with pytest.raises(ValueError, match="needs order 2"):
        Simulation(x, x, 1.0, [], order=4, bath=Langevin(1, 1))
    with pytest.raises(ValueError, match="same point"):
        Simulation(0 * x, x, 1.0, Gravity())
    with pytest.raises(ValueError, match="steps must be"):
        Simulation(x, x, 1.0, []).run(0.1, -1)
    with pytest.raises(ValueError, match="cannot be joined"):
        Simulation(x, x, 1.0, [], box=5).merge(1.0)


def test_step_that_is_too_long():
    x = np.stack(np.meshgrid(*[np.arange(5) * 1.2] * 3), axis=-1).reshape(-1, 3)
    v = np.random.default_rng(4).normal(size=x.shape)
    simulation = Simulation(x, v, 1.0, LennardJones(), box=6.0)
    with pytest.raises(FloatingPointError, match="shorter step"):
        simulation.run(0.1, 2000, 2000)
