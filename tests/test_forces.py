import numpy as np
import pytest
from scipy.integrate import trapezoid

from verletnbody import External, Gravity, LennardJones, Pair

rng = np.random.default_rng(7)
BOX = np.array([7.0, 8.0, 9.0])


def gas(count=60, box=BOX):
    """Particles at random that are not too close to each other."""
    points = []
    while len(points) < count:
        x = rng.uniform(0, box)
        apart = np.array([x - y for y in points]).reshape(-1, len(box))
        apart -= box * np.round(apart / box)
        if np.all(np.sum(apart**2, axis=1) > 0.8**2):
            points.append(x)
    return np.array(points)


FORCES = {
    "gravity": Gravity(1.3),
    "soft gravity": Gravity(1.3, softening=0.4),
    "relativity": Gravity(1.3, light=5.0),
    "lennard-jones": LennardJones(0.7, 1.1),
    "lennard-jones, only shifted": LennardJones(0.7, 1.1, cutoff=3.0, smooth=False),
    "lennard-jones, no cutoff": LennardJones(cutoff=np.inf),
    "springs": Pair(lambda r: (r**2 / 2, -r)),
    "short springs": Pair(lambda r: ((r - 2) ** 2 / 2, 2 - r), cutoff=2.0),
    "trap": External(lambda x: (np.sum(x**2, axis=1), -2 * x)),
}


@pytest.mark.parametrize("name", FORCES)
def test_force_is_the_derivative_of_the_energy(name):
    x, masses = gas(20), rng.uniform(1, 2, 20)
    forces = FORCES[name].evaluate(x, masses, None).forces
    h = 1e-5
    for particle, axis in ((0, 0), (7, 1), (19, 2)):
        step = np.zeros_like(x)
        step[particle, axis] = h
        up = FORCES[name].evaluate(x + step, masses, None).energy
        down = FORCES[name].evaluate(x - step, masses, None).energy
        assert forces[particle, axis] == pytest.approx((down - up) / (2 * h), rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("name", [name for name in FORCES if name != "trap"])
def test_virial_is_the_derivative_with_the_scale(name):
    x, masses = gas(20), rng.uniform(1, 2, 20)
    h = 1e-6
    change = [FORCES[name].evaluate(x * (1 + s), masses, None).energy for s in (h, -h)]
    virial = FORCES[name].evaluate(x, masses, None).virial
    assert virial == pytest.approx((change[1] - change[0]) / (2 * h), rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("cutoff", [1.5, 2.5, 3.5])
def test_periodic_box_against_the_sum_over_the_images(cutoff):
    x = gas()
    force = LennardJones(cutoff=cutoff)
    result = force.evaluate(x + BOX * rng.integers(-2, 3, x.shape), np.ones(len(x)), BOX)
    energy, forces = 0.0, np.zeros_like(x)
    for image in np.ndindex(3, 3, 3):
        apart = x[:, None] - x[None] + BOX * (np.array(image) - 1)
        r = np.linalg.norm(apart, axis=2)
        near = (r > 0) & (r < cutoff)
        r = np.where(near, r, 1)
        slope = -48 / cutoff**13 + 24 / cutoff**7
        level = 4 / cutoff**12 - 4 / cutoff**6
        energy += np.sum(near * (4 / r**12 - 4 / r**6 - level - slope * (r - cutoff))) / 2
        push = near * (48 / r**13 - 24 / r**7 + slope) / r
        forces += np.sum(push[..., None] * apart, axis=1)
    assert result.energy == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(result.forces, forces, atol=1e-11 * np.abs(forces).max())


def test_list_of_neighbours_follows_the_particles():
    force = LennardJones()
    x = gas()
    for _ in range(40):
        x = x + rng.normal(scale=0.02, size=x.shape)
        used = force.evaluate(x, np.ones(len(x)), BOX)
        new = LennardJones().evaluate(x, np.ones(len(x)), BOX)
        assert used.energy == pytest.approx(new.energy, rel=1e-12)
    # The same force in another box and with other particles.
    other = force.evaluate(x[:30], np.ones(30), BOX * 1.1)
    assert other.energy == LennardJones().evaluate(x[:30], np.ones(30), BOX * 1.1).energy
    alone = force.evaluate(x[:30], np.ones(30), None)
    assert alone.energy == LennardJones().evaluate(x[:30], np.ones(30), None).energy


def test_lennard_jones_is_smooth_at_the_cutoff():
    force = LennardJones(cutoff=2.5)
    pair = np.array([[0.0, 0.0], [2.5 - 1e-6, 0.0]])
    result = force.evaluate(pair, np.ones(2), None)
    assert abs(result.energy) < 1e-12
    assert np.abs(result.forces).max() < 1e-6
    jump = LennardJones(cutoff=2.5, smooth=False).evaluate(pair, np.ones(2), None)
    assert abs(jump.energy) < 1e-6
    assert jump.forces[0, 0] == pytest.approx(24 / 2.5**7 - 48 / 2.5**13, rel=1e-4)


def test_tail_is_the_integral_of_what_the_cutoff_leaves_out():
    force = LennardJones(epsilon=1.3, sigma=1.2, cutoff=3.1, smooth=False)
    density = 0.4
    r = np.geomspace(3.1, 3e3, 400_001)
    energy = 4 * 1.3 * ((1.2 / r) ** 12 - (1.2 / r) ** 6)
    push = 24 * 1.3 * (2 * (1.2 / r) ** 12 - (1.2 / r) ** 6)
    outside = 2 * np.pi * density * trapezoid(energy * r**2, r)
    inside = 2 * np.pi / 3 * density * 3.1**3 * energy[0]
    pressure = 2 * np.pi / 3 * density**2 * trapezoid(push * r**2, r)
    assert force.tail(density) == pytest.approx((outside + inside, pressure), rel=1e-6)


def test_blocks_of_the_sum_over_all_the_pairs():
    x, masses = rng.normal(size=(300, 2)), rng.uniform(size=300)
    apart = x[:, None] - x[None]
    r = np.sqrt(np.sum(apart**2, axis=2) + 0.1**2)
    result = Gravity(softening=0.1).evaluate(x, masses, None)
    forces = -np.einsum("i,j,ij,ijk->ik", masses, masses, 1 / r**3, apart)
    np.testing.assert_allclose(result.forces, forces, rtol=1e-10)
    pairs = np.triu_indices(300, 1)
    assert result.energy == pytest.approx(-np.sum(np.outer(masses, masses)[pairs] / r[pairs]))


def test_external_force_in_a_box():
    trap = External(lambda x: (x[:, 0], np.full_like(x, -1.0)))
    assert trap.evaluate(np.array([[12.5]]), np.ones(1), np.array([10.0])).energy == 2.5


def test_wrong_cutoff():
    with pytest.raises(ValueError, match="must be positive"):
        LennardJones(cutoff=0)
    for force in (LennardJones(cutoff=4), Gravity()):
        with pytest.raises(ValueError, match="more than half of the box"):
            force.evaluate(gas(5), np.ones(5), BOX)
