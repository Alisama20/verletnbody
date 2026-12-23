import numpy as np
import pytest

from verletnbody import mean_square_displacement, radial_distribution


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_points_at_random_have_no_structure(ndim):
    rng = np.random.default_rng(ndim)
    distance, density = radial_distribution(rng.uniform(-9, 9, (30, 400, ndim)), 6.0, 10)
    assert distance[0] == pytest.approx(0.15)
    # The first interval has the fewest pairs: some 300 in three dimensions.
    np.testing.assert_allclose(density, 1, atol=0.2)
    assert density[-1] == pytest.approx(1, abs=0.02)


def test_neighbours_of_a_square_lattice():
    x = np.stack(np.meshgrid(np.arange(8), np.arange(8)), axis=-1).reshape(-1, 2)
    distance, density = radial_distribution(x, [8, 8], bins=20, reach=2.1)
    near = np.abs(distance - 1) < 0.1
    rings = np.pi * np.diff(np.linspace(0, 2.1, 21) ** 2)
    neighbours = np.sum((density * rings)[near]) * 63 / 64
    assert neighbours == pytest.approx(4)


def test_reach_longer_than_half_of_the_box():
    with pytest.raises(ValueError, match="half of the box"):
        radial_distribution(np.zeros((3, 2)), 1.0, reach=0.6)


def test_displacement_against_the_definition():
    x = np.cumsum(np.random.default_rng(2).normal(size=(40, 5, 3)), axis=0) + 100
    expected = [0.0] + [np.mean(np.sum((x[lag:] - x[:-lag]) ** 2, axis=2)) for lag in range(1, 40)]
    np.testing.assert_allclose(mean_square_displacement(x), expected, rtol=1e-10)


def test_displacement_needs_three_axes():
    with pytest.raises(ValueError, match="three axes"):
        mean_square_displacement(np.zeros((4, 3)))
