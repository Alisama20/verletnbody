# Method

## Integrators

The basic step is the one of velocity Verlet. With $`\mathbf a = \mathbf F/m`$,

```math
\mathbf v \mathrel{+}= \tfrac{h}{2}\,\mathbf a(\mathbf r), \qquad
\mathbf r \mathrel{+}= h\,\mathbf v, \qquad
\mathbf v \mathrel{+}= \tfrac{h}{2}\,\mathbf a(\mathbf r).
```

Each line is the exact motion of a simpler system: one with only the potential energy, or one with only the kinetic energy. The step is then *symplectic*. It follows exactly the motion of a system whose energy differs from the real one by $`O(h^2)`$, so the error of the energy goes up and down but does not grow. A step back also undoes a step forward.

It is stable for an oscillation of angular frequency $`\omega`$ only if $`\omega h < 2`$.

The integrators of higher order are symmetric sequences of the same step with lengths $`w_1h, w_2h, \dots`$, where $`\sum w_i = 1`$. The fractions make the errors of lower order cancel. Some are negative.

| Order | Forces per step | Fractions |
|---|---|---|
| 2 | 1 | velocity Verlet |
| 4 | 5 | Suzuki [1] |
| 6 | 9 | Kahan and Li [2] |
| 8 | 17 | Kahan and Li [2] |

## Forces between pairs

For a potential $`V(r)`$, the force on the particle $`i`$ is $`-V'(r)\,\mathbf r_{ij}/r`$. In a periodic box, $`\mathbf r_{ij}`$ goes to the closest image of the other particle, so the cutoff cannot be longer than half of the box.

With a cutoff, a list has the pairs that are closer than the cutoff plus a margin of 10 %. The list comes from a k-d tree, in a time proportional to $`N\log N`$. It is valid until a particle has moved half of the margin, some 8 steps in a liquid.

**Lennard-Jones.** With a cutoff $`r_c`$, by default the potential is

```math
V(r) = U(r) - U(r_c) - (r - r_c)\,U'(r_c), \qquad
U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right],
```

whose value and force are zero at $`r_c`$. With `smooth=False` the last term is not there. `LennardJones.tail` then gives the mean effect of the pairs beyond the cutoff on the energy and the pressure, for a uniform fluid:

```math
\frac{\Delta E}{N} = 2\pi\rho\int_{r_c}^\infty U\,r^2dr + \frac{2\pi}{3}\rho\,r_c^3\,U(r_c), \qquad
\Delta p = -\frac{2\pi}{3}\rho^2\int_{r_c}^\infty U'\,r^3dr.
```

**Gravity.** The main effect of general relativity on an orbit is that it turns. The energy

```math
V = -\frac{G m_1 m_2}{r}\left[1 + \frac{3G(m_1 + m_2)}{c^2\,r}\right]
```

gives the right angle in each period [3],

```math
\Delta\varpi = \frac{6\pi G(m_1 + m_2)}{c^2\,a(1 - e^2)}.
```

It is not the whole effect. The period has a relative error of the order of $`GM/(c^2a)`$, some 2e-7 for Mercury.

## Heat bath

The velocities follow the equation of Langevin, with friction $`\gamma`$ and random kicks. In the middle of each step, they change by the exact solution of that part:

```math
\mathbf v \leftarrow e^{-\gamma h}\,\mathbf v + \sqrt{(1 - e^{-2\gamma h})\,\frac{k_BT}{m}}\;\boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal N(0, 1).
```

This order of the parts has very small errors in the averages that depend on the positions [4]. The friction does not change the averages of the equilibrium, but it does change the diffusion. To measure it, turn the bath off once the system is at its temperature.

## Measurements

- **Temperature:** $`k_BT = 2K/N_f`$, with $`N_f`$ the number of degrees of freedom. In a periodic box the motion of the centre of mass is taken out.
- **Pressure:** $`p = \left(N k_BT + \tfrac{1}{d}\sum_{i<j}\mathbf r_{ij}\cdot\mathbf F_{ij}\right)/V`$ in $`d`$ dimensions.
- **Diffusion:** the slope of the mean square displacement, $`\langle|\mathbf r(t) - \mathbf r(0)|^2\rangle \to 2dDt`$. The average is over all the pairs of frames with the same separation, with a Fourier transform.

## Solar System

The positions, the velocities and the masses are the ones of the Jet Propulsion Laboratory on 1 January 2000 at noon [5]. The Earth and the Moon are one body at their centre of mass.

With them and Newton's gravity, the directions of the planets as seen from the Sun differ from the ephemeris by this angle, in seconds of arc:

| | Mercury | Venus | Earth | Mars | Jupiter to Neptune |
|---|---|---|---|---|---|
| after 20 years | 2.1 | 3.5 | 1.6 | 0.7 | below 0.1 |
| after 100 years | 20 | 17 | 8 | 4 | below 0.2 |

The rest is relativity, the asteroids and the Moon.

## References

1. M. Suzuki, *Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations*, Phys. Lett. A **146**, 319 (1990).
2. W. Kahan and R.-C. Li, *Composition constants for raising the orders of unconventional schemes for ordinary differential equations*, Math. Comput. **66**, 1089 (1997).
3. A. M. Nobili and I. W. Roxburgh, *Simulation of general relativistic corrections in long term numerical integrations of planetary orbits*, in Relativity in Celestial Mechanics and Astrometry, IAU Symposium 114, 105 (1986).
4. B. Leimkuhler and C. Matthews, *Robust and efficient configurational molecular sampling via Langevin dynamics*, J. Chem. Phys. **138**, 174102 (2013).
5. JPL Horizons, https://ssd.jpl.nasa.gov/horizons/, with the ephemeris DE441.
6. NIST Standard Reference Simulation Website, *Lennard-Jones fluid properties*, https://mmlapps.nist.gov/srs/LJ_PURE/.
