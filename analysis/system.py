"""Invented star + unseen perturber + observed small body. Ground truth for the task.

Units: AU, years, solar masses; G = 4 pi^2. All motion is coplanar (x, y).
The observed body is massless. Positions are reported relative to the star.
"""
from __future__ import annotations

import numpy as np
import rebound
from scipy.integrate import solve_ivp

G = 4 * np.pi**2
STAR_MASS = 0.85

# Hidden truth (osculating heliocentric elements at t = 0, angles in degrees).
PERTURBER = dict(m=0.002, a=9.5, e=0.08, omega=200.0, M=130.0)
OBJECT = dict(a=4.6, e=0.18, omega=40.0, M=10.0)


def initial_state(star_mass=STAR_MASS, perturber=PERTURBER, obj=OBJECT):
    """Barycentric Cartesian state [star, perturber, object] (positions, velocities) via REBOUND."""
    sim = rebound.Simulation()
    sim.G = G
    sim.add(m=star_mass)
    sim.add(m=perturber["m"], a=perturber["a"], e=perturber["e"], omega=np.radians(perturber["omega"]),
            M=np.radians(perturber["M"]), primary=sim.particles[0])
    sim.add(m=0.0, a=obj["a"], e=obj["e"], omega=np.radians(obj["omega"]), M=np.radians(obj["M"]),
            primary=sim.particles[0])
    sim.move_to_com()
    pos = np.array([[p.x, p.y] for p in sim.particles])
    vel = np.array([[p.vx, p.vy] for p in sim.particles])
    masses = np.array([p.m for p in sim.particles])
    return masses, pos, vel


def truth_rebound(times, **kw):
    masses, pos, vel = initial_state(**kw)
    sim = rebound.Simulation()
    sim.G = G
    sim.integrator = "ias15"
    for m, r, v in zip(masses, pos, vel):
        sim.add(m=m, x=r[0], y=r[1], vx=v[0], vy=v[1])
    out = []
    for t in times:
        sim.integrate(t, exact_finish_time=1)
        s, b = sim.particles[0], sim.particles[2]
        out.append((b.x - s.x, b.y - s.y))
    return np.array(out)


def truth_scipy(times, **kw):
    masses, pos, vel = initial_state(**kw)
    n = len(masses)

    def rhs(t, y):
        r = y[: 2 * n].reshape(n, 2)
        acc = np.zeros_like(r)
        for i in range(n):
            for j in range(n):
                if i != j and masses[j] > 0:
                    d = r[j] - r[i]
                    acc[i] += G * masses[j] * d / np.linalg.norm(d) ** 3
        return np.concatenate([y[2 * n:], acc.ravel()])

    y0 = np.concatenate([pos.ravel(), vel.ravel()])
    sol = solve_ivp(rhs, (0, max(times)), y0, method="DOP853", t_eval=np.sort(times), rtol=1e-12, atol=1e-14)
    order = np.argsort(np.argsort(times))
    r = sol.y[: 2 * n].T.reshape(-1, n, 2)[order]
    return r[:, 2] - r[:, 0]


if __name__ == "__main__":
    ts = np.linspace(0, 110, 400)
    a, b = truth_rebound(ts), truth_scipy(ts)
    print("max |IAS15 - DOP853| =", np.abs(a - b).max(), "AU")
