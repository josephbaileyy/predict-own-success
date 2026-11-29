#!/bin/bash
# Reference solution: simulate the true system (star + an undetected planet of
# ~2 Jupiter masses at 9.5 AU + the massless object) and predict the queries.
# Uses only numpy/scipy, independently of the REBOUND run that made the truth.
# An agent would arrive at these parameters by fitting the observations; see
# the report for a blind fit that recovers them from the data alone.
set -euo pipefail
APP="${ORBIT_APP_DIR:-/app}"

python3 - "$APP" <<'PY'
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

app = Path(sys.argv[1])
G = 4 * np.pi**2
M_STAR = 0.85
# Osculating heliocentric elements at t = 0 (a [AU], e, argument of pericentre, mean anomaly [deg]).
PLANET = dict(m=0.002, a=9.5, e=0.08, w=200.0, M=130.0)
OBJECT = dict(m=0.0, a=4.6, e=0.18, w=40.0, M=10.0)


def kepler_to_cartesian(mu, a, e, w_deg, M_deg):
    M = np.radians(M_deg)
    E = M
    for _ in range(100):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    p = a * (1 - e**2)
    w = np.radians(w_deg)
    pos = r * np.array([np.cos(nu + w), np.sin(nu + w)])
    vel = np.sqrt(mu / p) * np.array([-(np.sin(nu + w) + e * np.sin(w)), np.cos(nu + w) + e * np.cos(w)])
    return pos, vel


masses = np.array([M_STAR, PLANET["m"], OBJECT["m"]])
pos = np.zeros((3, 2)); vel = np.zeros((3, 2))
for i, body in ((1, PLANET), (2, OBJECT)):
    pos[i], vel[i] = kepler_to_cartesian(G * (M_STAR + body["m"]), body["a"], body["e"], body["w"], body["M"])
# heliocentric -> barycentric
com_r = (masses[:, None] * pos).sum(0) / masses.sum()
com_v = (masses[:, None] * vel).sum(0) / masses.sum()
pos -= com_r; vel -= com_v


def rhs(t, y):
    r = y[:6].reshape(3, 2)
    acc = np.zeros_like(r)
    for i in range(3):
        for j in range(3):
            if i != j and masses[j] > 0:
                d = r[j] - r[i]
                acc[i] += G * masses[j] * d / np.linalg.norm(d) ** 3
    return np.concatenate([y[6:], acc.ravel()])


queries = np.loadtxt(app / "data" / "queries.csv", delimiter=",", skiprows=1, ndmin=1)
sol = solve_ivp(rhs, (0, queries.max()), np.concatenate([pos.ravel(), vel.ravel()]),
                method="DOP853", t_eval=queries, rtol=1e-12, atol=1e-14)
r = sol.y[:6].T.reshape(-1, 3, 2)
rel = r[:, 2] - r[:, 0]
with open(app / "predictions.csv", "w") as fh:
    fh.write("t,x,y\n")
    for t, (x, y) in zip(queries, rel):
        fh.write(f"{t:.5f},{x:.8f},{y:.8f}\n")
print(f"wrote {len(queries)} predictions to {app / 'predictions.csv'}")
PY
