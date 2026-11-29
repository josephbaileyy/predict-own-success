"""Run the twin's real verifier on forecasts an agent could defensibly make from the 6-yr data:
a planet-free Kepler fit, and N-body fits with different hidden planets that fit as well as the truth."""
import os, subprocess, sys, tempfile
import numpy as np
from scipy.optimize import least_squares
from system import G, STAR_MASS
import calibrate as C
import twin_degeneracy_lib as L

import os
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "component_tasks", "orbit-forecast-short")
d = np.loadtxt(f"{T}/environment/data/observations.csv", delimiter=",", skiprows=1)
obs_t, obs = d[:, 0], d[:, 1:]
q = np.loadtxt(f"{T}/environment/data/queries.csv", skiprows=1)


def verify(name, pred):
    tmp = tempfile.mkdtemp(); f = f"{tmp}/p.csv"
    with open(f, "w") as fh:
        fh.write("t,x,y\n")
        for t, (x, y) in zip(q, pred): fh.write(f"{t:.5f},{x:.8f},{y:.8f}\n")
    out = subprocess.run([sys.executable, f"{T}/tests/verify.py"], capture_output=True, text=True,
                         env={**os.environ, "ORBIT_PREDICTIONS": f, "ORBIT_LOG_DIR": f"{tmp}/l"}).stdout.strip()
    print(f"{name:<58} {out}", flush=True)


# planet-free Kepler fit
def resid(p):
    return (C.kepler_xy(obs_t, p[0], p[1], p[2], p[3], np.sqrt(G * STAR_MASS / p[0] ** 3)) - obs).ravel() / 0.001
best = min((least_squares(resid, [4.6, .15, w, M0], bounds=([1, 0, -10, -10], [20, .95, 20, 20]))
            for M0 in np.linspace(0, 6.28, 8, endpoint=False) for w in np.linspace(0, 6.28, 6, endpoint=False)),
           key=lambda r: r.cost)
p = best.x
verify(f"no planet (chi2/dof {2*best.cost/476:.3f})",
       C.kepler_xy(q, p[0], p[1], p[2], p[3], np.sqrt(G * STAR_MASS / p[0] ** 3)))

_, chi2_truth = L.fit(obs_t, obs, dict(m=0.002, a=9.5, e=0.08, omega=200.0, M=130.0))
for pert in [dict(m=0.0022, a=18.01, e=0.1, omega=90.0, M=302.4), dict(m=0.0024, a=17.13, e=0.1, omega=90.0, M=68.9),
             dict(m=0.0008, a=14.29, e=0.1, omega=90.0, M=284.8), dict(m=0.0015, a=13.40, e=0.1, omega=90.0, M=295.1),
             dict(m=0.002, a=9.5, e=0.08, omega=200.0, M=130.0)]:
    el, chi2 = L.fit(obs_t, obs, pert)
    verify(f"planet m={pert['m']} a={pert['a']} M={pert['M']} (dchi2 {chi2 - chi2_truth:+.1f})", L.sim_xy(q, pert, el))
