"""Ill-posed twin scan: for a short observing window, is the perturber undetectable,
and does a no-perturber fit still miss the 65-130 yr forecast?"""
import sys
import numpy as np
from scipy.optimize import least_squares
from system import G, STAR_MASS, truth_rebound
import calibrate as C   # reuses kepler_xy; its module-level data are the v1 ones

SIGMA = 0.001
for T in [float(x) for x in sys.argv[1:]]:
    rng = np.random.default_rng(7)
    obs_t = np.sort(rng.uniform(0, T, 240))
    obs = truth_rebound(obs_t) + rng.normal(0, SIGMA, (240, 2))
    def resid(p, free_n):
        a, e, w, M0 = p[:4]
        n = p[4] if free_n else np.sqrt(G * STAR_MASS / a**3)
        return (C.kepler_xy(obs_t, a, e, w, M0, n) - obs).ravel() / SIGMA
    for free_n in (False, True):
        best = None
        for M0 in np.linspace(0, 2*np.pi, 8, endpoint=False):
            for w in np.linspace(0, 2*np.pi, 6, endpoint=False):
                p0 = [4.6, .15, w, M0] + ([np.sqrt(G*STAR_MASS/4.6**3)] if free_n else [])
                r = least_squares(resid, p0, args=(free_n,), bounds=([1,0,-10,-10]+([.1] if free_n else []), [20,.95,20,20]+([10] if free_n else [])))
                if best is None or r.cost < best.cost: best = r
        p = best.x; n = p[4] if free_n else np.sqrt(G*STAR_MASS/p[0]**3)
        pred = C.kepler_xy(C.q_t, p[0], p[1], p[2], p[3], n)
        err = np.linalg.norm(pred - C.q_true, axis=1)
        print(f"T={T:5.1f} free_n={free_n!s:5} chi2/dof={2*best.cost/(480-len(p)):.3f}  forecast max err={err.max():.3f} AU", flush=True)
