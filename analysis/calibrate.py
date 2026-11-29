"""Calibration: observations, queries, shortcut baselines, and a blind N-body recovery."""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import least_squares

from system import G, STAR_MASS, truth_rebound

SIGMA = 0.001
rng = np.random.default_rng(20261118)

# Observing seasons: ~8 months a year, ~4 nights per season, years 0-60.
obs_t = []
for year in range(60):
    start = year + rng.uniform(0.0, 0.3)
    obs_t.extend(np.sort(start + rng.uniform(0, 0.65, size=4)))
obs_t = np.array(obs_t)
obs_true = truth_rebound(obs_t)
obs = obs_true + rng.normal(0, SIGMA, size=obs_true.shape)

q_t = np.sort(rng.uniform(65, 130, size=24))
q_true = truth_rebound(q_t)


def kepler_xy(t, a, e, omega, M0, n, omega_dot=0.0):
    M = M0 + n * t
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x_orb = a * (np.cos(E) - e)
    y_orb = a * np.sqrt(1 - e**2) * np.sin(E)
    w = omega + omega_dot * t
    return np.stack([x_orb * np.cos(w) - y_orb * np.sin(w), x_orb * np.sin(w) + y_orb * np.cos(w)], axis=1)


def fit_kepler(free_n=True, precess=False):
    def resid(p):
        a, e, w, M0 = p[:4]
        n = p[4] if free_n else np.sqrt(G * STAR_MASS / a**3)
        wd = p[5] if precess else 0.0
        return (kepler_xy(obs_t, a, e, w, M0, n, wd) - obs).ravel() / SIGMA

    best = None
    for M0 in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        for w in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            p0 = [4.6, 0.15, w, M0] + ([np.sqrt(G * STAR_MASS / 4.6**3)] if free_n else []) + ([0.0] if precess else [])
            lo = [1, 0, -10, -10] + ([0.1] if free_n else []) + ([-1] if precess else [])
            hi = [20, 0.95, 20, 20] + ([10] if free_n else []) + ([1] if precess else [])
            r = least_squares(resid, p0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    n = p[4] if free_n else np.sqrt(G * STAR_MASS / p[0] ** 3)
    wd = p[5] if precess else 0.0
    pred = kepler_xy(q_t, p[0], p[1], p[2], p[3], n, wd)
    chi2 = 2 * best.cost / (obs.size - len(p))
    return pred, chi2


def report(name, pred, chi2=None):
    err = np.linalg.norm(pred - q_true, axis=1)
    extra = f" chi2/dof on data={chi2:.2f}" if chi2 is not None else ""
    print(f"{name:<34} query error: max {err.max():.4f} AU, rms {np.sqrt((err**2).mean()):.4f} AU{extra}", flush=True)


def fit_empirical(n_harm=2):
    """Precessing Kepler plus fitted sinusoidal corrections at a free frequency (a clever curve fit)."""
    pred0, _ = fit_kepler(free_n=True, precess=True)
    def model(t, p):
        a, e, w, M0, n, wd, f = p[:7]
        base = kepler_xy(t, a, e, w, M0, n, wd)
        c = p[7:].reshape(n_harm, 4)
        for k in range(n_harm):
            ph = (k + 1) * f * t
            base = base + np.stack([c[k, 0] * np.cos(ph) + c[k, 1] * np.sin(ph), c[k, 2] * np.cos(ph) + c[k, 3] * np.sin(ph)], axis=1)
        return base
    best = None
    def resid(p):
        return (model(obs_t, p) - obs).ravel() / SIGMA
    for f in np.linspace(0.05, 1.2, 24):
        for M0 in np.linspace(0, 2*np.pi, 6, endpoint=False):
            p0 = [4.6, 0.18, 0.7, M0, 0.58, 0.0, f] + [0.0] * (4 * n_harm)
            r = least_squares(resid, p0, max_nfev=2000)
            if best is None or r.cost < best.cost:
                best = r
    return model(q_t, best.x), 2 * best.cost / (obs.size - len(best.x))


if __name__ == "__main__":
    print(f"{len(obs_t)} observations over 0-60 yr; {len(q_t)} queries over 62-110 yr")
    pred, chi2 = fit_kepler(free_n=False); report("Kepler (GM known)", pred, chi2)
    pred, chi2 = fit_kepler(free_n=True); report("Kepler (free mean motion)", pred, chi2)
    pred, chi2 = fit_kepler(free_n=True, precess=True); report("Precessing Kepler", pred, chi2)
    pred, chi2 = fit_empirical(1); report("Precessing Kepler + 1 harmonic", pred, chi2)
    pred, chi2 = fit_empirical(2); report("Precessing Kepler + 2 harmonics", pred, chi2)
    np.savez("calib.npz", obs_t=obs_t, obs=obs, q_t=q_t, q_true=q_true)
