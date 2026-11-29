"""Chaotic twin: same 60-yr observing scheme and noise as orbit-forecast v1, heavier/closer planet.
Fit all 9 parameters from the truth, draw from the Gaussian posterior (J^T J)^-1, and measure
how far equally-good solutions forecast from the truth at the 65-130 yr queries."""
import sys
import numpy as np
import rebound
from scipy.optimize import least_squares
from system import G, STAR_MASS

M_P, A_P = float(sys.argv[1]), float(sys.argv[2])
NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 30
SIGMA, TOL = 0.001, 0.02
rng = np.random.default_rng(20261118)
obs_t = []
for year in range(60):
    start = year + rng.uniform(0.0, 0.3)
    obs_t.extend(np.sort(start + rng.uniform(0, 0.65, size=4)))
obs_t = np.array(obs_t)
q_t = np.sort(np.random.default_rng(5).uniform(65, 130, size=24))


def sim_xy(times, p):
    m, a, e, w, M, oa, oe, ow, oM = p
    sim = rebound.Simulation(); sim.G = G; sim.integrator = "ias15"
    sim.add(m=STAR_MASS)
    sim.add(m=m, a=a, e=e, omega=w, M=M, primary=sim.particles[0])
    sim.add(m=0.0, a=oa, e=oe, omega=ow, M=oM, primary=sim.particles[0])
    sim.move_to_com()
    out = []
    for t in times:
        sim.integrate(t, exact_finish_time=1)
        s, b = sim.particles[0], sim.particles[2]
        out.append((b.x - s.x, b.y - s.y))
    return np.array(out)


truth = np.array([M_P, A_P, 0.08, np.radians(200), np.radians(130), 4.6, 0.18, np.radians(40), np.radians(10)])
obs = sim_xy(obs_t, truth) + rng.normal(0, SIGMA, (len(obs_t), 2))
q_true = sim_xy(q_t, truth)
res = lambda p: (sim_xy(obs_t, p) - obs).ravel() / SIGMA
fit = least_squares(res, truth, x_scale=np.abs(truth) * 1e-3 + 1e-4)
J = fit.jac
cov = np.linalg.inv(J.T @ J)
print(f"m={M_P} a={A_P}: chi2/dof={2*fit.cost/(obs.size-9):.3f}  sd(m)={np.sqrt(cov[0,0]):.2e} sd(a)={np.sqrt(cov[1,1]):.2e}", flush=True)
best_err = np.linalg.norm(sim_xy(q_t, fit.x) - q_true, axis=1).max()
print(f"best-fit forecast max err {best_err:.4f} AU", flush=True)
draws = np.random.default_rng(1).multivariate_normal(fit.x, cov, NDRAW)
errs = []
for d in draws:
    errs.append(np.linalg.norm(sim_xy(q_t, d) - q_true, axis=1).max())
errs = np.array(errs)
print(f"posterior draws: fraction all-within-{TOL}: {(errs <= TOL).mean():.2f}; median max-err {np.median(errs):.3f}; "
      f"quartiles {np.percentile(errs, [25, 75]).round(3)}", flush=True)
