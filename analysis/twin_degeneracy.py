"""Non-identifiability proof for the ill-posed twin.

Draw hidden-planet configurations from a broad prior, fit only the observed body's
initial elements to the short-window data, keep those that fit as well as the truth
(delta chi2 < 9.5, i.e. not rejectable at ~95% for 4 fitted params... generous),
and ask what fraction forecast every query within the tolerance of the truth.
"""
import sys
import numpy as np
import rebound
from scipy.optimize import least_squares
from system import G, STAR_MASS, OBJECT
import calibrate as C

T = float(sys.argv[1]); NDRAW = int(sys.argv[2]); SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SIGMA, TOL = 0.001, 0.02
rng = np.random.default_rng(7)
obs_t = np.sort(rng.uniform(0, T, 240))
from system import truth_rebound
obs = truth_rebound(obs_t) + rng.normal(0, SIGMA, (240, 2))
q_t, q_true = C.q_t, C.q_true


def sim_xy(times, pert, obj):
    sim = rebound.Simulation(); sim.G = G; sim.integrator = "whfast"; sim.dt = 0.02
    sim.add(m=STAR_MASS)
    if pert["m"] > 0:
        sim.add(m=pert["m"], a=pert["a"], e=pert["e"], omega=np.radians(pert["omega"]), M=np.radians(pert["M"]), primary=sim.particles[0])
    sim.add(m=0.0, a=obj[0], e=obj[1], omega=obj[2], M=obj[3], primary=sim.particles[0])
    sim.move_to_com()
    out = []
    for t in times:
        sim.integrate(t, exact_finish_time=1)
        s, b = sim.particles[0], sim.particles[-1]
        out.append((b.x - s.x, b.y - s.y))
    return np.array(out)


def fit(pert):
    p0 = [OBJECT["a"], OBJECT["e"], np.radians(OBJECT["omega"]), np.radians(OBJECT["M"])]
    r = least_squares(lambda p: (sim_xy(obs_t, pert, p) - obs).ravel() / SIGMA, p0,
                      bounds=([3, 0, -7, -7], [7, 0.6, 7, 7]), x_scale=[0.01, 0.01, 0.01, 0.01])
    return r.x, 2 * r.cost


truth_p = dict(m=0.002, a=9.5, e=0.08, omega=200.0, M=130.0)
_, chi2_truth = fit(truth_p)
_, chi2_none = fit(dict(m=0.0))
print(f"T={T}: chi2 truth-planet={chi2_truth:.1f}  no-planet={chi2_none:.1f}  (n=480)", flush=True)

prng = np.random.default_rng(SEED)
rows = []
for k in range(NDRAW):
    pert = dict(m=float(10 ** prng.uniform(-3.5, -2.2)), a=float(prng.uniform(6.5, 20)), e=float(prng.uniform(0, 0.2)),
                omega=float(prng.uniform(0, 360)), M=float(prng.uniform(0, 360)))
    el, chi2 = fit(pert)
    err = np.linalg.norm(sim_xy(q_t, pert, el) - q_true, axis=1).max()
    rows.append((chi2 - chi2_truth, err))
    print(f"{k:3d} m={pert['m']:.4f} a={pert['a']:5.2f} M={pert['M']:5.1f} dchi2={chi2 - chi2_truth:7.1f} forecast max err={err:.3f}", flush=True)
rows = np.array(rows)
ok = rows[:, 0] < 9.5
print(f"\nconsistent draws: {ok.sum()}/{len(rows)}; of those within {TOL} AU at all queries: {(rows[ok, 1] <= TOL).sum()}"
      f"; median max-err {np.median(rows[ok, 1]):.3f} AU; min {rows[ok, 1].min():.3f}")
np.save(f"twin_deg_T{T:g}_s{SEED}.npy", rows)
