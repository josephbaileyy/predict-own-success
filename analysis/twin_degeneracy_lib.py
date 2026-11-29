import numpy as np, rebound
from scipy.optimize import least_squares
from system import G, STAR_MASS, OBJECT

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

def fit(obs_t, obs, pert, sigma=0.001):
    p0 = [OBJECT["a"], OBJECT["e"], np.radians(OBJECT["omega"]), np.radians(OBJECT["M"])]
    r = least_squares(lambda p: (sim_xy(obs_t, pert, p) - obs).ravel() / sigma, p0,
                      bounds=([3, 0, -7, -7], [7, 0.6, 7, 7]), x_scale=[0.01] * 4)
    return r.x, 2 * r.cost
