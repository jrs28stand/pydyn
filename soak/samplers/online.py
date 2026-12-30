"""Dynare's online sampler (Liu and West): online.py PARTICLES SEED.  It has its own particle filter and no bound, so it cannot be run on the study's models.
Here: An and Schorfheide's model at second order, the data of soak/joint/run_ansch.py; compare with joint sampling (soak/joint/data/ansch_joint2_0.npz)."""
import sys
from run_ansch import *
from pydyn.nonlinear_estimation import NonlinearEstimation
N, seed = int(sys.argv[1]), int(sys.argv[2])
out = Path(__file__).resolve().parent / "data" / f"ansch_online_{seed}.npz"
if out.exists(): sys.exit()
P, e, nm, th, data, var = setup(2)
src = (Path(__file__).resolve().parent / "ansch_smooth.mod").read_text()
import re
for v, s2 in zip(e.model.varobs, var): src = re.sub(rf"var {v}; stderr [0-9.]+;", f"var {v}; stderr {np.sqrt(s2):.12g};", src)
f = SCRATCH / f"ansch_smooth_{os.getpid()}.mod"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(src)
m = pydyn.Model(pydyn.run_preprocessor(f))
est_ = NonlinearEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, order=2, nobs=len(data), first_obs=1, posterior_sampling_method="online",
                           **{"particle.pruning": True})
print("measurement error", getattr(m, "Correlation_matrix_ME", None), np.diag(np.atleast_2d(getattr(m, "Sigma_e_me", getattr(m, "H_me", np.zeros((3,3)))))), var, "pruning", est_.particle.pruning, "start", est_.x0, flush=True)
t = time.time()
r = est_.sample(method="online", seed=seed, rng="numpy", sampler_options=dict(particles=N))
X = r.particles
np.savez_compressed(out, x=X, time=time.time() - t, truth=th, names=nm)
j = np.array([tth(nm, a)[0] for a in np.load(Path(OUT) / "ansch_joint2_0.npz")["x"]])
print("s", time.time() - t, "distinct", len(np.unique(X[:, 0])))
for i, n in enumerate(nm): print(f"{n:6s} true {th[i]:.3f} online {X[:, i].mean():.4f} sd {X[:, i].std():.4f}  joint {j[:, i].mean():.4f} sd {j[:, i].std():.4f}")
