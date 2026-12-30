"""The study's estimation (fit2.py) on data simulated from the grid solution: gfit.py DATASETS METHODS [variant].  Results in data/study/."""
import json, pickle, shutil, sys
from pathlib import Path
import numpy as np
import models, fit2
from grid import simulate, TRUE
D = Path(__file__).resolve().parent / "data/study"
D.mkdir(parents=True, exist_ok=True)
if not (D / "design_borrow.json").exists(): shutil.copy(models.DATA / "design_borrow.json", D)
models.DATA = fit2.DATA = D
fit2.CACHE = D / "cache"
G, p = None, np.array(list(TRUE.values()))
for k in range(1, 21):                                     # same normals as nothing else: seeds 5000 + k; 200 periods dropped
    f = D / f"borrow_{k}.csv"
    if not f.exists():
        G = G or pickle.load(open("/tmp/grid_true.pkl", "rb"))
        z = simulate(*G, p, np.random.default_rng(5000 + k).standard_normal((350, 3)), 1.0)[200:]
        Y = 100 * np.log(np.column_stack([z[:, 0] / .95, z[:, 1], z[:, 2]]))
        np.savetxt(f, np.column_stack([Y, z[:, 4] == 0, np.random.default_rng([8, k]).standard_normal(Y.shape)]), delimiter=",", fmt="%.17g",
                   header="co,bo,yo,binding,z_co,z_bo,z_yo", comments="")
if __name__ == "__main__":
    fit2.main("borrow", sys.argv[1], sys.argv[2], "me1-1", *(sys.argv[3:4]))
