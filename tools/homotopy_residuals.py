# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Residual proof for the perfect-foresight homotopy files of Dynare's test suite.

    python tools/homotopy_residuals.py [--ref /home/claude/accept_ref] [--ours /home/claude/sweep_bk] [--tests /home/claude/dl/src72/tests]

For homotopy_linearization_condpaths, homotopy_marglinearization_condpaths and pfwee_homotopy_linearization_condpaths (and any
other file named on the command line) it evaluates the model's perfect-foresight residuals (``compute_maxerror.m``: the dynamic
equations at ``endo_simul(:, t-1:t+1)`` and ``exo_simul(t, :)``, t = 1..size-2) on the paths stored in Dynare's result (``--ref``)
and in pydyn's (``--ours``):

* ``final``: ``oo_.endo_simul``/``oo_.exo_simul``, what the file's comparison looks at. With a linearization fallback this is
  *not* a solution of the model by construction: ``endobase + (sim1 - endobase)/share`` (or the marginal extrapolation), whose
  residual is ``oo_.deterministic_simulation.error``;
* ``sim1``: the last completed homotopy simulation (``oo_.deterministic_simulation.sim1``), a solution of the model for
  ``share`` of the shock: the residual of the nonlinear solver's own stop.

It also reports the relative differences between the two programs and the condition number of the stacked Jacobian at Dynare's
``sim1`` (with the controlled paths as extra unknowns), which gives the change of the solution that rounding of the equations alone can cause: the response of the solution to rounding-level noise in the equations (``J^-1 eps |J||y|``, relative to ``|y|``).
"""
import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pydyn  # noqa: E402

FILES = ["homotopy_linearization_condpaths", "homotopy_marglinearization_condpaths", "pfwee_homotopy_linearization_condpaths"]
GROUP = "deterministic_simulations"


def _s(v):
    v = np.asarray(v)
    while v.dtype == object and v.size == 1:
        v = v.reshape(-1)[0]
    return v


def load(path):
    oo = loadmat(path, struct_as_record=True)["oo_"][0, 0]
    ds = oo["deterministic_simulation"][0, 0]
    out = {"final": dict(endo=np.asarray(oo["endo_simul"], float), exo=np.asarray(oo["exo_simul"], float).reshape(-1, 1),
                         ss=np.asarray(oo["steady_state"], float).ravel(), error=float(np.asarray(ds["error"]).ravel()[0]),
                         share=float(np.asarray(ds["homotopy_completion_share"]).ravel()[0]))}
    if "sim1" in ds.dtype.names:
        s = ds["sim1"]
        s = s if s.ndim == 0 else s[0, 0]
        out["sim1"] = dict(endo=np.asarray(s["endo_simul"][0, 0] if s["endo_simul"].dtype == object else s["endo_simul"], float),
                           exo=np.asarray(s["exo_simul"][0, 0] if s["exo_simul"].dtype == object else s["exo_simul"], float).reshape(-1, 1),
                           ss=np.asarray(s["steady_state"][0, 0] if s["steady_state"].dtype == object else s["steady_state"], float).ravel(),
                           exo_ss=np.asarray(s["exo_steady_state"][0, 0] if s["exo_steady_state"].dtype == object else s["exo_steady_state"],
                                             float).ravel())
    return out


def max_residual(model, endo, exo, ss):
    """compute_maxerror.m: the largest absolute residual of the dynamic equations over the periods 1..size-2."""
    n = model.n_endo
    T = endo.shape[1] - 2
    r = np.empty((n, T))
    for t in range(1, T + 1):
        y = np.concatenate([endo[:, t - 1], endo[:, t], endo[:, t + 1]])
        r[:, t - 1] = model.dynamic_resid(y, exo[t], model.params, ss)
    return float(np.max(np.abs(r))), r


def stacked_cond(model, endo, exo, ss, first_period=1, controls=((8, 2, 0), (9, 2, 0))):
    """2-norm condition number of the Jacobian of the stacked problem the solver faced: unknowns the endogenous variables of
    every period and, for each of the ``controls`` ``(period, endogenous index, exogenous index)`` (the files' ``exogenize
    LoggedProductivity; endogenize LoggedProductivityInnovation; periods 8:9``), that period's shock; equations the model
    plus ``y[index] = value`` at the control. ``first_period`` is the period of the first simulated column (7 for the
    information period 7 of the expectation-error files)."""
    n = model.n_endo
    T = endo.shape[1] - 2
    cs = [(p - (first_period - 1), i, j) for p, i, j in controls if 1 <= p - (first_period - 1) <= T]
    N = n * T + len(cs)
    J = np.zeros((N, N))
    for t in range(1, T + 1):
        y = np.concatenate([endo[:, t - 1], endo[:, t], endo[:, t + 1]])
        jac = model.dynamic_jac(y, exo[t], model.params, ss)
        rows = slice((t - 1) * n, t * n)
        for k in range(3):
            c = t + k - 1
            if 1 <= c <= T:
                J[rows, (c - 1) * n:c * n] = jac[:, k * n:(k + 1) * n]
    for q, (t, i, j) in enumerate(cs):
        y = np.concatenate([endo[:, t - 1], endo[:, t], endo[:, t + 1]])
        jac = model.dynamic_jac(y, exo[t], model.params, ss)
        J[(t - 1) * n:t * n, n * T + q] = jac[:, 3 * n + j]
        J[n * T + q, (t - 1) * n + i] = 1.0
    z = np.concatenate([endo[:, 1:T + 1].T.ravel(), [exo[t, j] for t, i, j in cs]])
    noise = np.finfo(float).eps * (np.abs(J) @ np.abs(z))          # rounding noise of each equation: eps * |J| |z|
    dz = np.linalg.solve(J, noise)
    fwd = float(np.max(np.abs(dz[:n * T])) / np.max(np.abs(z[:n * T])))
    sv = np.linalg.svd(J, compute_uv=False)
    Js = J / np.maximum(np.max(np.abs(J), axis=1), 1e-300)[:, None]          # rows scaled to unit largest entry
    sv2 = np.linalg.svd(Js, compute_uv=False)
    return float(sv[0] / sv[-1]), float(sv2[0] / sv2[-1]), fwd


def closed_form_steady_state(model, x):
    """The three files' model (Consumption, Capital, LoggedProductivity; beta, alpha, delta, rho) has a closed-form steady state
    for the shock ``x``: LP = x/(1-rho), K = (alpha e^LP / (1/beta - 1 + delta))^(1/(1-alpha)), C = e^LP K^alpha - delta K."""
    P = dict(zip(model.param_names, model.params))
    LP = x / (1 - P["rho"])
    K = (P["alpha"] * np.exp(LP) / (1 / P["beta"] - 1 + P["delta"])) ** (1 / (1 - P["alpha"]))
    C = np.exp(LP) * K ** P["alpha"] - P["delta"] * K
    return np.array([C, K, LP])


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def run(name, ref_dir, our_dir, tests_dir):
    ref = load(Path(ref_dir) / GROUP / f"{name}.mat")
    ours = load(Path(our_dir) / GROUP / f"{name}.mat")
    d = Path(tempfile.mkdtemp(prefix="homotopy_res_"))
    src = Path(tests_dir) / GROUP
    for f in src.glob("*.inc"):
        (d / f.name).write_text(f.read_text())
    (d / f"{name}.mod").write_text((src / f"{name}.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pydyn.Model(pydyn.run_preprocessor(d / f"{name}.mod"))
    out = {}
    with np.errstate(all="ignore"):
        for which in ("final", "sim1"):
            for tag, res in (("dynare", ref), ("pydyn", ours)):
                if which not in res:
                    continue
                m, _ = max_residual(model, res[which]["endo"], res[which]["exo"], res[which]["ss"])
                scale = float(np.max(np.abs(res[which]["endo"])))
                out[f"{which}_{tag}_max_residual"] = m
                out[f"{which}_{tag}_scale"] = scale
            if which in ref and which in ours:
                out[f"{which}_rel_diff_endo"] = rel(ours[which]["endo"], ref[which]["endo"])
        if "sim1" in ref:
            # the terminal steady state of sim1 (share of the shock): static residual, and the distance to the closed form
            for tag, res in (("dynare", ref), ("pydyn", ours)):
                ss, x = res["sim1"]["ss"], res["sim1"]["exo_ss"]
                out[f"sim1_ss_{tag}_static_residual"] = float(np.max(np.abs(model.static_resid(ss, x, model.params))))
                out[f"sim1_ss_{tag}_rel_error_vs_closed_form"] = float(np.max(np.abs(ss / closed_form_steady_state(model, x[0]) - 1)))
            out["sim1_ss_rel_diff_between_programs"] = float(np.max(np.abs(ours["sim1"]["ss"] / ref["sim1"]["ss"] - 1)))
        out["reported_error_dynare"], out["reported_error_pydyn"] = ref["final"]["error"], ours["final"]["error"]
        if "sim1" in ref:
            first = ref["final"]["endo"].shape[1] - ref["sim1"]["endo"].shape[1] + 1       # 7 for learnt_in = 7
            out["sim1_cond_dynare"], out["sim1_cond_row_scaled_dynare"], out["sim1_rounding_noise_forward_rel"] = stacked_cond(model, ref["sim1"]["endo"], ref["sim1"]["exo"], ref["sim1"]["ss"], first_period=first)

    return out



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/home/claude/accept_ref")
    ap.add_argument("--ours", default="/home/claude/sweep_bk")
    ap.add_argument("--tests", default="/home/claude/dl/src72/tests")
    ap.add_argument("files", nargs="*", default=FILES)
    a = ap.parse_args()
    res = {f: run(f, a.ref, a.ours, a.tests) for f in a.files}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
