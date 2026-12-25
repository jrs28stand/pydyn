"""Small models with heterogeneous agents for tests/test_heterogeneity.py, and the script that made the reference from Dynare 7.2:

    python tests/heterogeneity_cases.py MOD_FOLDER             writes the .mod files (run them in Dynare/Octave: oo_ in <case>.mat, the
                                                               printed text in <case>.log)
    python tests/heterogeneity_cases.py MOD_FOLDER MAT_FOLDER  collects tests/data/heterogeneity/octave.npz from those files

The model is Krusell and Smith's on a grid of 3 x 30 points (ks_small.mat: Dynare's ks.mat, thinned out), and the two-asset model of
Dynare's hank_2a.mod on a small grid (two.mod, two.mat)."""
import shutil
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "heterogeneity"

TOP = """heterogeneity_dimension households;
var(heterogeneity=households) c a{va};
varexo(heterogeneity=households) e;
var Y r w K {av};
varexo Z{ax};
parameters L alpha beta delta eis Z_ss;
model(heterogeneity=households);
{euler}
    (1+{r})*a(-1)+w*e-c-a;{envelope}
end;
model;
    [name='production']
    (Z_ss+Z) * K(-1)^alpha * L^(1 - alpha) - Y;
    alpha * (Z_ss+Z) * (K(-1) / L)^(alpha - 1) - delta - r{req};
    (1 - alpha) * (Z_ss+Z) * (K(-1) / L)^alpha - w;
    [name='capital_market_clearing']
    K - SUM(a);
{aeq}
end;
shocks;
{sh}
end;
load 'ks_small.mat';
verbatim;
ssv = steady_state;
{fix}
end;
param_names = fieldnames(ssv.params);
for i=1:numel(param_names)
    set_param_value(param_names{{i}}, ssv.params.(param_names{{i}}));
end
{post}
"""
LOAD = "heterogeneity_load_steady_state(variable=ssv,tolf=10);\n"
SOLVE = LOAD + "heterogeneity_solve(truncation_horizon=40);\n"


def loaded(av="", ax="", r="r", req="", aeq="", sh="var Z; stderr 0.01;", fix="", post=SOLVE + "heterogeneity_simulate(irf=20);"):
    """The model with the marginal value Va as a variable; its steady state is loaded."""
    return TOP.format(va=" Va", av=av, ax=ax, r=r, req=req, aeq=aeq, sh=sh, fix=fix, post=post, euler="    c^(-1/eis)-beta*Va(+1)=0 ⟂ a>=0;",
                      envelope=f"\n    Va = (1+{r})*c^(-1/eis);")


def computed(options="", fix="", bound="a>=0", post="heterogeneity_solve(truncation_horizon=40);\nheterogeneity_simulate(irf=20);"):
    """The model without Va; its steady state is computed."""
    return TOP.format(va="", av="", ax="", r="r", req="", aeq="", sh="var Z; stderr 0.01;", fix=fix, envelope="",
                      euler=f"    c^(-1/eis)-beta*(1+r(+1))*c(+1)^(-1/eis)=0 ⟂ {bound};",
                      post=f"heterogeneity_compute_steady_state(variable=ssv{',' * bool(options)}{options});\n{post}")


FREE = "ssv=rmfield(ssv,'free_parameters');\n"
GRID = "ssv.d.grids.a=linspace(0,sqrt(ssv.pol.grids.a(end)),77).^2; ssv.d.grids.a(end)=ssv.pol.grids.a(end);"
LEAD = dict(av="X", aeq="    X = Y(+1);", fix="ssv.agg.X=ssv.agg.Y;")

CASES = {
    # what is loaded, solved and simulated
    "plain": loaded(),
    "news_given": loaded(sh="var Z; periods 1 2 5; values 0.01 0.02 0.01;", post=SOLVE + "heterogeneity_simulate;"),
    "news_lead": loaded(**LEAD, sh="var Z; periods 1 2 5; values 0.01 0.02 0.01;", post=SOLVE + "heterogeneity_simulate;"),
    "news_one": loaded(**LEAD, sh="var Z; periods 1; values 0.01;", post=SOLVE + "heterogeneity_simulate;"),
    "correlated": loaded(ax=" D", req=" + D", sh="var Z; stderr 0.01; var D; stderr 0.002; corr Z, D = 0.5;",
                         post=SOLVE + "set_dynare_seed(3);\nheterogeneity_simulate(irf=20,irf_shocks=(Z),periods=30);"),
    "relative": loaded(ax=" D", req=" + D", sh="var Z; stderr 0.01; var D; stderr 0.002; corr Z, D = 0.5;",
                       post=SOLVE + "heterogeneity_simulate(irf=8,relative_irf,irf_plot_threshold=1e-3,periods=5) Y K;"),
    "lag_direct": loaded(r="r(-1)"),
    "lag_aux": loaded(av="rl", r="rl", aeq="    rl = r(-1);", fix="ssv.agg.rl=ssv.agg.r;"),
    "missing_value": loaded(post="set_param_value('Z_ss',NaN);\nheterogeneity_load_steady_state(variable=ssv);"),
    "steady_operator": loaded(av="X", aeq="    X = Y-STEADY_STATE(Y);", fix="ssv.agg.X=0;"),
    "row_grid": loaded(fix="ssv.d.grids=struct('other',1);"),
    "several_dates": loaded(av="X", aeq="    X = 0.3*Y(+1)+0.5*Y+0.2*Y(-1)+X(-2)*0;", fix="ssv.agg.X=ssv.agg.Y;"),
    "tolerance": loaded(post="heterogeneity_load_steady_state(variable=ssv);"),
    # the steady state computed, every option that changes numbers
    "calibrate": computed("calibration_tolf=1e-4,time_iteration_verbosity=0"),
    "all_options": computed("time_iteration_learning_rate=0.7,time_iteration_tol=1e-6,time_iteration_early_stopping=1,forward_check_every=7,"
                        "forward_verbosity=2,forward_tol=1e-9,calibration_target_equations=['capital_market_clearing'],calibration_tolf=1e-3",
                        "ssv.free_parameters.beta.upper_bound=0.983;"),
    "solver": computed("time_iteration_solver_tolf=1e-6,time_iteration_solver_tolx=1e-5,time_iteration_solver_factor=0.5,"
                       "time_iteration_verbosity=0,calibration_tolf=10", FREE + "ssv.params.eis=0.7;"),
    "elasticity": computed("calibration_tolf=100", FREE + "ssv.params.eis=0.7; ssv.pol.values.c=0.3+0*ssv.pol.values.c; "
                           "ssv.pol.values.a=0.9*ssv.pol.values.a;"),
    "two_bounds": computed("calibration_tolf=10,time_iteration_verbosity=0", FREE + GRID, "0<=a<=30"),
    "upper_bound": computed("calibration_tolf=1000,time_iteration_verbosity=0,time_iteration_early_stopping=0,time_iteration_max_iter=30",
                            FREE + GRID, "a<=30"),
    "target_number": computed("calibration_target_equations=[4],calibration_verbosity=1,time_iteration_verbosity=0,calibration_tolf=1e-2", GRID),
    "unconverged": computed("time_iteration_max_iter=5,time_iteration_verbosity=2,calibration_verbosity=1,calibration_tolf=10",
                            post=""),
    "few_steps": computed("time_iteration_solver_max_iter=3,calibration_tolf=10,time_iteration_verbosity=0",
                          FREE + "ssv.pol.values.c=0.3+0*ssv.pol.values.c;"),
    "stop_on_error": computed("time_iteration_solver_max_iter=3,calibration_tolf=10,time_iteration_solver_stop_on_error",
                              FREE + "ssv.pol.values.c=0.3+0*ssv.pol.values.c;"),
    "calibration_iterations": computed("calibration_max_iter=1,calibration_tolf=1e-6"),
    "forward_iterations": computed("forward_max_iter=50,calibration_tolf=10,time_iteration_verbosity=0", FREE),
    "tight": computed("calibration_tolf=1e-9,time_iteration_verbosity=0,calibration_max_iter=6"),
    # two assets: two.mod loaded; and its steady state computed from there, a few steps
    "two_assets": (DATA / "two.mod").read_text(),
    "two_assets_computed": (DATA / "two.mod").read_text().split("heterogeneity_load_steady_state")[0].replace(
        "load 'two.mat';", "load 'two.mat';\nssv=steady_state;") + "heterogeneity_compute_steady_state(variable=ssv,calibration_tolf=100,"
        "time_iteration_max_iter=6,time_iteration_early_stopping=0,time_iteration_verbosity=2);\n",
}


def write(name, folder):
    """Write the case and its data into the folder; returns the .mod file."""
    folder = Path(folder)
    for f in DATA.glob("*.mat"):
        shutil.copy(f, folder)
    mod = folder / f"{name}.mod"
    mod.write_text(CASES[name])
    return mod


def flat(v, path=""):
    """{path: array} of a nested result: all numbers up to 120 per array, 120 spread ones (and the count) beyond."""
    import scipy.sparse as sp
    from pydyn.matlab import Cell, SparseMatrix, Struct
    out = {}
    if isinstance(v, np.ndarray) and v.dtype == object and v.size == 1 and hasattr(v.flat[0], "_fieldnames"):
        v = v.flat[0]
    if hasattr(v, "_fieldnames"):
        v = {k: getattr(v, k) for k in v._fieldnames}
    if isinstance(v, SparseMatrix):
        v = v.value
    if isinstance(v, (dict, Struct)):
        for k in v:
            out |= flat(v[k], f"{path}.{k}" if path else k)
    elif isinstance(v, Cell) or (isinstance(v, np.ndarray) and v.dtype == object):
        for i, x in enumerate(v.items if isinstance(v, Cell) else v.ravel(order="F")):
            out |= flat(x, f"{path}{{{i + 1}}}")
    elif sp.issparse(v):
        v = sp.csc_matrix(v)
        v.sort_indices()
        out |= flat(np.asarray(v.indices, float), path + "/rows") | flat(v.data, path + "/values")
    elif isinstance(v, (np.ndarray, float, int, np.number, np.bool_)) and np.asarray(v).dtype.kind != "U":
        x = np.asarray(v, float).ravel(order="F")
        if x.size > 120:
            x = np.r_[x[np.linspace(0, x.size - 1, 120).astype(int)], x.size]
        out[path] = x
    return out


def printed(text):
    """The part of the printed text that heterogeneous agents add, without warnings, call stacks and trailing blanks."""
    import re
    t = [x.rstrip() for x in text.splitlines()]
    t = [x for x in t if not re.match(r"warning|error: called|\s+[\w>]+ at line|octave:|Note:|.*computing time", x)]
    a = [i for i, x in enumerate(t) if re.match(r"STEADY|\s*===|heterogeneity_", x)]
    b = [i for i, x in enumerate(t) if re.match(r"ERR_ID|ELAPSED", x)] or [len(t)]
    return "\n".join(t[a[0]:b[0]]).strip() if a and a[0] < b[0] else ""


def main(argv):
    import scipy.io as sio
    if len(argv) == 1:
        for name in CASES:
            write(name, argv[0])
        return
    store = {}
    for name in CASES:
        m = sio.loadmat(Path(argv[1]) / f"{name}.mat", struct_as_record=False)
        x, oo = (m["X__"].flat[0] if m["X__"].size else None), m["oo_"].flat[0]
        store[f"{name}|error"] = str(x.err_msg.flat[0]) if "err_msg" in (getattr(x, "_fieldnames", None) or []) else ""
        store[f"{name}|text"] = printed((Path(argv[1]) / f"{name}.log").read_text())
        if hasattr(oo, "heterogeneity"):
            for k, v in flat(oo.heterogeneity).items():
                store[f"{name}|{k}"] = v
    np.savez_compressed(DATA / "octave.npz", **store)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main(sys.argv[1:])
