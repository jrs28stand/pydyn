"""Methods audit probe: run a small model's statement with an extra option and report errors, warnings and whether
oo_ (selected fields) changes compared with the run without the option.

Usage: python tools/audit/probe_option_effect.py WORKDIR STATEMENT_TEMPLATE OPTION [OPTION ...]
The template is one of the names in TEMPLATES; each OPTION is inserted in the statement's option list ("" = baseline)."""
import sys, warnings
from pathlib import Path
import numpy as np
import pydyn

MODEL = """var y pi r a;
varexo ea er;
parameters beta kappa phi rho;
beta = 0.99; kappa = 0.1; phi = 1.5; rho = 0.9;
model(linear);
y = y(+1) - (r - pi(+1)) + a;
pi = beta*pi(+1) + kappa*y;
r = phi*pi + er;
a = rho*a(-1) + ea;
end;
shocks; var ea; stderr 0.01; var er; stderr 0.01; end;
steady;
"""
TEMPLATES = {
    "stoch_simul": "stoch_simul(order=1, irf=5, periods=0, nograph{opt}) y pi;\n",
    "stoch_simul2": "stoch_simul(order=2, irf=5, periods=0, nograph{opt}) y pi;\n",
    "stoch_simul_sim": "stoch_simul(order=1, irf=0, periods=200, nograph{opt}) y pi;\n",
}
FIELDS = ("dr", "var", "autocorr", "gamma_y", "irfs", "endo_simul", "variance_decomposition")


def flat(x, out, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            flat(v, out, f"{pre}.{k}")
    else:
        try:
            a = np.asarray(x, float)
            out[pre] = a
        except Exception:
            pass


work = Path(sys.argv[1]); work.mkdir(parents=True, exist_ok=True)
tmpl = TEMPLATES[sys.argv[2]]
base = None
for i, opt in enumerate(sys.argv[3:]):
    f = work / f"p{i}.mod"
    f.write_text(MODEL + tmpl.format(opt=(", " + opt) if opt else ""))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = pydyn.dynare(str(f))
            acc = {}
            for k in FIELDS:
                if k in r.oo_:
                    flat(r.oo_[k], acc, k)
            res = "ok"
        except Exception as exc:
            acc, res = None, f"{type(exc).__name__}: {str(exc)[:160]}"
    ws = sorted({str(x.message)[:140] for x in w if "DeprecationWarning" not in x.category.__name__})
    if not opt:
        base = acc
        print(f"[baseline] {res}; warnings={ws}")
        continue
    diff = "n/a"
    if acc is not None and base is not None:
        keys = set(acc) & set(base)
        d = max((float(np.nanmax(np.abs(acc[k] - base[k]))) for k in keys if acc[k].shape == base[k].shape and acc[k].size), default=0.0)
        diff = f"max|diff| vs baseline over {len(keys)} fields = {d:.3g}"
    print(f"[{opt}] {res}; {diff}; warnings={ws}")
