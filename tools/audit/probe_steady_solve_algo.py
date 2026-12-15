"""Methods audit probe: which routine pydyn.dynare() runs for steady(solve_algo=k) on a small nonlinear model.

Usage: python tools/audit/probe_steady_solve_algo.py WORKDIR   (writes the .mod file there)"""
import sys, warnings
from pathlib import Path
import pydyn
from pydyn import steady as S

work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
calls = []
for name in ("_solve_from", "dynare_solve", "_singular_default"):
    orig = getattr(S, name)
    def wrap(*a, _o=orig, _n=name, **k):
        calls.append(_n if _n != "dynare_solve" else f"dynare_solve(algo={a[5] if len(a) > 5 else k.get('solve_algo')})")
        return _o(*a, **k)
    setattr(S, name, wrap)
MOD = """var c k;
varexo e;
parameters a b d;
a = 0.33; b = 0.99; d = 0.025;
model;
1/c = b/c(+1)*(a*exp(e)*k^(a-1) + 1 - d);
c + k = exp(e)*k(-1)^a + (1-d)*k(-1);
end;
initval; c = 1; k = 10; end;
steady(solve_algo=%d);
"""
for algo in [int(a) for a in sys.argv[2:]] or [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14]:
    calls.clear()
    f = work / f"ssa{algo}.mod"
    f.write_text(MOD % algo)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            pydyn.dynare(str(f))
            res = "ok"
        except Exception as exc:
            res = f"{type(exc).__name__}: {str(exc)[:120]}"
    ws = sorted({str(x.message)[:110] for x in w if "solve_algo" in str(x.message) or "steady" in str(x.message)})
    print(f"solve_algo={algo}: {res}; calls={sorted(set(calls))}; warnings={ws}")
