"""Port pilot, pydyn side: likelihoods at the truth on dataset 1 (ME 1%), pydyn's random draws written out for JDyn, and
timings.  port_py.py export | time MODEL METHOD [n] | seeds MODEL METHOD n | memory MODEL METHOD n"""
import resource
import sys
from pathlib import Path
from scipy.io import savemat
from fit2 import *

OUT = Path(os.environ.get("PORT_WORK", "/home/claude/obc/jwork"))
sys.path.insert(0, "/home/claude/obc/jdyn/test/obc/filters")


def make_refs_draws():
    """pf_draws and enkf_draws of JDyn's test/obc/filters/make_refs.py, without running its references."""
    src = Path("/home/claude/obc/jdyn/test/obc/filters/make_refs.py").read_text()
    a, b = src.index("def pf_draws"), src.index("# ----", src.index("def enkf_draws"))
    ns = dict(np=np, en=en)
    exec(src[a:b], ns)
    return ns["pf_draws"], ns["enkf_draws"]


def export():
    pf_draws, enkf_draws = make_refs_draws()
    for name in FILES:
        out = {}
        for m in "abecd":
            P = Problem(name, 1, m, "me1-1")
            x = to_x(P.names, P.truth)
            l = P(x)
            out[m] = dict(lik=l, ll=float(l.sum()))
            print(name, m, round(float(l.sum()), 6), flush=True)
            if m in "cde":
                th, R = P.split(x)
                tr, Q, rows, ys = problem(P.e, th)
                nx, ns, p = Q.shape[0], len(tr.h.ist), len(rows)
                nburn = 200 if P.e.obc_order == 2 else 1
                if m == "e":
                    ee.draws_for(P.e)
                    o = en.settings(dict(members=MEMBERS, seed=P.seed), "")
                    class E:
                        enkf_options = o
                    out["draws_e"] = enkf_draws(E, T, nx, p, ns, nx, nburn)
                else:
                    out["draws_" + m] = pf_draws(P.seed, PARTICLES, nx, T, 8.0, nx, ns, nburn)
        savemat(OUT / f"draws/{name}.mat", out, do_compression=False)


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024


def run(mode, name, m, n):
    n = int(n)
    t = time.time()
    P = Problem(name, 1, m, "me1-1")
    x = to_x(P.names, P.truth)
    l = P(x)
    first = time.time() - t
    if mode == "time":
        t = time.time()
        for i in range(n):
            P(x + 1e-6 * (i + 1))
        print(json.dumps(dict(commit="b0d228b", port="pydyn", model=name, method=m, first=first, warm=(time.time() - t) / n, n=n,
                              ll=float(l.sum()))), flush=True)
    elif mode == "seeds":
        v = []
        for s in range(n):
            P.seed = 1000 + s
            r = P(x)
            v.append(np.nan if r is None else float(r.sum()))
        print(json.dumps(dict(commit="b0d228b", port="pydyn", model=name, method=m, seeds=v)), flush=True)
    else:
        mem = []
        for i in range(n):
            P(x + 1e-6 * (i + 1))
            if (i + 1) % 20 == 0:
                mem.append(rss())
        print(json.dumps(dict(commit="b0d228b", port="pydyn", model=name, method=m, rss_mb=mem,
                              peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)), flush=True)


if __name__ == "__main__":
    export() if sys.argv[1] == "export" else run(*sys.argv[1:])
