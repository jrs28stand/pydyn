"""Dynare's Fortran MEX files keep the memory of their tensors after every call (noted bug ``korder-fortran-memory-leak``); the copies that
``korder/build.sh`` compiles free it: the resident memory stays level."""
import math
import os

import numpy as np
import pytest

from pydyn import dynare_bugs, korder

STATM = "/proc/self/statm"
pytestmark = [pytest.mark.skipif(not korder.have_mex(), reason="k-order library with Dynare's Fortran MEX files not built"),
              pytest.mark.skipif(not os.path.exists(STATM), reason="needs /proc")]


def resident():
    with open(STATM) as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def calls():
    rng = np.random.default_rng(2)
    ns, npr, nb, nf, q, order = 2, 4, 3, 3, 3, 3
    m, n = ns + npr + nb + nf, npr + nb
    nv, count = n + q, [float(k) for k in (ns, npr, nb, nf, q)]
    f = lambda *s: 0.05 * rng.normal(size=s)                                    # noqa: E731
    ys, y0, e, X, E = f(m), f(m), f(q, 5), f(n, 6), f(q, 6)
    folded = {f"g_{d}": f(m, math.comb(nv + d - 1, d)) for d in range(order + 1)}
    unfolded = {f"g_{d}": f(m, nv ** d) for d in range(order + 1)}
    pruned = {"pruning": {f"g_{d}": f(m, (nv + 1) ** d) for d in range(1, order + 1)}}
    M = dict(zip(("nstatic", "npred", "nboth", "nfwrd", "exo_nbr"), count))
    dr = {"order_var": np.arange(1.0, m + 1), "ys": ys, "restrict_var_list": np.arange(1.0, m + 1)}
    g = [f(m, k) for k in (n, q, n * n, q * q, n * q, 1, n ** 3, q ** 3, n * n * q, n * q * q, n, q, 1)]
    yield "k_order_simul", 1, 3.0, *count, y0, e, ys, folded, False
    yield "k_order_simul", 1, 3.0, *count, y0, e, ys, pruned, True
    yield "k_order_mean", 2, 3.0, *count, 1.0, 0.0, y0, e, ys, folded
    yield "folded_to_unfolded_dr", 1, folded, M, {"order": 3.0}
    for threads in (1.0, 2.0):
        yield ("local_state_space_iteration_k", 1, X, E, dr, M, {"order": 3.0, "threads": {"local_state_space_iteration_k": threads}},
               unfolded)
        yield "local_state_space_iteration_3", 1, X, E, *g, threads, False
        yield "local_state_space_iteration_3", 2, f(3 * n, 6), E, *g, threads, True


@pytest.mark.parametrize("args", list(calls()), ids=lambda a: a[0])
def test_resident_memory_stays_level(args):
    pruned = args[0] == "k_order_simul" and args[-1]                  # loses 0.5 kB per call in Dynare, the others 27 to 210 kB
    warm, n, limit = (4000, 3000, 200) if pruned else (100, 1000, 1000)
    for _ in range(warm):
        korder.mex_call(*args)
    for _ in range(3):                               # a leak grows in every round; the heap of a long test session grows now and then
        start = resident()
        for _ in range(n):
            korder.mex_call(*args)
        grown = (resident() - start) / n
        if grown < limit:
            break
    assert grown < limit, f"{args[0]}: {grown:.0f} bytes per call; is libpydyn_korder.so older than korder/build.sh?"


def test_registered_as_noted():
    assert dynare_bugs.BUGS["korder-fortran-memory-leak"].noted
