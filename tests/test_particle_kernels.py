"""The compiled steps of the nonlinear filters (pydyn/_ckernels/particle.c) against the Python code they replace: bit for bit."""
import warnings

import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import nonlinear_filters as nf
from pydyn import octave_rng, reflapack

pytestmark = pytest.mark.skipif(ck.lib() is None, reason="no C compiler: compiled kernels unavailable")
MODES = [False] + ([True] if reflapack.available() else [])


def same(a, b):
    """Equal bits, any NaN counting as equal to any NaN."""
    if a is None or b is None or isinstance(a, str):
        return a is b or a == b
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind not in "fc":
        return np.array_equal(a, b)
    nan = np.isnan(a)
    return np.array_equal(nan, np.isnan(b)) and a[~nan].tobytes() == b[~nan].tobytes()


def result(f):
    """What ``f`` returns, or its error."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            return f()
        except Exception as exc:  # noqa: BLE001
            return type(exc).__name__, str(exc)


def python(f, octave=False):
    """``result(f)`` without the compiled steps.  In Octave mode the transition keeps the loops of the MEX file, one particle after the
    other (``pydyn_lssi2``), which define its order of operations."""
    keep = ck._lib, {k: getattr(ck, k) for k in OFF}, ck._lib.pydyn_lssi2_vec
    try:
        if octave:
            for k in OFF:
                setattr(ck, k, lambda *a, **kw: None)
            ck._lib.pydyn_lssi2_vec = ck._lib.pydyn_lssi2
        else:
            ck._lib = None
        return result(f)
    finally:
        ck._lib = keep[0]
        for k, v in keep[1].items():
            setattr(ck, k, v)
        ck._lib.pydyn_lssi2_vec = keep[2]


#: compiled functions with a Python definition in both modes
OFF = ("particle_step", "pf_weigh", "kitagawa", "libm_array", "trtrs_stack", "gm_quad", "qr_factor", "joint_update", "gaussian_step", "gs_moments")


@pytest.fixture(autouse=True)
def former_order(monkeypatch):
    """The kernels that are equal up to rounding only (tests/test_particle_blocks.py) off."""
    monkeypatch.setenv("PYDYN_REGROUP", "0")


@pytest.fixture(params=MODES, ids=lambda o: "octave" if o else "default")
def octave(request):
    old = reflapack.exact()
    reflapack.set_exact(request.param)
    yield request.param
    reflapack.set_exact(old)


def model(rng, m, n, q, p, order=None, scale=0.05):
    lay = lambda x: np.asarray(x, order=order or "CF"[int(rng.integers(2))])                    # noqa: E731
    f = lambda *s: lay(scale * rng.normal(size=s))                                              # noqa: E731
    ss, g2 = rng.normal(size=m), 0.01 * rng.normal(size=m)
    mf0, mf1 = (np.sort(rng.choice(m, k, replace=False)) for k in (n, p))
    A, B = rng.normal(size=(p, p)), rng.normal(size=(q, q))
    H = A @ A.T * 0.05 + 0.2 * np.eye(p) if rng.random() < 0.5 else 0.3 * np.eye(p)
    Q = B @ B.T * 0.02 + 0.1 * np.eye(q) if rng.random() < 0.5 else 0.1 * np.eye(q)
    return nf.ReducedForm(ghx=lay(0.4 * rng.normal(size=(m, n))), ghu=lay(rng.normal(size=(m, q))), ghxx=f(m, n * n), ghuu=f(m, q * q),
                          ghxu=f(m, n * q), ghs2=g2, steadystate=ss, constant=ss + 0.5 * g2, state_variables_steady_state=ss[mf0], mf0=mf0,
                          mf1=mf1, Q=Q, H=H, StateVectorMean=(ss + 0.5 * g2)[mf0], StateVectorVariance=0.05 * np.eye(n))


def dims(rng, big=7):
    n, q = int(rng.integers(1, big)), int(rng.integers(1, 5))
    m = int(rng.integers(n, n + 5))
    return m, n, q, int(rng.integers(1, min(m, 9) + 1))


def spoil(rng, x):
    if x.size and rng.random() < 0.3:
        x[tuple(int(rng.integers(k)) for k in x.shape)] = [np.nan, np.inf, -np.inf, 0.0, 1e200][int(rng.integers(5))]
    return x


def test_transition(octave):
    rng = np.random.default_rng(1)
    for _ in range(700):
        m, n, q, _p = dims(rng, 10)
        N = int(rng.choice([1, 2, 3, 7, 15, 16, 17, 40, 130, 500]))
        rf = model(rng, m, n, q, 1)
        lay = lambda *s: np.asarray(spoil(rng, rng.normal(size=s)), order="CF"[int(rng.integers(2))])     # noqa: E731
        y, e, y1 = lay(n, N), lay(q, N), lay(n, N)
        if rng.random() < 0.1:                               # a view: every second column
            y = np.repeat(y, 2, axis=1)[:, ::2]
        pr = rng.random() < 0.5
        f = lambda: nf.local_state_space_iteration_2(y, e, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu, rf.ghxu,       # noqa: E731
                                                     *((y1, rf.steadystate) if pr else ()))
        a, b = result(f), python(f, octave)
        a, b = (a, b) if pr else ((a,), (b,))
        assert all(isinstance(x, np.ndarray) for x in a + b)
        for x, z in zip(a, b):
            assert same(x, z), (m, n, q, N, pr)
            assert N == 1 or m == 1 or x.flags.c_contiguous == z.flags.c_contiguous


def test_transition_is_compiled_in_the_default_mode():
    """(the tests above would pass if the compiled code were never used)"""
    rng = np.random.default_rng(2)
    rf = model(rng, 5, 3, 2, 2)
    for o in "CF":
        y, e = rng.normal(size=(3, 50)), rng.normal(size=(2, 50))
        assert ck.lssi2_np(np.asarray(y, order=o), e, rf.ghx, rf.ghu, rf.constant, rf.ghxx, rf.ghuu, rf.ghxu) is not None


def test_sequential_importance_filter(octave):
    rng = np.random.default_rng(3)
    used = 0
    for trial in range(250):
        m, n, q, p = dims(rng)
        rf = model(rng, m, n, q, p)
        Y = rf.steadystate[rf.mf1][:, None] + 0.4 * rng.normal(size=(p, int(rng.integers(1, 9))))
        if trial % 4 == 0:
            Y[rng.random(Y.shape) < 0.3] = np.nan
        if trial % 11 == 0:
            Y[0, -1] = [np.inf, 1e200, 1e5][trial % 3]
        o = nf.ParticleOptions(number_of_particles=int(rng.choice([1, 2, 3, 20, 150])), pruning=bool(rng.integers(2)),
                               resampling=str(rng.choice(["systematic", "systematic", "generic", "none"])),
                               resampling_method=str(rng.choice(["kitagawa"] * 4 + ["stratified", "smooth"])),
                               replicate_bugs=bool(rng.integers(2)))
        seed = int(rng.integers(1000))
        stream = [octave_rng.OctaveRandomStream, octave_rng.NumpyRandomStream][trial % 2]
        f = lambda: nf.sequential_importance_particle_filter(rf, Y, 1, o, stream(seed))        # noqa: E731
        a, b = result(f), python(f, octave)
        assert same(a[0], b[0]) and same(a[1], b[1]), (trial, a, b)
        Qc = nf._lower_chol(rf.Q, "Q")
        used += ck.particle_step(rf, o.number_of_particles, Qc, octave, o.pruning) is not None
    assert used > 100


def test_errors_and_weights(octave):
    rng = np.random.default_rng(4)
    used = 0
    for trial in range(600):
        p, N = int(rng.integers(1, 12)), int(rng.choice([1, 2, 5, 40, 333]))
        m = p + 2
        y = np.asarray(spoil(rng, rng.normal(size=(m, N))), order="CF"[trial % 2])
        A = rng.normal(size=(p, p))
        H = [np.eye(p) * 0.3, A @ A.T + 0.1 * np.eye(p), A, np.zeros((p, p)), np.triu(A), np.full((p, p), np.nan)][int(rng.choice([0, 1, 1, 2, 3, 4, 5]))]
        H = np.asarray(H, order="CF"[int(rng.integers(2))])
        Yt, mf1, cst = rng.normal(size=p), rng.permutation(m)[:p], float(rng.normal())
        out = result(lambda: ck.pf_weigh(y, Yt, mf1, H, cst, octave, np.empty(2 * p * N)))
        if out is None:
            continue
        used += 1
        PE = Yt[:, None] - y[mf1, :]
        if octave:
            lnw = result(lambda: -0.5 * (cst + np.cumsum(PE * reflapack.mldivide(H, PE), axis=0)[-1]))
        else:
            lnw = result(lambda: -0.5 * (cst + np.sum(PE * nf._solve(H, PE), axis=0)))
        assert same(out[0], lnw) and out[1] == np.max(lnw), (p, N)
        if octave:
            w = rng.random(N)
            with np.errstate(all="ignore"):
                wt = w * python(lambda: reflapack.exp(lnw - out[1]), True)
                s, x = ck.pf_weights(w, *out)
                assert s == np.cumsum(wt)[-1] and same(x, wt / s)
    assert used > 200


def test_kitagawa_resampling():
    rng = np.random.default_rng(5)
    used = 0
    for _ in range(1500):
        N = int(rng.choice([1, 2, 3, 10, 200]))
        w = rng.random(N) ** int(rng.integers(1, 30))
        if rng.random() < 0.3:
            w[rng.random(N) < 0.5] = 0.0
        w = w / w.sum() if w.sum() and rng.random() < 0.8 else w
        w = spoil(rng, w)
        if rng.random() < 0.1:
            w[int(rng.integers(N))] *= -1
        u = float(rng.choice([rng.random(), 0.0, 1 - 2.0 ** -53, np.nan], p=[0.9, 0.04, 0.04, 0.02]))
        X = rng.normal(size=(N, 3))
        for part in (None, X):
            f = lambda: nf.traditional_resampling(part, w, np.array([[u]]))                    # noqa: E731
            a, b = result(f), python(f)
            assert same(a, b) if not isinstance(b, tuple) else a == b
        idx = ck.kitagawa(w, u)
        if idx is not None:
            used += 1
            for o in "CF":
                y = np.asarray(rng.normal(size=(5, N)), order=o)
                rows = rng.permutation(5)[:int(rng.integers(1, 6))]
                g = ck.pf_gather(y, rows, idx)
                assert same(g, y[rows, :][:, idx]) and g.flags.f_contiguous
    assert used > 800


def test_generator_words():
    """The words from the compiled generator, the numbers made of them and the state after any of them, with the compiled code on and off."""
    rng, bg = np.random.default_rng(6), np.random.MT19937(3)
    for _ in range(200):
        k, n, st = int(rng.integers(0, 2000)), int(rng.integers(1, 2000)), bg.state["state"]
        if k:
            bg.random_raw(k)
        first = bg.state["state"]
        words, state = ck.mt_words(st, k, n)
        assert np.array_equal(words, np.atleast_1d(bg.random_raw(n)))
        assert np.array_equal(state["key"], first["key"]) and state["pos"] == first["pos"]
    a, b = octave_rng.MTStream(5), octave_rng.MTStream(5)
    a._BLOCK = b._BLOCK = 700
    for t in range(1500):
        k, f = int(rng.integers(1, 900)), ("normals", "uniforms")[t % 2]
        x = python(lambda: getattr(a, f)(k)) if t % 3 == 0 else getattr(a, f)(k)
        assert same(x, python(lambda: getattr(b, f)(k)))
        assert np.array_equal(a.get_state(), python(b.get_state))


FILTERS = [("apf", {}), ("apf", {"pruning": True}), ("cpf", {}), ("cpf", {"cpf_weights": "murrayjonesparslow"}),
           ("cpf", {"proposal_approximation": "montecarlo"}), ("cpf", {"proposal_approximation": "cubature"}), ("gf", {}),
           ("gf", {"proposal_approximation": "cubature", "distribution_approximation": "cubature"}),
           ("gf", {"proposal_approximation": "montecarlo", "distribution_approximation": "montecarlo"}), ("gmf", {}),
           ("gmf", {"proposal_approximation": "cubature", "distribution_approximation": "cubature"}), ("nlkf", {}),
           ("nlkf", {"proposal_approximation": "cubature"}), ("nlkf", {"unscented_alpha": 0.3}), ("gf", {"unscented_alpha": 0.3})]


@pytest.mark.parametrize("name, kw", FILTERS, ids=lambda x: x if isinstance(x, str) else "-".join(map(str, x.values())))
def test_other_filters(octave, name, kw):
    rng = np.random.default_rng(7)
    good = used = 0
    for trial in range(60 if name in ("gf", "gmf", "nlkf") else 16):
        m, n, q, p = dims(rng, 9 if name in ("gf", "gmf", "nlkf") else 5)
        rf = model(rng, m, n, q, min(p, 3) if trial % 3 else p)
        p = len(rf.mf1)
        if name in ("gf", "gmf"):
            rf.H = 0.3 * np.eye(p)
        Y = rf.steadystate[rf.mf1][:, None] + 0.4 * rng.normal(size=(p, 5))
        if trial % 4 == 0:
            Y[rng.random(Y.shape) < 0.3] = np.nan
        o = nf.ParticleOptions(number_of_particles=int(rng.choice([1, 10, 60])), resampling=str(rng.choice(["systematic", "generic"])),
                               replicate_bugs=bool(trial % 2), **kw)
        f = lambda: nf.FILTERS[name](rf, Y, 1, o, octave_rng.OctaveRandomStream(trial))        # noqa: E731
        a, b = result(f), python(f, octave)
        assert same(a[0], b[0]) and same(a[1], b[1]), (trial, a, b)
        good += not isinstance(a[0], str)
        used += any(ck._gaussian_kept[1].values()) and ck._gaussian_kept[0][0] is rf.ghx
    assert good and (used > 10 or octave or name not in ("gf", "gmf"))


def test_triangular_solves_and_square_roots():
    rng = np.random.default_rng(8)
    used = [0, 0, 0]
    from pydyn import nonlinear_filters_corrected as nlc
    from scipy import linalg
    for _ in range(800):
        n, K, N = int(rng.integers(1, 22)), int(rng.choice([1, 2, 5, 30])), int(rng.choice([1, 2, 7, 60]))
        S = np.tril(rng.normal(size=(K, n, n))) + 2 * np.eye(n)
        if rng.random() < 0.1:
            S[int(rng.integers(K)), 0, 0] = 0.0
        S = spoil(rng, S)
        if rng.random() < 0.5:                               # pages with contiguous columns
            S = np.ascontiguousarray(S.transpose(0, 2, 1)).transpose(0, 2, 1)
        E = spoil(rng, rng.normal(size=(K, n)))
        a = ck.trtrs_stack(S, E)
        b = result(lambda: np.stack([linalg.solve_triangular(S[i], E[i], lower=True, check_finite=False) for i in range(K)]))
        if a is not None:
            used[0] += 1
            assert same(a, b)
        else:
            assert isinstance(b, tuple)
        P = np.asarray(np.moveaxis(S, 0, 2), order="CF"[int(rng.integers(2))])
        if rng.random() < 0.3:
            P = P.transpose(1, 0, 2)
        mu, X = rng.normal(size=(n, K)), np.asarray(spoil(rng, rng.normal(size=(n, N))), order="CF"[int(rng.integers(2))])
        used[1] += result(lambda: ck.gm_quad(mu, P, X)) is not None
        f = lambda: nf._gm_likelihood(mu, P, X)                                                 # noqa: E731
        a, b = result(f), python(f)
        assert same(a, b) if not isinstance(b, tuple) else a == b
        for lower in (True, False):
            L = np.asarray(S[0] if lower else S[0].T, order="CF"[int(rng.integers(2))])
            for B in (X, E[0]):
                a = result(lambda: nf.solve_triangular(L, B, lower))
                b = result(lambda: linalg.solve_triangular(L, B, lower=lower, check_finite=False))
                assert same(a, b) if not isinstance(b, tuple) else a == b
        A = np.asarray(spoil(rng, rng.normal(size=(int(rng.integers(1, 90)), int(rng.integers(1, 70))))), order="CF"[int(rng.integers(2))])
        used[2] += ck.qr_factor(A) is not None
        a, b = result(lambda: nlc._triangular_factor(A)), python(lambda: nlc._triangular_factor(A))
        assert same(a, b), A.shape
    assert min(used) > 300, used
