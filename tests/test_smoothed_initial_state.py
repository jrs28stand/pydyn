"""``lik_init=4``: the smoothed state of period 0 (Dynare bug ``smoothed-initial-state-lik-init-4``), against the joint normal distribution
of states and data, and with replicate_dynare_bugs against Dynare 7.2 under Octave (tests/data/smoothed_initial_state/octave.npz: S, U, E,
A = Init_State, V0 and the fields la, l0, lu, lV0 of oo_.occbin.linear_smoother; data d1 complete, d2 with gaps, also in period 1)."""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

import pydyn
from pydyn import kalman

DATA = Path(__file__).parent / "data" / "smoothed_initial_state"
REF = np.load(DATA / "octave.npz")
BUG = "smoothed-initial-state-lik-init-4"
NAMES = "x q w z xb y".split()
# first letter of a case: m multivariate, u univariate, c correlated measurement errors, b filter_initial_state, h heteroskedastic, o OccBin;
# then lik_init, smoother_redux, data
OPTIONS = {"u": ",kalman_algo=2", "c": ",kalman_algo=2", "h": ",heteroskedastic_filter"}
CASES = sorted({k[:5] for k in REF.files if "_" in k})


def _run(tmp_path, case, **kw):
    kind, li, redux, d = case[0], case[1], case[2] == "1", case[3:]
    text = (DATA / "model.mod").read_text()
    text = text.replace("MARK_XB", "[name='c', relax='bnd']\nxb = x;\n[name='c', bind='bnd']\nxb = 100;" if kind == "o" else "xb = x;")
    text = text.replace("MARK_CON", "occbin_constraints;\nname 'bnd'; bind x > 100; relax x < 100;\nend;" if kind == "o" else "")
    text = text.replace("MARK_COV", "var y, z = 0.03;" if kind == "c" else "")
    text += {"b": "filter_initial_state; x(0)=1; q(0)=0.5; end;\n", "h": "heteroskedastic_shocks; var e; periods 1:3; scales 2; end;\n",
             "o": "occbin_setup;\n"}.get(kind, "")
    options = f",lik_init={li}" + (",smoother_redux" if redux else "") + OPTIONS.get(kind, "") + ("" if kind == "c" else ",smoothed_state_uncertainty")
    text += f"estimation(datafile={d},mode_compute=0,mh_replic=0,nograph,smoother{options}) {' '.join(NAMES)};\n"
    savemat(tmp_path / f"{d}.mat", {"y": REF[d][:, :1], "z": REF[d][:, 1:]})
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(tmp_path / "m.mod", quiet=True, **kw)
    return r, sum(BUG in str(x.message) for x in w)


def _fields(oo):
    def columns(field, names):
        return np.column_stack([np.ravel(oo[field][v]).astype(float) for v in names])
    s = oo["Smoother"]
    out = dict(S=columns("SmoothedVariables", NAMES), U=columns("UpdatedVariables", NAMES), E=columns("SmoothedShocks", "evu"),
               A=np.array([float(np.ravel(s["Init_State"][v])[0]) for v in NAMES]))
    if "Init_State_uncertainty" in s:
        out["V0"] = np.array(s["Init_State_uncertainty"], float)
    if "occbin" in oo:
        lin = oo["occbin"]["linear_smoother"]
        out.update({k: np.array(lin[f], float) for k, f in (("la", "alphahat"), ("l0", "alphahat0"), ("lu", "ahat"), ("lV0", "state_uncertainty0"))})
    return out


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_dynares_numbers(tmp_path, case, exact):
    r, n = _run(tmp_path, case, replicate_dynare_bugs=True, octave_exact=exact)
    got = _fields(r.oo_)
    for f, v in got.items():
        if f"{case}_{f}" in REF.files:
            np.testing.assert_allclose(v.squeeze(), REF[f"{case}_{f}"], atol=1e-11, err_msg=f)
    assert n == (case[1] == "4")


def _exact(G, R, Q, H, z, Y, a0, scale):
    """Mean and variance of the states of the periods 0 to T given the data."""
    n, k, T = len(G), len(Q), len(Y)
    Z = np.eye(n)[z]
    P = kalman.kalman_steady_state(G, R @ Q @ R.T, z, H)
    A, S = np.zeros((n * (T + 1), n + k * T)), np.zeros((n + k * T, n + k * T))      # the states in terms of the first and the shocks
    A[:n, :n], S[:n, :n] = np.eye(n), P - P @ Z.T @ np.linalg.solve(Z @ P @ Z.T + H, Z @ P)
    for t in range(T):
        e = slice(n + k * t, n + k * (t + 1))
        A[n * (t + 1):n * (t + 2)] = G @ A[n * t:n * (t + 1)]
        A[n * (t + 1):n * (t + 2), e] += R
        S[e, e] = Q * np.outer(scale[t], scale[t])
    y = Y.ravel()
    o = ~np.isnan(y)
    m, V, C = A[:, :n] @ a0, A @ S @ A.T, np.kron(np.eye(T + 1)[1:], Z)[o]
    K = V @ C.T @ np.linalg.inv(C @ V @ C.T + np.kron(np.eye(T), H)[np.ix_(o, o)])
    return (m + K @ (y[o] - C @ m)).reshape(T + 1, n), (V - K @ C @ V)[:n, :n]


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("case", [c for c in CASES if c[1] == "4"] + ["c41d2"])
def test_exact_distribution(tmp_path, case, exact):
    r, n = _run(tmp_path, case, octave_exact=exact)
    m, got = r.model, _fields(r.oo_)
    from pydyn.perturbation import first_order
    sol = first_order(m)
    names, pos = list(m.endo_names), [list(m.endo_names).index(v) for v in NAMES]
    Q = np.array(r.M_["Sigma_e"], float)
    H = np.array(r.M_["H"], float)
    a0 = np.zeros(len(names))
    if case[0] == "b":
        a0[names.index("x")], a0[names.index("q")] = 1, 0.5
    scale = np.ones((len(REF["d1"]), 3))
    if case[0] == "h":
        scale[:3, 0] = 2
    x, V0 = _exact(np.asarray(sol.G), np.asarray(sol.H), Q, H, np.array([names.index("y"), names.index("z")]), REF[case[3:]], a0, scale)
    kept = [i for i, v in enumerate(NAMES) if case[2] == "0" or v in "xqyz"]          # smoother_redux leaves the others at zero
    np.testing.assert_allclose(got["S"], x[1:, pos], atol=1e-10)
    np.testing.assert_allclose(got["A"][kept], x[0, pos][kept], atol=1e-10)
    if "V0" in got and not (case[0] == "o" and case[2] == "1"):
        np.testing.assert_allclose(got["V0"], V0, atol=1e-10)
    if case[0] == "o":                                    # the constraint never binds: the linear smoother is exact as well
        ov = np.ravel(np.array(r.oo_["dr"]["order_var"], int)) - 1
        l0, la = np.zeros(len(names)), np.zeros((len(names), len(REF["d1"])))
        l0[ov], la[ov] = got["l0"].ravel(), got["la"]
        np.testing.assert_allclose(l0[pos][kept], x[0, pos][kept], atol=1e-10)
        np.testing.assert_allclose(la[pos].T, x[1:, pos], atol=1e-10)
    assert n == 1


def test_no_warning_with_another_start(tmp_path):
    for li in "125":
        assert _run(tmp_path, f"m{li}0d1")[1] == 0
