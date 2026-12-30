"""``identification`` (order 1, prior_mc=1, advanced=0) against Dynare 7.2 under Octave 8.4.

reference/ident/<name>_identif.mat is the file Dynare writes into <name>/identification/.  pydyn must write the same
variables.  Fields that are rounding noise of exactly singular problems are not compared: ``cond`` of rank-deficient
matrices, the multicorrelations ``Mco``/``Pco`` of collinear columns, the arbitrary null-space basis ``V`` and the
null-space based ``indno`` of the Hessian."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "ident"
CASES = ["BrockMirman", "fl1", "cgg_criteria_differ", "as2007_QT", "forward_looking_varobs_x", "au5", "au6", "kim2",
         "fs2000_corr_pt",
         "as2007_kron_m1", "as2007_kron_p1", "as2007_negF", "ident_unit_root"]
# (file name stem) -> paths whose values depend on a basis chosen arbitrarily by an SVD of a rank-deficient problem
BASIS_PATHS = {"fs2000_corr_pt": ("ide_minimal_point.dMINIMAL", "ide_minimal_point.norm_dMINIMAL")}
# kim2: the Hessian is singular to 1e-17 and Octave's A\\B then returns an LU solution of rounding noise
SINGULAR_PATHS = {"kim2": ("si_dMOMENTSnorm", "si_dREDUCEDFORMnorm", "si_dDYNAMICnorm")}
# as2007_kronflags: the Hessian restricted to the identified parameters has condition number 5e20 and rank 13 of 21, so the
# strength measures (si_*norm) and the weak-identification flags (jweak, with the zero singular values of dSPECTRUM at 1e-12
# against a threshold of 2e-11) are rounding noise; every Jacobian, AHess and the moments agree to 1e-8
# (analytic_derivation_mode -1: finite differences with the same step as Dynare; 1: the Kronecker formulas)
_KRON = ("si_dMOMENTSnorm", "si_dREDUCEDFORMnorm", "si_dDYNAMICnorm", "jweak", "jweak_pair", "indno")
SINGULAR_PATHS["as2007_kron_m1"] = _KRON
SINGULAR_PATHS["as2007_kron_p1"] = _KRON
# as2007_negF: 10 observables for 3 shocks, the univariate Kalman filter meets a negative prediction error variance, Dynare's
# dsge_likelihood fails and analysis.m uses the simulated moment uncertainty (the random draws are replayed); the
# singular simulated information matrix makes the exact-zero test ``find(diag_chh)`` pick 2 more reduced-form rows
SINGULAR_PATHS["as2007_negF"] = _KRON + ("ind_dREDUCEDFORM", "norm_dREDUCEDFORM", "si_dREDUCEDFORM", "REDUCEDFORM")
# kim2/au5/au6: tolerances of the Monte Carlo and univariate-filter paths; as2007_kron_*: normalised quantities (tilda_dSPECTRUM,
# strength of the moments) divide by small diagonal elements of matrices whose entries carry finite-difference rounding (1e-11)
TOL = {"kim2": 1e-7, "au5": 1e-7, "au6": 1e-7, "as2007_kron_m1": 1e-5, "as2007_kron_p1": 1e-5, "as2007_negF": 1e-5}
NOISE = {"cond", "Mco", "Pco", "V"}
NOISE_PATH = {"ide_hess_point.indno"}


def _cmp(a, b, path, bad, tol, skip=()):
    if hasattr(a, "_fieldnames"):
        assert set(a._fieldnames) == set(b._fieldnames), (path, a._fieldnames, b._fieldnames)
        for k in a._fieldnames:
            _cmp(getattr(a, k), getattr(b, k), f"{path}.{k}", bad, tol, skip)
        return
    if path.rsplit(".", 1)[-1] in NOISE or path in NOISE_PATH or path in skip or path.rsplit(".", 1)[-1] in skip:
        return
    a = a.toarray() if hasattr(a, "toarray") else a
    b = b.toarray() if hasattr(b, "toarray") else b
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == object:
        assert a.shape == b.shape, path
        for i, (x, y) in enumerate(zip(a.ravel(order="F"), b.ravel(order="F"))):
            _cmp(x, y, f"{path}{{{i}}}", bad, tol, skip)
        return
    if a.dtype.kind in "US":
        return
    a, b = a.astype(float), b.astype(float)
    if a.shape != b.shape and a.size == b.size and 1 in a.shape and 1 in b.shape:
        b = b.reshape(a.shape)
    if a.shape != b.shape:
        bad.append(f"{path}: shape {a.shape} vs {b.shape}")
        return
    nan = np.isnan(a)
    if np.any(nan != np.isnan(b)):
        bad.append(f"{path}: NaN pattern")
        return
    a, b = np.where(nan, 0, a), np.where(nan, 0, b)
    scale = max(1.0, np.max(np.abs(a)) if a.size else 1.0)
    if a.size and np.max(np.abs(a - b)) > tol * scale:
        bad.append(f"{path}: maxdiff {np.max(np.abs(a - b)):.3g} (scale {scale:.3g})")


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


@pytest.mark.parametrize("case", ["fl1", "forward_looking_varobs_x"])
def test_spectrum_rank_without_the_rounding_of_the_sum(case, tmp_path):
    """One observed variable that is white noise: one parameter is identified (by hand: only the variance of x matters).  Dynare sums
    5001 frequencies and counts the rounding of the sum, so that it says 3 (ident-spectrum-rank-rounding)."""
    for f in list(REF.glob("*.inc")) + list(REF.glob("*_QT.mat")):
        shutil.copy(f, tmp_path / f.name)
    shutil.copy(REF / f"{case}.mod", tmp_path / f"{case}.mod")
    ranks = {}
    for bugs in (False, True):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pydyn.dynare(tmp_path / f"{case}.mod", replicate_dynare_bugs=bugs)
        assert any("ident-spectrum-rank-rounding" in str(x.message) for x in w)
        m = loadmat(tmp_path / case / "identification" / f"{case}_identif.mat", struct_as_record=False)
        ranks[bugs] = [int(np.ravel(m[k][0, 0].rank)[0]) for k in ("ide_spectrum_point", "ide_moments_point") if np.size(m[k])
                       and hasattr(m[k][0, 0], "rank")]
    assert ranks[False][0] == 1 and ranks[True][0] == 3, ranks


@pytest.mark.parametrize("case", CASES)
def test_against_octave(case, tmp_path):
    for f in list(REF.glob("*.inc")) + list(REF.glob("*_QT.mat")):
        shutil.copy(f, tmp_path / f.name)
    shutil.copy(REF / f"{case}.mod", tmp_path / f"{case}.mod")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / f"{case}.mod", replicate_dynare_bugs=True)
    out = tmp_path / case / "identification"
    skip = BASIS_PATHS.get(case, ()) + SINGULAR_PATHS.get(case, ())
    stems = [f"{case}_identif"] + [p.stem for p in sorted(REF.glob(f"{case}_identif_*.mat"))]
    for stem in stems:
        ref = loadmat(REF / f"{stem}.mat", struct_as_record=False)
        got = loadmat(out / f"{stem}.mat", struct_as_record=False)
        bad = []
        for k in ref:
            if k.startswith("__") or k == "store_options_ident":
                continue
            assert k in got, f"{stem}: {k} missing"
            if k.startswith("STO_"):
                a, b = _dense(ref[k]), _dense(got[k])
                assert a.shape == b.shape, (stem, k, a.shape, b.shape)
                if a.dtype != object:
                    assert np.max(np.abs(a - b)) <= 1e-7 * max(1.0, np.max(np.abs(a))), (stem, k)
                continue
            _cmp(ref[k][0, 0], got[k][0, 0], k, bad, TOL.get(case, 1e-8), skip)
        assert not bad, f"{stem}: " + "; ".join(bad)
    # the label file holds the point variables (Dynare writes it before the Monte Carlo ones are appended)
    labelled = [p for p in out.glob(f"{case}_*_identif.mat")]
    assert labelled
    if case == "fs2000_corr_pt":
        # a non-minimal system: dMINIMAL is only defined up to an orthogonal change of the basis of the uncontrollable
        # states; the singular values of its parameter block do not depend on it
        r = loadmat(REF / f"{stems[0]}.mat", struct_as_record=False)["ide_minimal_point"][0, 0].dMINIMAL
        g = loadmat(out / f"{stems[0]}.mat", struct_as_record=False)["ide_minimal_point"][0, 0].dMINIMAL
        npar = 4
        assert np.allclose(np.linalg.svd(r[:, :npar], compute_uv=False), np.linalg.svd(g[:, :npar], compute_uv=False),
                           rtol=1e-8, atol=1e-10)


REFUSE = [
    ("identification(no_identification_strength,order=4);", "order"),
    ("identification(no_identification_strength,prior_mc=5,checks_via_subsets=1);", "checks_via_subsets"),
]


@pytest.mark.parametrize("stmt,word", REFUSE)
def test_refusals(stmt, word, tmp_path):
    lines = (REF / "as2007_QT.mod").read_text().split("\n")
    text = "\n".join(lines[: next(i for i, ln in enumerate(lines) if ln.startswith("identification("))])
    (tmp_path / "r.mod").write_text(text + "\n" + stmt + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception) as e:
            pydyn.dynare(tmp_path / "r.mod")
    assert word in str(e.value)


# the settings run.m leaves in force, against Dynare 7.2 under Octave 8.4: the asymptotic Hessian of dsge_likelihood.m.  The
# numbers are the diagonal of ide_hess_point.AHess of this model with data drawn as Dynare draws them.
_SETTINGS_MOD = """var x pinf rr a; varexo e u v; parameters bet kap sig phi rho rhoa;
bet=0.99; kap=0.1; sig=1.5; phi=1.5; rho=0.6; rhoa=0.8;
model;
x=x(+1)-(1/sig)*(rr-pinf(+1))+a;
pinf=bet*pinf(+1)+kap*x+u;
rr=rho*rr(-1)+(1-rho)*phi*pinf+v;
a=rhoa*a(-1)+e;
end;
shocks; var e; stderr 0.5; var u; stderr 0.3; var v; stderr 0.2; end;
estimated_params; stderr e, inv_gamma_pdf, 0.5, 2; stderr u, inv_gamma_pdf, 0.3, 2; kap, gamma_pdf, 0.12, 0.05;
phi, normal_pdf, 1.6, 0.2; rho, beta_pdf, 0.5, 0.1; rhoa, beta_pdf, 0.7, 0.1; end;
varobs x pinf rr;
"""


def _settings_run(tmp_path, pre="", opts="", name="s", mod=None, replicate_dynare_bugs=False):
    d = tmp_path / name
    d.mkdir()
    (d / "m.mod").write_text((mod or _SETTINGS_MOD) + pre + f"\nidentification(no_identification_spectrum,no_identification_minimal{opts});\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(d / "m.mod", nograph=True, quiet=True, replicate_dynare_bugs=replicate_dynare_bugs)
    h = loadmat(d / "m" / "identification" / "m_identif.mat", squeeze_me=True, struct_as_record=False)["ide_hess_point"]
    return res, h


@pytest.mark.parametrize("pre, opts", [
    ("options_.presample=100;", ""), ("", ",lik_init=2"), ("", ",lik_init=4"), ("", ",kalman_algo=2"),
    ("options_.kalman_algo=2;", ""), ("filter_initial_state; rr(0)=1; end;", "")])
def test_hessian_takes_the_settings_in_force(pre, opts, tmp_path):
    """Each changes the Hessian (identical to Dynare's to 1e-11 where compared under Octave); before, none did."""
    base = _settings_run(tmp_path, name="base")[1].AHess
    got = _settings_run(tmp_path, pre, opts)[1].AHess
    assert np.max(np.abs(got - base)) > 1e-6 * np.max(np.abs(base))


@pytest.mark.parametrize("opts", [",lik_init=3", ",diffuse_filter"])
def test_no_analytic_hessian_with_the_diffuse_filter(opts, tmp_path):
    assert _settings_run(tmp_path, "", opts)[1].flag_score == 0          # Dynare: the simulated moment uncertainty


@pytest.mark.parametrize("pre, opts, message", [
    ("", ",heteroskedastic_filter", "analytic_derivation isn't available for heteroskedastic_filter"),
    ("", ",prior_trunc=0.4", "outside parameter bounds"),
    ("", ",order=2", "second derivatives of the model are all zero")])
def test_identification_stops_as_dynare(pre, opts, message, tmp_path):
    with pytest.raises(pydyn.results.ResultsError, match=message):
        _settings_run(tmp_path, pre, opts)


# identification with lik_init=1 of _SETTINGS_MOD (Dynare 7.2 under Octave), and what 7.2 gives with lik_init=5
_STRENGTH_1 = [10.081709, 22.095305, 8.000117, 25.819035, 26.364954, 19.882373]
_STRENGTH_5 = [10.073735, 22.056678, 7.983226, 25.784034, 26.333849, 19.823922]


def test_lik_init_5_of_a_stationary_model_is_lik_init_1(tmp_path):
    base = _settings_run(tmp_path, name="base")[1]
    got = _settings_run(tmp_path, "", ",lik_init=5", name="five")[1]
    dyn = _settings_run(tmp_path, "", ",lik_init=5", name="dynare", replicate_dynare_bugs=True)[1]
    np.testing.assert_allclose(base.ide_strength_dMOMENTS, _STRENGTH_1, rtol=1e-6)
    np.testing.assert_allclose(got.AHess, base.AHess, rtol=1e-12)
    np.testing.assert_allclose(dyn.ide_strength_dMOMENTS, _STRENGTH_5, rtol=1e-6)


def test_lik_init_5_with_a_unit_root_differentiates_the_stationary_block(tmp_path, monkeypatch):
    """The derivative handed to the filter against a central difference of the initial covariance in kap."""
    from pydyn import identification as I
    seen, original = [], I.asymptotic_hessian

    def spy(*args, **kw):
        seen.append((np.array(args[8]), np.array(kw["dPstar"])))          # Pstar and its derivatives
        return original(*args, **kw)

    monkeypatch.setattr(I, "asymptotic_hessian", spy)
    mod = _SETTINGS_MOD.replace("var x pinf rr a;", "var x pinf rr a z;").replace("a=rhoa*a(-1)+e;", "a=rhoa*a(-1)+e;\nz=z(-1)+kap*x;")
    h = 1e-6
    for name, kap in (("point", 0.12), ("up", 0.12 + h), ("down", 0.12 - h)):
        _settings_run(tmp_path, "", ",lik_init=5", name=name, mod=mod.replace("0.12, 0.05", f"{kap!r}, 0.05"))
    (P, dP), up, down = seen[0], seen[1][0], seen[2][0]
    assert np.count_nonzero(np.diag(P) == 10) == 1                        # Harvey's factor for the random walk, constant
    np.testing.assert_allclose(dP[:, :, 2], (up - down) / (2 * h), atol=1e-6)        # the third parameter is kap
    assert np.abs(dP[:, :, 2]).max() > 1


@pytest.mark.parametrize("replicate", [False, True])
@pytest.mark.parametrize("option, message", [
    ("diffuse_filter", "WARNING IDENTIFICATION: Previously the diffuse_filter option was used"),
    ("fast_kalman_filter", "options_.fast_kalman_filter, left by an estimation or an options_ line, is ignored"),
    ("heteroskedastic_filter", "options_.heteroskedastic_filter, left by an estimation or an options_ line, is ignored")])
def test_leftover_filter_options_are_ignored_and_said_once(option, message, replicate, tmp_path):
    # two statements, to see that it is said once (each simulates its own sample, hence the same file without the setting)
    first = "identification(no_identification_spectrum,no_identification_minimal);"
    base = _settings_run(tmp_path, first, name="base", replicate_dynare_bugs=replicate)[1]
    res, got = _settings_run(tmp_path, f"options_.{option}=1;\n{first}", replicate_dynare_bugs=replicate)
    np.testing.assert_array_equal(got.AHess, base.AHess)
    assert sum(message in w for w in res.warnings) == 1, res.warnings


def test_prior_mc_without_normalisation_equals_single_draws(tmp_path, monkeypatch):
    """Dynare 7.2 stops in the first draw; each draw here is what an analysis of that point alone gives."""
    from pydyn import identification as I
    seen, original = [], I.Identification.analysis

    def spy(self, theta, init=True):
        r = original(self, theta, init=init)
        if not init:
            seen.append((self, np.array(theta), r))
        return r

    monkeypatch.setattr(I.Identification, "analysis", spy)
    (tmp_path / "m.mod").write_text(_SETTINGS_MOD + "identification(prior_mc=3,normalize_jacobians=0);\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / "m.mod", nograph=True, quiet=True)
    assert len(seen) == 3
    for self, theta, draw in seen:
        alone = original(self, theta, init=True)
        for name in ("dynamic", "reducedform", "moments", "spectrum", "minimal"):
            a, b = draw[f"ide_{name}"], alone[f"ide_{name}"]
            keys = [k for k in a if k.startswith(("d", "ind", "cond", "ino", "Mco", "jweak")) and k in b]
            assert keys, name
            for k in keys:
                np.testing.assert_allclose(np.asarray(a[k], float), np.asarray(b[k], float), rtol=1e-8, atol=1e-10, err_msg=k)


def test_prior_range_with_an_unbounded_prior_stops_and_names_it(tmp_path):
    with pytest.raises(pydyn.results.ResultsError, match="not finite for stderr e, stderr u, kap, phi .*drop prior_range"):
        _settings_run(tmp_path, "", ",prior_mc=3,prior_range=1")
    mod = _SETTINGS_MOD
    for a, b in (("0.5, 2;", "0.5, 2, 0, 3;"), ("0.3, 2;", "0.3, 2, 0, 3;"), ("0.12, 0.05;", "0.12, 0.05, 0, 1;"),
                 ("1.6, 0.2;", "1.6, 0.2, 1.05, 3;")):
        mod = mod.replace(a, b)
    _settings_run(tmp_path, "", ",prior_mc=3,prior_range=1", name="bounded", mod=mod)


def test_unused_identification_options_are_said(tmp_path):
    res = _settings_run(tmp_path, "", ",max_dim_cova_group=1,no_identification_moments,diffuse_kalman_tol=1e-3")[0]
    text = "\n".join(res.warnings)
    for part in ("max_dim_cova_group: no effect here (read only with advanced=1)", "diffuse_kalman_tol: no effect here",
                 "no_identification_moments: no effect here"):
        assert "identification: " + part in text, res.warnings


def test_measurement_errors_without_estimated_params_are_said(tmp_path):
    """run.m prints that it ignores them."""
    text = _SETTINGS_MOD.split("estimated_params;")[0] + "shocks; var x; stderr 0.1; end;\nvarobs x pinf rr;\n"
    (tmp_path / "m.mod").write_text(text + "identification(no_identification_spectrum,no_identification_minimal);\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(tmp_path / "m.mod", nograph=True, quiet=True)
    assert any("does not support measurement errors" in w for w in res.warnings), res.warnings
