"""identification(order=2) and (order=3): Jacobians and ranks against Dynare 7.2 under Octave 8.4 (An and Schorfheide model of Dynare's
identification/as2007/as2007_order_1_2_3.mod), and pydyn's corrected branches against numerical derivatives."""
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.io import loadmat

import pydyn
from pydyn import perturbation_params_derivs as PD

DATA = Path(__file__).parent / "data" / "identification_order"


def dense(x):
    return np.asarray(x.todense() if sp.issparse(x) else x, float)


def run(tmp_path, case, text=None, **kw):
    f = tmp_path / f"{case}.mod"
    f.write_text(text or (DATA / f"{case}.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(f), nograph=True, **kw)
    m = loadmat(tmp_path / case / "identification" / f"{case}_identif.mat")
    M, S, R, Y, N = (m[k][0, 0] for k in ("ide_moments_point", "ide_spectrum_point", "ide_reducedform_point", "ide_dynamic_point", "ide_minimal_point"))
    out = {"dMOMENTS": dense(M["dMOMENTS"]), "dSPECTRUM_NO_MEAN": dense(S["dSPECTRUM_NO_MEAN"]),
           "ranks": np.array([float(np.ravel(q["rank"])[0]) for q in (M, S, R, Y, N)])}
    for n, x in (("dREDUCEDFORM", R["dREDUCEDFORM"]), ("dDYNAMIC", Y["dDYNAMIC"]), ("dMINIMAL", N["dMINIMAL"])):
        x = dense(x)
        out[n] = np.vstack([np.cos(np.arange(1, len(x) + 1)) @ x, (x * x).sum(0)])
    return out


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("case", ["id3", "id2k0", "id2m2", "id3ac"])
def test_against_octave(tmp_path, case, exact):
    f = np.load(DATA / "octave.npz")
    r = run(tmp_path, case, octave_exact=exact, replicate_dynare_bugs=exact)
    for k, v in r.items():
        ref = f[f"{case}_{k}"]
        assert v.shape == ref.shape, k
        if k == "ranks":
            assert np.array_equal(v, ref), (v, ref)
            continue
        scale = np.maximum(np.max(np.abs(ref), axis=0), 1e-300)
        assert np.max(np.abs(v - ref) / scale) < 2e-6, k


def test_corrected_branches_agree_with_numerical_derivatives(tmp_path, monkeypatch):
    """With the keys taken out of AS_DYNARE the analytic Jacobians at order 3 equal the numerical ones (analytic_derivation_mode=-1, which is right in
    Dynare too); with them the reduced form and the moments are off, as in Dynare."""
    text = (DATA / "id3.mod").read_text()
    num = run(tmp_path, "id3", text.replace("grid_nbr=10", "grid_nbr=10, analytic_derivation_mode=-1"))
    gap = {}
    for name, keys in (("dynare", PD.AS_DYNARE), ("corrected", set())):
        monkeypatch.setattr(PD, "AS_DYNARE", keys)
        r = run(tmp_path, "id3", text)
        gap[name] = {k: np.max(np.abs(r[k] - num[k]) / np.maximum(np.max(np.abs(num[k]), axis=0), 1e-6 * np.max(np.abs(num[k]))))
                     for k in ("dMOMENTS", "dSPECTRUM_NO_MEAN", "dREDUCEDFORM")}
    assert max(gap["corrected"].values()) < 1e-3, gap
    assert gap["dynare"]["dMOMENTS"] > 1e-2 and gap["dynare"]["dSPECTRUM_NO_MEAN"] > 1e-2 and gap["dynare"]["dREDUCEDFORM"] > gap["corrected"]["dREDUCEDFORM"]
