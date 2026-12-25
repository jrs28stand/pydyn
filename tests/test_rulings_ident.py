"""The identification rulings of 24 December: each order-3 bug reproduced alone moves exactly its own Jacobian away from the numerical one
(analytic_derivation_mode=-1, which is right in Dynare too), and identification(prior_mc) with one observed variable."""
import warnings

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import identification, perturbation_params_derivs, pruned_octave
from test_identification_order import DATA, run

JACOBIANS = ("dMOMENTS", "dSPECTRUM_NO_MEAN", "dREDUCEDFORM", "dDYNAMIC")
#: bug -> the Jacobians it makes wrong
ALONE = {"ident-ghuss-derivative-permutation": ("dMOMENTS", "dSPECTRUM_NO_MEAN", "dREDUCEDFORM"),
         "ident-fourth-moments-last-shock": ("dMOMENTS",),
         "ident-autocovariance-derivative-lag": ("dMOMENTS",),
         "ident-spectrum-shock-parameters": ("dSPECTRUM_NO_MEAN",),
         "ident-dynamic-rank-third-derivatives": ("dDYNAMIC",)}


@pytest.fixture(scope="module")
def numerical(tmp_path_factory):
    text = (DATA / "id3.mod").read_text().replace("grid_nbr=10", "grid_nbr=10, analytic_derivation_mode=-1")
    return run(tmp_path_factory.mktemp("numerical"), "id3", text)


@pytest.mark.parametrize("bug", ALONE)
def test_one_bug_alone(tmp_path, monkeypatch, numerical, bug):
    for module in (identification, pruned_octave, perturbation_params_derivs):
        monkeypatch.setattr(module, "dynare_bug", lambda ident, replicate, model=None: ident == bug)
    r = run(tmp_path, "id3")
    for k in JACOBIANS:
        scale = np.maximum(np.max(np.abs(numerical[k]), axis=0), 1e-6 * np.max(np.abs(numerical[k])))
        gap = np.max(np.abs(r[k] - numerical[k]) / scale)
        assert (gap > 1e-4) if k in ALONE[bug] else (gap < 1e-5), (k, gap)


MC = """var y r; varexo ea er; parameters a b c; a=.8; b=.5; c=.3;
model; y=a*y(-1)-b*r+ea; r=c*r(-1)+er; end;
shocks; var ea; stderr .5; var er; stderr .2; end;
estimated_params; a,beta_pdf,.7,.1; b,normal_pdf,.5,.2; c,beta_pdf,.4,.1; end;
varobs y;
identification(advanced=1,prior_mc=30,nodisplay);
"""


def monte_carlo(tmp_path, name, text, replicate):
    (tmp_path / name).mkdir()
    (tmp_path / name / "one.mod").write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / name / "one.mod"), nograph=True, replicate_dynare_bugs=replicate)
    return loadmat(tmp_path / name / "one" / "identification" / "one_identif_1.mat"), [str(w.message) for w in caught]


def test_prior_mc_with_one_observed_variable(tmp_path):
    """The first analysis needs ar = 2; Dynare computes the draws with ar = 1 and stops. pydyn's draws equal those of a run that asks for
    ar = 2 from the start, which Dynare runs too."""
    with pytest.raises(Exception, match=r"MOMENTS\(4\): out of bound 3"):
        monte_carlo(tmp_path, "dynare", MC, True)
    corrected, messages = monte_carlo(tmp_path, "corrected", MC, False)
    assert any("prior_mc" in s for s in messages)
    asked, _ = monte_carlo(tmp_path, "ar2", MC.replace("advanced=1", "advanced=1,ar=2"), True)
    assert np.allclose(corrected["STO_si_dMOMENTS"], asked["STO_si_dMOMENTS"], rtol=1e-10, atol=1e-12)
