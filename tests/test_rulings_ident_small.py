"""The identification rulings of 25 December: one endogenous variable (ident-one-endogenous) and the two faults of the vnorm of the
Monte Carlo loop of identification/run.m (ident-prior-mc-one-row-stop, ident-prior-mc-one-row-norm)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).parent / "data" / "ident_small"

ONE = """var y; varexo e; parameters rho; rho=0.7;
model; y=rho*y(-1)+e; end;
shocks; var e; stderr 1; end;
varobs y;
identification(nodisplay);
"""
ESTIMATION = """var y; varexo e; parameters rho; rho=0.7;
model; y=rho*y(-1)+e; end;
shocks; var e; stderr 1; end;
estimated_params; rho, 0.5, 0.1, 0.9, beta_pdf, 0.5, 0.1; end;
varobs y;
verbatim;
y = 0.1*sin((1:60)');
save('dat.mat','y','-mat');
end;
estimation(datafile=dat, analytic_derivation, mode_compute=4, order=1, nograph, plot_priors=0);
"""
# one row of derivatives and one parameter: two variables, so that the first fault is not met
STOP = """var y x; varexo e; parameters rho; rho=0.7;
model; y=rho*y(-1)+e; x=0.5*y; end;
shocks; var e; stderr 1; end;
estimated_params; rho, 0.5, 0.1, 0.9, beta_pdf, 0.5, 0.1; stderr e, 1, inv_gamma_pdf, 1, 2; end;
varobs y;
identification(prior_mc=4,nodisplay);
"""


def run(folder, text, **kw):
    folder.mkdir(exist_ok=True)
    (folder / "one.mod").write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pydyn.dynare(str(folder / "one.mod"), nograph=True, **kw)
    return " ".join(str(w.message) for w in caught)


@pytest.mark.parametrize("text,bug", [(ONE, "ident-one-endogenous"), (ESTIMATION, "ident-one-endogenous"),
                                      (STOP, "ident-prior-mc-one-row-stop")], ids=["identification", "estimation", "prior_mc"])
@pytest.mark.parametrize("octave_exact", [True, False])
def test_dynare_stops_and_pydyn_runs(tmp_path, text, bug, octave_exact):
    assert bug in run(tmp_path / "default", text, octave_exact=octave_exact)
    message = "out of bound 0" if bug.endswith("stop") else r"horizontal dimensions mismatch \(2x1 vs 1x1\)"
    with pytest.raises(Exception, match=message):
        run(tmp_path / "dynare", text, octave_exact=octave_exact, replicate_dynare_bugs=True)


@pytest.mark.parametrize("octave_exact", [True, False])
@pytest.mark.parametrize("replicate", [True, False])
def test_norm_of_one_row(tmp_path, replicate, octave_exact):
    """rho and c enter as rho+c: one row in the dynamic and in the reduced-form derivatives.  Dynare (octave.mat) gives both parameters
    the norm of the row, sqrt(2) times the norm of each column; the moments have several rows and agree."""
    shutil.copy(DATA / "row.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "row.mod"), nograph=True, replicate_dynare_bugs=replicate, octave_exact=octave_exact)
    got = loadmat(tmp_path / "row" / "identification" / "row_identif.mat")
    want = loadmat(DATA / "octave.mat")
    for block, field in (("DYNAMIC", "si_dDYNAMICnorm"), ("REDUCEDFORM", "si_dREDUCEDFORMnorm"), ("MOMENTS", "si_dMOMENTSnorm")):
        factor = 1 / np.sqrt(2) if block != "MOMENTS" and not replicate else 1
        np.testing.assert_allclose(got["IDE_" + block][field][0, 0], factor * want["IDE_" + block][field][0, 0], rtol=1e-8)
