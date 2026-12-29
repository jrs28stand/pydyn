"""hssmc, dsmh, dime and the estimated_params bounds (smc-estimated-params-bounds): Dynare truncates the posterior there (the bounds are
reset to the prior's support only ``if ~issmc``), pydyn by default does not."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "jfix2_smc"
OCTAVE = {"hssmc": 145.75493154491923, "dsmh": 145.74272177971747}      # oo_.MarginalDensity of Octave
BOUNDS = ("rho, 0.55, 0.45, 0.65,", "stderr e, 0.02, 0.019, 0.022,")     # of the .mod files
NONE = ("rho, 0.55, , ,", "stderr e, 0.02, , ,")


def run(tmp_path, name, replicate, bounds=True):
    for f in (f"{name}.mod", "d.m"):
        shutil.copy(DATA / f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    if not bounds:
        text = mod.read_text()
        for a, b in zip(BOUNDS, NONE):
            assert a in text
            text = text.replace(a, b)
        mod.write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(mod), replicate_dynare_bugs=replicate, quiet=True)
    return r, [x for x in w if "smc-estimated-params-bounds" in str(x.message)]


def density(r, name):
    return float(np.ravel(r.oo_["MarginalDensity"][name])[0])


@pytest.mark.parametrize("name", ["hssmc", "dsmh"])
def test_reproduced_is_dynare(tmp_path, name):
    r, w = run(tmp_path, name, True)
    assert density(r, name) == pytest.approx(OCTAVE[name], abs=1e-6)
    assert len(w) == 1


@pytest.mark.parametrize("name", ["hssmc", "dsmh"])
def test_corrected_is_the_run_without_bounds(tmp_path, name):
    r, w = run(tmp_path, name, False)
    free, w2 = run(tmp_path, name, False, bounds=False)
    assert density(r, name) == density(free, name)
    assert abs(density(r, name) - OCTAVE[name]) > 0.05
    assert len(w) == 1 and not w2                  # no bounds: the bug cannot change the run


def test_dime(tmp_path):
    text = (DATA / "dsmh.mod").read_text()
    a = text.index("posterior_sampling_method")
    text = text[:a] + "posterior_sampling_method='dime_mcmc', posterior_sampler_options=('nchain',10,'niter',60,'tune',30), nograph);\n"
    chains, warned = {}, {}
    for key, mod, rep in (("corrected", text, False), ("free", text, False), ("dynare", text, True)):
        d = tmp_path / key
        d.mkdir()
        shutil.copy(DATA / "d.m", d)
        if key == "free":
            for x, y in zip(BOUNDS, NONE):
                mod = mod.replace(x, y)
        (d / "m.mod").write_text(mod)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pydyn.dynare(str(d / "m.mod"), replicate_dynare_bugs=rep, quiet=True)
        from scipy.io import loadmat
        chains[key] = loadmat(next(d.rglob("chains.mat")))["chains"]
        warned[key] = sum("smc-estimated-params-bounds" in str(x.message) for x in w)
    np.testing.assert_array_equal(chains["corrected"], chains["free"])
    draws = chains["dynare"].reshape(-1, 2)
    assert np.all((draws >= [0.019, 0.45]) & (draws <= [0.022, 0.65])) or np.all((draws >= [0.45, 0.019]) & (draws <= [0.65, 0.022]))
    assert warned == {"corrected": 1, "free": 0, "dynare": 1}
