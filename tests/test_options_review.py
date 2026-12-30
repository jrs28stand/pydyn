"""Options formerly refused (docs/OPTIONS_REFUSED.md, class A).  The numbers in data/options_review/octave.json are Dynare 7.2's
under Octave 8.4 for the .mod files of the same folders."""
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "options_review"
REF = json.loads((DATA / "octave.json").read_text())


def run(tmp_path, case, *mods):
    for f in (DATA / case).iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mod in mods or (case,):
            res = pydyn.dynare(tmp_path / f"{mod}.mod", octave_exact=True, replicate_dynare_bugs=True)
    return res.oo_


def field(oo, path):
    v = oo
    for part in path.split("."):
        name, _, idx = part.partition("{")
        v = v[name]
        if idx:
            v = v.items[int(idx[:-1]) - 1] if hasattr(v, "items") and not isinstance(v, dict) else v[int(idx[:-1]) - 1]
    return np.asarray(v, float).ravel(order="F")


@pytest.mark.parametrize("case", [c for c in REF if c != "mc"])
def test_against_octave(tmp_path, case):
    """varexo_det with loglinear (q_*), starting at the prior mode, the harmonic mean's tolerance, the fields of options_.simpsa,
    conditional_likelihood.order=2, fields without effect with updated_covariance, check_jacobian_singularity with expectation errors."""
    oo = run(tmp_path, case)
    for path, want in REF[case].items():
        np.testing.assert_allclose(field(oo, path), want, rtol=1e-9, atol=1e-12, err_msg=f"{case}: oo_.{path}")


def test_model_comparison(tmp_path):
    oo = run(tmp_path, "mc", "ma", "mb", "mc")
    for path, want in REF["mc"].items():
        np.testing.assert_allclose(field(oo, path), want, rtol=1e-9, err_msg=f"oo_.{path}")


def test_model_comparison_without_the_other_results(tmp_path):
    with pytest.raises(pydyn.ResultsError, match="Unable to find file"):
        run(tmp_path, "mc", "mc")


def test_analytic_hessian_value_is_checked(tmp_path):
    for f in (DATA / "n_priormode").iterdir():
        shutil.copy(f, tmp_path)
    text = (tmp_path / "n_priormode.mod").read_text()
    text = text.replace("options_.initialize_estimated_parameters_with_the_prior_mode=1;", "options_.analytic_Hessian='sandwich';")
    (tmp_path / "bad.mod").write_text(text.replace("mode_compute=4", "analytic_derivation,mode_compute=4"))
    with pytest.raises(pydyn.ResultsError, match="analytic_Hessian must be one of"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / "bad.mod")


def test_occbin_particle_settings_of_occbin_setup():
    """occbin_setup: Dynare does not copy the particle filter's options into options_.occbin, so there the statement changes nothing
    (ppf-setup-not-copied); pydyn copies them unless the bug is reproduced."""
    from pydyn import option_policy as p
    o = {"filter.particle.number_of_particles": "500"}
    assert p.check_statement("occbin_setup", o) is None
    assert p.no_effect("occbin_setup", o) == []
    (msg,) = p.no_effect("occbin_setup", o, replicate=True)
    assert "options_.occbin.filter.particle.number_of_particles = " in msg
