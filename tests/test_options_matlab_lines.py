"""``options_.<field> = value;`` in a .mod file under pydyn.dynare(): pydyn acts on it, or refuses, or says once that it
ignores it (pydyn.options.UNREAD_OPTIONS)."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn
from pydyn import options as O

DATA = Path(__file__).parent / "data" / "jacobian_flag"

MOD = ("var y; varexo e; parameters r; r=0.9;\nmodel; y=r*y(-1)+e; end;\ninitval; y=0; end;\nshocks; var e; stderr 1; end;\n"
       "{lines}\nstoch_simul(order=1, irf=0, noprint, nograph);\n")


def run(tmp_path, lines):
    (tmp_path / "m.mod").write_text(MOD.format(lines=lines))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = pydyn.dynare(tmp_path / "m.mod")
    return out, [str(w.message) for w in seen if "MATLAB code in the .mod file" in str(w.message)]


@pytest.mark.parametrize("line", ["options_.bytecode = true;", "options_.block = true;", "options_.ms.nlags = 7;",
                                  
                                  "options_.occbin.filter.particle.status = true;",
                                  "for k = 1:2\n  options_.conditional_likelihood.order = 2;\nend",
                                  "o = options_; o.trunc = 3; options_ = o;",
                                  "try\n  options_.trunc = 3;\ncatch\nend"])
def test_a_field_that_could_change_results_is_refused(tmp_path, line):
    with pytest.raises(pydyn.ResultsError, match="pydyn does not act on it"):
        run(tmp_path, line)


@pytest.mark.parametrize("line,text", [("options_.made_up_option = 3;", "neither Dynare 7.2 nor pydyn knows"),
                                       ("options_.dr_display_tol = 0.5;", "printing only"),
                                       ("options_.threads.kronecker.sparse_hessian_times_B_kronecker_C = 4;", "speed and memory"),
                                       ("options_.timeless = 1;", "reads it nowhere")])
def test_other_ignored_fields_are_said_once(tmp_path, line, text):
    _, said = run(tmp_path, f"{line}\n{line.replace('= ', '= 1 + ')}")
    assert len(said) == 1 and text in said[0]


def test_the_users_own_field_reads_back(tmp_path, capsys):
    run(tmp_path, "options_.mine.a = 3;\nfprintf('%d\\n', options_.mine.a);")
    assert capsys.readouterr().out == "3\n"


@pytest.mark.parametrize("line", ["options_.timeless = options_.timeless;", "options_.ramsey.maxit = 3;",
                                  "options_.mh_tune_jscale.rho = 0.1;", "options_.posterior_sampler_options.slice.rotated = 1;", "options_.irf = 7;", "options_.qz_criterium = 1+1e-6;",
                                  "options_.steady.maxit = 3;", "saved = options_;\noptions_.irf = 3;\noptions_ = saved;",
                                  "options_.bytecode = false;"])
def test_no_message_for_what_pydyn_reads_or_what_does_not_change(tmp_path, line):
    assert run(tmp_path, line)[1] == []


def test_every_entry_is_a_field_of_dynare():
    known, unread = O._option_tables()
    assert set(unread) <= known
    assert all(cls in ("display", "noeffect", "refused") and reason for cls, reason in unread.values())
    assert sum(len(fields.split()) for _, _, fields in O.UNREAD_OPTIONS) == len(unread)       # no field twice


def test_model_names_unknown_fields(tmp_path):
    (tmp_path / "m.mod").write_text(MOD.format(lines="options_.made_up_option = 3;").split("stoch_simul")[0])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    assert any("neither Dynare nor pydyn knows" in str(w.message) for w in seen)


def test_a_dynare_function_that_returns_options_(tmp_path):
    """What [..., options_, ...] = dynare_estimation_init(...) writes into options_ is its own, not the .mod file's."""
    shutil.copy(DATA / "es_data.m", tmp_path)
    (tmp_path / "m.mod").write_text(
        MOD.split("stoch_simul")[0].format(lines="") + "varobs y;\nestimated_params; r, 0.9, 0, 0.99; end;\n"
        "options_.datafile = 'es_data';\n"
        "[dataset_, info_, xparam1, hh, M_, options_, oo_, estim_params_, bayestopt_, bounds] = ...\n"
        "    dynare_estimation_init(char(), M_.fname, [], M_, options_, oo_, estim_params_, bayestopt_);\n")
    pydyn.dynare(tmp_path / "m.mod")


@pytest.mark.parametrize("analytic, expected", [(False, {"TolFun": 0.03}), (True, {"TolFun": 0.02})])
def test_newrat_tolerance_follows_analytic_derivation(analytic, expected):
    from pydyn.estimation import Estimation
    est = Estimation.__new__(Estimation)
    est.model, est.analytic_derivation = None, analytic
    est.optimizer_options = {"newrat": {"tolerance": {"f": 0.03, "f_analytic": 0.02}}}
    assert est._struct_options(5) == expected
