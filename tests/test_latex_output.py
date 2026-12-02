"""LaTeX output (docs/LATEX.md) against the files Dynare 7.2 writes under Octave 8.4 (tests/data/latex_octave, copied from
the reference run of tools/accept_octave.py with PYDYN_ACCEPT_TEX_DIR), and the gating of ``system('pdflatex ...')``."""
import shutil
import sys
from pathlib import Path

import pytest

import pydyn

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data" / "latex_octave"
DYN = Path("/home/claude/dl/src72/tests")
sys.path.insert(0, str(ROOT / "tools"))
from accept_tex import compare_text  # noqa: E402

import os  # noqa: E402
os.environ.setdefault("DYNARE_PREPROCESSOR", str(DYN.parent / "build-octave/preprocessor/src/dynare-preprocessor"))
os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")

needs_dynare = pytest.mark.skipif(not (DYN / "optimal_policy/Ramsey/Ramsey_Example_estimation.mod").exists(),
                                  reason="Dynare's test files are not available")


def _same(port: Path, ref: Path, mode="det"):
    st, detail = compare_text(port.read_text(), ref.read_text(), mode)
    assert st == "match", f"{port.name}: {st} {detail}"


@pytest.fixture(scope="module")
def ramsey(tmp_path_factory):
    d = tmp_path_factory.mktemp("ramsey_tex")
    src = DYN / "optimal_policy" / "Ramsey"
    for f in src.iterdir():
        if f.is_file():
            shutil.copy(f, d)
    mod = d / "Ramsey_Example_estimation.mod"
    # the .mod file compiles the binder; its Priors loader names eps figures that pdflatex converts through a shell escape,
    # which pydyn never allows (docs/LATEX.md): the compile check is made on a binder without them in the pdflatex tests below
    txt = mod.read_text()
    i = txt.index("[status, cmdout]=system(")
    mod.write_text(txt[:i])
    pydyn.dynare(mod)
    return d / "Ramsey_Example_estimation"


@needs_dynare
@pytest.mark.parametrize("name,sub,mode", [
    ("original.tex", "latex", "det"), ("original_content.tex", "latex", "det"),
    ("steady_state.tex", "latex", "det"), ("steady_state_content.tex", "latex", "det"),
    ("Ramsey_Example_estimation_covar_ex_shocks.tex", "latex", "det"),
    ("Ramsey_Example_estimation_sim_moments.tex", "latex", "mcmc"),
    ("Ramsey_Example_estimation_sim_corr_matrix.tex", "latex", "mcmc"),
    ("Ramsey_Example_estimation_sim_autocorr_matrix.tex", "latex", "mcmc"),
    ("Ramsey_Example_estimation_Posterior_Mode_1.tex", "latex", "mode"),
    ("Ramsey_Example_estimation_IRF.tex", "graphs", "det"),
])
def test_ramsey_files_match_octave(ramsey, name, sub, mode):
    _same(ramsey / sub / name, DATA / name, mode)


@needs_dynare
def test_binder_lists_the_files_dynare_lists(ramsey):
    ref = (DATA / "Ramsey_Example_estimation_TeX_binder.tex").read_text().splitlines()
    got = (ramsey.parent / "Ramsey_Example_estimation_TeX_binder.tex").read_text().splitlines()
    assert [l for l in got if l.startswith("\\include")] == [l for l in ref if l.startswith("\\include")]


@needs_dynare
def test_every_tex_is_in_the_sha_record(ramsey):
    import json
    rec = json.loads((ramsey / "pydyn_written_files.json").read_text())
    txt = json.dumps(rec)
    for f in ("latex/original.tex", "latex/Ramsey_Example_estimation_sim_moments.tex"):
        assert f in txt


# ---------------------------------------------------------------- system('pdflatex ...')
MOD = """var y; varexo e; parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 1; end;
options_.TeX = 1;
stoch_simul(order=1, irf=0, nograph);
collect_latex_files;
%s
"""


def _run(tmp_path, body):
    (tmp_path / "pl.mod").write_text(MOD % body)
    return pydyn.dynare(tmp_path / "pl.mod")


def test_system_other_than_pdflatex_is_refused(tmp_path):
    with pytest.raises(Exception, match="no external programs except pdflatex"):
        _run(tmp_path, "system('echo hello');")


def test_pdflatex_on_a_file_pydyn_did_not_write_is_refused(tmp_path):
    (tmp_path / "other.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}\n")
    with pytest.raises(Exception, match="not a file that pydyn.dynare"):
        _run(tmp_path, "system('pdflatex -halt-on-error -interaction=nonstopmode other.tex');")


def test_pdflatex_with_other_options_is_refused(tmp_path):
    with pytest.raises(Exception, match="no external programs except pdflatex"):
        _run(tmp_path, "system('pdflatex -shell-escape pl_TeX_binder.tex');")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_pdflatex_on_the_binder_runs_with_no_shell_escape(tmp_path):
    _run(tmp_path, "[status, out] = system('pdflatex -halt-on-error -interaction=nonstopmode pl_TeX_binder.tex');")
    assert (tmp_path / "pl_TeX_binder.pdf").exists()
    import json
    rec = json.dumps(json.loads((tmp_path / "pl" / "pydyn_written_files.json").read_text()))
    assert "pl_TeX_binder.pdf" in rec and "pl_TeX_binder.log" in rec       # the outputs of pdflatex are in the SHA-256 record


@needs_dynare
def test_prior_table_matches_octave(tmp_path):
    """write_latex_prior_table (a function call in the .mod file): beta, gamma-family, uniform, Weibull and Gaussian priors,
    a correlation, prior_trunc ~= 0; the file is identical to the one Dynare writes under Octave (date line apart)."""
    shutil.copy(DATA / "pt1.mod", tmp_path)
    pydyn.dynare(tmp_path / "pt1.mod")
    _same(tmp_path / "pt1" / "latex" / "pt1_priors_table.tex", DATA / "pt1_priors_table.tex")


def test_dr_size_counts_complex_eigenvalues_once():
    """size_of_the_reduced_form_model.m is 8 * sum(prod(size(field))) / 2^20: oo_.dr.eigval is complex for fs2000 at some draws
    and used to make estimation/fs2000 refuse ('the result is a complex number'); a complex number is one element."""
    import numpy as np
    from pydyn import mh_files
    dr = {"eigval": np.array([[0.5 + 0.1j], [0.5 - 0.1j], [0.2 + 0j]]), "ys": np.ones((4, 1)), "name": "abc"}
    assert mh_files._dr_megabytes(dr) == 8.0 * (3 + 4 + 3) / 1048576.0
