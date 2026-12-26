"""The printed tables of dyn_ols and sur inside a .mod file, against the text Octave 8.4 + Dynare 7.2 print for the same file."""
import contextlib
import io
import re
import warnings
from pathlib import Path

import pydyn

DATA = Path(__file__).resolve().parent / "data"


def test_dyn_ols_and_sur_tables_are_dynares(tmp_path):
    src = (DATA / "semistructural" / "estimators.mod").read_text().replace("options_.noprint = true;", "options_.noprint = false;")
    src = re.sub(r"save\('-v7', 'out.mat', 'x'\);", "ds8 = sur(ds, {'de_g_yer_de_g_yer_L1','u2_stn_u2_q_yed_L1','de_g_yer_u2_stn_L1'},"
                 " {'eq7','eq3'}, 'm2');", src)
    (tmp_path / "es.mod").write_text(src)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(tmp_path / "es.mod", "stochastic", replicate_dynare_bugs=True)   # the references are Dynare's
    want = (DATA / "printing" / "equation_tables.octave.txt").read_text().rstrip()
    assert want in out.getvalue()
