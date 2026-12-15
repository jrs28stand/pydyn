"""osr with fmincon (opt_algo=1) against Dynare 7.2 under Octave 8.4, bit for bit (JDyn r4, 15 Dec 2026).

Dynare's own tests/optimal_policy/OSR/osr_obj_corr_algo_1.mod wraps its first ``optim_weights`` in ``if ~isoctave``; the block's ``end;``
closes the weights, not the ``if``, so under Octave every statement after it is skipped without an error and the file's acceptance
``match`` (two steady-state rows) compares nothing about osr.  ``tests/data/osr_fmincon/osr_fmincon.mod`` is that file without the ``if``:
four osr statements, the first with ``opt_algo=1``; the later ones use fmincon too because ``options_.osr.opt_algo`` persists.
(``osr_obj_corr_algo_3`` is opt_algo=3, Octave's fminunc, not fmincon.)  Octave's numbers: objective and the four optimised parameters
after each statement (printed with 17 digits from Dynare 7.2 / Octave 8.4 + optim 1.6.2)."""
import re
import warnings
from pathlib import Path

import pytest

import pydyn

pytestmark = pytest.mark.octave_exact
MOD = Path(__file__).resolve().parent / "data" / "osr_fmincon" / "osr_fmincon.mod"
REF = [
    (0.44208481131495936, [0.29917648276480668, 1.5873470315541744, 16.666667461067721, 3.3017933457086679]),
    (0.35697178674968705, [0.87724539637334054, 1.4797981677202672, 16.666670510098136, 6.440457766867552]),
    (0.25185482313422375, [1.3553359333328792, 1.3966518309803275, 16.666665349947372, 9.1319925744706438]),
    (0.25185482313422375, [1.3553359333328792, 1.3966518309803275, 16.666665349947372, 9.1319925744706438]),
]


@pytest.mark.parametrize("k", range(4))
def test_osr_fmincon_statements_are_octaves(tmp_path, k):
    text = MOD.read_text()
    ends = [m.end() for m in re.finditer(r"\nosr(?:\([^\n]*\))?;\n", text)]
    (tmp_path / "osr_fc.mod").write_text(text[:ends[k]])        # the file up to the k-th osr statement
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = pydyn.dynare(tmp_path / "osr_fc.mod", replicate_dynare_bugs=True).oo_.osr
    ip = o.optim_params if hasattr(o, "optim_params") else o["optim_params"]
    got = [float(ip[n] if isinstance(ip, dict) else getattr(ip, n)) for n in ("gammax0", "gammac0", "gamma_y_", "gamma_inf_")]
    obj = float(o.objective_function if hasattr(o, "objective_function") else o["objective_function"])
    assert obj == REF[k][0] and got == REF[k][1]
