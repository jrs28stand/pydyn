"""Round 4: the IRFs of Gali_2015_chapter_6_4 (flexible-price case, theta_p = 1e-9) are ill-conditioned: a one-ulp change of
theta_p moves them by far more than the 1e-8 acceptance tolerance (Dynare 7.2/Octave 8.4 shows the same: 4e-8 to 8e-8).
Bringing the equations to one size (perturbation.UNBALANCED) makes them about 40 times less so."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn

SRC = Path("/home/claude/dl/src72/tests/steady_state/Gali_2015_chapter_6_4.mod")


def _responses(tmp_path):
    txt = SRC.read_text()
    key = "set_param_value('theta_p',0.000000001)"
    assert key in txt
    out = []
    for i, f in enumerate((1.0, 1 + 2 ** -52, 1 + 2 ** -50)):
        d = tmp_path / str(i); d.mkdir()
        (d / "g.mod").write_text(txt.replace(key, f"set_param_value('theta_p',0.000000001*{f!r})"))
        r = pydyn.dynare(d / "g.mod")
        out.append(np.asarray(r.oo_["irfs"]["pi_p_ann_eps_a"], float))
    return out


@pytest.mark.skipif(not SRC.exists(), reason="Dynare's tests folder not found")
def test_flexible_price_irfs_are_ill_conditioned(tmp_path, monkeypatch):
    from pydyn import perturbation
    monkeypatch.setattr(perturbation, "UNBALANCED", np.inf)
    out = _responses(tmp_path)
    assert np.max(np.abs(out[1] - out[0])) > 1e-9           # measured 2.2e-8; Dynare under Octave moves by 4e-8 for 1.1e-16
    assert np.max(np.abs(out[2] - out[0])) > 1e-9
    assert np.max(np.abs(out[0])) == pytest.approx(4.0, abs=1e-6)


@pytest.mark.skipif(not SRC.exists(), reason="Dynare's tests folder not found")
def test_scaled_equations_make_them_less_so(tmp_path):
    out = _responses(tmp_path)
    assert max(np.max(np.abs(o - out[0])) for o in out) < 5e-9                # measured 5.5e-10
    assert np.max(np.abs(out[0])) == pytest.approx(4.0, abs=1e-6)
