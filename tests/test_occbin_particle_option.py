"""options_.occbin.filter.init_periods_using_particles (tests/occbin/ppf/bf_ppf.mod): it changes the piecewise Kalman filter's likelihood
(values: Dynare 7.2 under Octave 8.4, "Initial value of the log posterior"); where nothing uses it, the run says so."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn
from pydyn import occbin_estimation

DATA = Path(__file__).resolve().parent / "data"
MOD = (DATA / "occbin_ppf" / "init_periods_bf.mod").read_text()
LINE = "options_.occbin.filter.init_periods_using_particles=true;"
HEAD, EST = MOD.rsplit("estimation(", 1)


def run(tmp_path, monkeypatch, src):
    values, real = [], occbin_estimation.OccbinEstimation.log_posterior

    def record(self, *a, **k):
        values.append(real(self, *a, **k))
        return values[-1]
    monkeypatch.setattr(occbin_estimation.OccbinEstimation, "log_posterior", record)
    shutil.copy(DATA / "init_states_eis" / "bf_datafile.mat", tmp_path / "datafile.mat")
    (tmp_path / "bf.mod").write_text(src)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(tmp_path / "bf.mod", replicate_dynare_bugs=True)
    return values, [str(w.message) for w in seen]


@pytest.mark.parametrize("line, value", [(LINE, 616.2149), ("", 617.5651)])
def test_line_changes_the_piecewise_likelihood(tmp_path, monkeypatch, line, value):
    assert LINE in MOD
    values, _ = run(tmp_path, monkeypatch, MOD.replace(LINE, line))
    assert values[0] == pytest.approx(value, abs=1e-4)


@pytest.mark.parametrize("command, words", [
    ("occbin_setup(likelihood_inversion_filter);\nshocks; var epsr; stderr 0.001; end;\nestimation(" + EST,
     "no effect with the inversion filter"),
    ("calib_smoother(datafile='datafile');\n", "the smoother does not use them")])
def test_unused_line_is_said(tmp_path, monkeypatch, command, words):
    _, said = run(tmp_path, monkeypatch, HEAD + command)
    assert any(words in s for s in said)
