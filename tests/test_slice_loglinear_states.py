"""slice-loglinear-initial-states-in-levels: draw_init_state_with_rotated_slice under loglinear against the exact distribution of the
initial states given the parameters (the smoother's), with free and tied states and with several modes."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import samplers
from pydyn.init_states import InitStates
from test_init_state_draw import MODELS, Source, _states

BUG = "slice-loglinear-initial-states-in-levels"
DATA = Path(__file__).resolve().parent / "data"
FREE = MODELS["loglinear"]
TIED = FREE.replace("var y x;", "var y x w;").replace("rho*log(y(-1))", "rho*log(w(-1))/1.5").replace("; end;\ninitval; y=exp(0.5);", "; w=y^1.5; end;\ninitval; y=exp(0.5); w=exp(0.75);")


def _draws(tmp_path, text, n, replicate, seed=1):
    est, st, x, b = _states(tmp_path, text, True, rotated_draws=True, replicate_bugs=replicate)
    a, V = st._smoothed_initial_state(x)
    ys = st.ys_of(x)[st.state_var]
    r, out = Source(seed), np.empty((n, len(a)))
    for k in range(n):
        x, lp, _ = st.rotated_draw(lambda z: est.log_posterior(z, bounds=b), x, b[0], b[1], r)
        out[k] = np.log(x[st.index] / ys)
    assert lp == pytest.approx(est.log_posterior(x, bounds=b), abs=1e-9)
    return [k[5:] for k in est.names if k.startswith("init ")], out, a, np.sqrt(np.diag(V))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("text", [FREE, TIED], ids=["free", "tied"])
def test_against_the_exact_distribution(tmp_path, text):
    names, d, a, sd = _draws(tmp_path, text, 4000, False)
    se = d.reshape(40, 100, -1).mean(1).std(0) / np.sqrt(40)
    print(names, "exact", a, sd, "draws", d.mean(0), d.std(0), "se", se)
    assert np.all(se < 0.05 * sd)
    assert np.all(np.abs(d.mean(0) - a) < 4 * se)
    np.testing.assert_allclose(d.std(0) / sd, 1.0, atol=0.07)
    if text is TIED:
        np.testing.assert_allclose(d[:, names.index("w")], 1.5 * d[:, names.index("y")], rtol=0, atol=1e-9)


@pytest.mark.filterwarnings("ignore")
def test_dynares_levels(tmp_path):
    names, d, a, sd = _draws(tmp_path, FREE, 1500, True)
    assert np.all(d.mean(0) - a > 0.25 * sd)                         # too high by one variance: here half a standard deviation


@pytest.mark.filterwarnings("ignore")
def test_dynares_tied_states_leave_their_relation(tmp_path):
    est, st, x, b = _states(tmp_path, TIED, True, rotated_draws=True, replicate_bugs=True)
    names = [k[5:] for k in est.names if k.startswith("init ")]
    x, _, _ = st.rotated_draw(lambda z: est.log_posterior(z, bounds=b), x, b[0], b[1], Source(1))
    v = np.log(x[st.index] / st.ys_of(x)[st.state_var])
    assert abs(v[names.index("w")] - 1.5 * v[names.index("y")]) > 1e-3


@pytest.mark.parametrize("log", [True, False])
@pytest.mark.parametrize("replicate", [False, True])
def test_warning_only_under_loglinear(tmp_path, log, replicate):
    est, *_ = _states(tmp_path, FREE if log else MODELS["linear"], log)
    est.model._replicate_dynare_bugs = replicate
    from pydyn.dynare_bugs import run_scope
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with run_scope(est.model):
            samplers.sample(est, replic=2, seed=1, sampler_options={"draw_init_state_with_rotated_slice": 1})
    assert sum(BUG in str(w.message) for w in seen) == int(log)


def test_several_modes(tmp_path, monkeypatch):
    """mode_files with fs2000 under loglinear, whose initial states are tied: the relations hold at every draw."""
    src = DATA / "init_states_rare"
    shutil.copy(DATA / "init_states" / "fs2000.inc", tmp_path)
    shutil.copy(src / "modes3.mat", tmp_path)
    text = (src / "mm3.mod").read_text()
    assert "'mode_files','modes3.mat'" in text
    text = text.replace("'mode_files','modes3.mat'", "'mode_files','modes3.mat','draw_init_state_with_rotated_slice',1")
    text = text.replace("estimate_initial_states_endogenous_prior", "loglinear,estimate_initial_states_endogenous_prior")
    (tmp_path / "m.mod").write_text(text)
    orig, held = InitStates.rotated_draw, []

    def rotated_draw(self, logpost, theta, *args, **kw):
        out = orig(self, logpost, theta, *args, **kw)
        assert len(self.get_init_state_prior(out[0])[1]) < len(self.mf0)                       # tied
        held.append(not self.set_init_state(out[0], self.ys_of(out[0]))[1])                    # nothing to project
        return out
    monkeypatch.setattr(InitStates, "rotated_draw", rotated_draw)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    assert sum(BUG in str(w.message) for w in seen) == 1
    assert len(held) >= 12 and all(held)
    assert np.isfinite(float(res.oo_["posterior_mean"]["parameters"]["alp"]))
