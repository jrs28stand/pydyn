"""newrat with optim=('Hessian',0 or 2): dynare_estimation_1.m takes the outer product of gradients of mr_hessian.m with the univariate
filter (kalman_algo=2), whose density contributions are one per observed variable and period (dsge_likelihood.m: DLIK =
lik(start:end,:)(:)).  Reference: Dynare 7.2 under Octave 8.4 on optimizers/fs2000.common.inc started at its own mode, diag of
oo_.posterior.optimization.Variance."""
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

TESTS = Path(os.environ.get("PYDYN_DYNARE_TESTS", "/home/claude/dl/src72/tests"))
needs = pytest.mark.skipif(not (TESTS / "optimizers" / "fs2000.common.inc").exists(), reason="Dynare's tests folder not found")
MODE = dict(zip(["stderr e_a", "stderr e_m", "alp", "bet", "gam", "mst", "rho", "psi", "del"],
                [0.01568038914306114, 0.005420802911140818, 0.3629203128529887, 0.9923869940775544, 0.003385564434571989,
                 1.0124925290758255, 0.6467438614943608, 0.6672550100524197, 0.005755372720929977]))
DIAG = {0: [0.00021171899138559597, 1.2542610639179153e-05, 17.39021106795996, 0.2892576844673237, 1.281027871783153e-06, 1.5041992998851202e-06, 0.03419650772984805, 580.7340337259052, 0.28223478208208036],
        2: [1.2022068654425358e-05, 8.938985951011793e-07, 0.00032975858668319425, 4.10549242910375e-06, 1.3170040017142036e-06, 1.367262220739047e-06, 0.004885744019068275, 0.002282507857188385, 1.6352804050600865e-05]}


def run(tmp_path, flag):
    inc = (TESTS / "optimizers" / "fs2000.common.inc").read_text()
    init = "estimated_params_init;\n" + "".join(f"{k}, {v!r};\n" for k, v in MODE.items()) + "end;\n"
    (tmp_path / "fsdat_simul.m").write_text((TESTS / "fs2000" / "fsdat_simul.m").read_text())
    f = tmp_path / "m.mod"
    f.write_text(inc + init + f"estimation(mode_compute=5, silent_optimizer, order=1, datafile='fsdat_simul', nobs=192, mh_replic=0, "
                 f"optim=('Hessian',{flag}));\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(f)


@needs
@pytest.mark.parametrize("flag", [0, 2])
def test_newrat_hessian_flag_matches_dynare(tmp_path, flag):
    r = run(tmp_path, flag)
    V = np.asarray(r.oo_["posterior"]["optimization"]["Variance"], float)
    np.testing.assert_allclose(np.diag(V), DIAG[flag], rtol=1e-5)


@needs
def test_univariate_filter_gives_a_density_per_observation(tmp_path):
    r = run(tmp_path, 1)
    est = r._est_ctx["est"]
    x = r._est_ctx["mode"].x
    n_obs = est.nobs * len(est.model.varobs)
    est.options["kalman_algo"] = 2
    try:
        LIK, lik = est._minus_loglik(x, return_lik=True, per_observation=True)
    finally:
        est.options["kalman_algo"] = 0
    assert lik.size == n_obs
    assert float(np.sum(lik)) == pytest.approx(LIK, rel=1e-13)


REF = Path(__file__).resolve().parent.parent / "reference" / "oo"


def test_diffuse_univariate_filter_density_per_observation(tmp_path):
    """The diffuse stage of the univariate filter (lik_init=3, kalman_algo=4) also gives one density per observed variable and
    period: DLIK = [-lnprior; [dlik; lik](start:end,:)(:)] of dsge_likelihood.m, with dlik the s x pp matrix of
    univariate_kalman_filter_d.m (column = variable number) followed by the univariate filter's lik (column = position among the
    observed variables of the period). Reference: Dynare 7.2 under Octave 8.4 (reference/oo/r_dlik.m) on a random walk observed
    with two missing observations, so that the diffuse stage lasts two periods and has a period with a single observation.
    Before: one density per period (40 instead of 80 values)."""
    from scipy.io import loadmat
    for f in ("diffdlik.mod", "diffdata.m"):
        (tmp_path / f).write_text((REF / f).read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "diffdlik.mod")
    est = r._est_ctx["est"]
    ref = loadmat(REF / "diffdlik_ref.mat")
    assert est.options["kalman_algo"] == 4 and est.options["lik_init"] == 3
    LIK, lik = est._minus_loglik(ref["x0"].ravel(), return_lik=True, per_observation=True)
    dlik = ref["DLIK"].ravel()[1:]
    assert lik.shape == dlik.shape == (80,)
    np.testing.assert_allclose(lik, dlik, rtol=0, atol=1e-13)
    assert float(np.sum(lik)) == pytest.approx(LIK, rel=1e-13)
    # without per_observation the contributions are the sums over the observed variables of each period (unchanged)
    LIK2, lik2 = est._minus_loglik(ref["x0"].ravel(), return_lik=True)
    assert LIK2 == LIK and lik2.shape == (40,)
    np.testing.assert_allclose(lik2, lik.reshape(40, 2, order="F").sum(axis=1), rtol=1e-13)
