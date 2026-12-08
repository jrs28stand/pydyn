"""Model code with Octave's complex scalar semantics (pydyn.octave_complex) and Dynare's error codes for complex or failed steady
states and Jacobians (evaluate_steady_state_file.m, evaluate_steady_state.m, stochastic_solvers.m, dyn_first_order_solver.m).

References: Dynare 7.2 under Octave 8.4.
* tests/data/octave_complex_ops.npz: 300 random cases of a^b (a < 0), complex * real, complex * complex, complex / complex,
  real / complex, z^3, z^-2, z^c, c^w, log, exp and abs, written by tools/verify_optimisers/octave/gen_octave_complex_fixture.m.
* The rejections: dsge_likelihood's info(1) and info(4) at parameter vectors visited by newrat in
  kalman_filter_smoother/compare_results_simulation/fs2000_ML.mod (Octave's recorded calls)."""
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import octave_complex as oc

DATA = Path(__file__).resolve().parent / "data"
TESTS = Path(os.environ.get("PYDYN_DYNARE_TESTS", "/home/claude/dl/src72/tests"))
pytestmark = pytest.mark.octave_exact           # the penalties are Octave's to the last bit only with Octave's arithmetic
needs_helper = pytest.mark.skipif(not oc.available(), reason="compiled helper not available")


@needs_helper
def test_scalar_operations_are_octaves_bit_for_bit():
    d = np.load(DATA / "octave_complex_ops.npz")
    X, R = d["X"], d["R"]
    for i, (a, b, c, dd, _) in enumerate(X):
        z1 = oc.OV(a) ** oc.OV(b)
        w = oc.OV(c, dd)
        got = [z1, z1 * c, z1 * w, z1 / w, c / z1, z1 ** 3, z1 ** (-2), z1 ** c, oc.OV(c) ** w, oc.olog(z1), oc.oexp(z1),
               oc.oabs(z1)]
        for k, z in enumerate(got):
            np.testing.assert_array_equal([z.re, z.im], [R[i, k], R[i, 12 + k]], err_msg=f"case {i}, operation {k}")


def test_results_narrow_to_real():
    z = oc.OV(-8.0) ** oc.OV(1 / 3)
    assert not z.real
    assert (oc.OV(2.0, 3.0) * oc.OV(2.0, -3.0)).real          # Octave narrows a zero imaginary part
    assert oc.olog(oc.OV(-2.0)).im == np.pi                    # rc_log
    assert oc.osqrt(oc.OV(-4.0)).im == 2.0


# (x, info(1), info(4)) of Octave's dsge_likelihood at points of newrat's path on fs2000_ML (estimated: stderr e_a, stderr e_m,
# alp, gam, mst, rho, psi, del)
CASES = [
    ([0.05303942721645401, 0.007160506605771227, 0.9254992223997389, -0.003578438832653812, 1.0016211711928378, 0.2859320735436824, -0.14507911290690934, 0.06439864935064765], 19, 0.0625),
    ([0.05736193942459162, 0.006742397035257795, 1.0654428014303332, -0.006546484956090384, 1.0019703969254083, 0.32449513943138286, -0.34045465039019607, 0.07530877117324217], 7, 0.1),
    ([-3892.97955399828, 28417.698441758457, 270.61674270374994, -1291.9447152727726, 22063.779053730195, 312.40197967496493, -52.53093378178293, 110.09213683319584], 22, 0.1),
    ([-1297.6284599915193, 9472.571304768855, 90.69410535588436, -430.6478992391301, 7355.260444751281, 104.28921183314625, -17.42766640239631, 36.73029535366249], 19, 0.1),
    ([-144.1390848774037, 1052.5147994401439, 10.728488756832983, -47.84931433528899, 818.1410629828757, 11.794648347893494, -1.826214233780036, 4.125032473869894], 19, 1.3016548075705935e+18),
    ([-48.0149702845607, 350.8434239960845, 4.0646873735787015, -15.94943225996889, 273.3811145021753, 4.086768057455764, -0.5260932197286798, 1.4079272338871769], 6, 49.211408719331054),
    ([-0.013535160083592769, -0.01721803851476663, 0.6997288932975015, 0.0020048632206685966, 1.0265050883840663, 0.7651324926833444, 6.397611020261869, 0.07942122660872009], 6, 4.3609748815201176e-27),
    ([33.22574951303568, -3417.133313239125, -6.679575430298888, 13.452530113633491, 1057.5074899305446, 1.6452954357712664, 1.4547297722953418, -4.25295784248024], 21, 835.7711550192898),
    ([0.04120800062004416, -0.004410007430497131, 0.729065620149239, 0.0004398390261849138, 1.0080958850700101, 1.4116764371765755, 0.8396529648690378, 0.05282280527694789], 3, 0.9348909380776631),
]


@pytest.fixture(scope="module")
def fs2000_ml(tmp_path_factory):
    src = TESTS / "kalman_filter_smoother" / "compare_results_simulation"
    if not (src / "fs2000_ML.mod").exists():
        pytest.skip("Dynare's tests folder not found")
    d = tmp_path_factory.mktemp("fs2000_ML")
    text = (src / "fs2000_ML.mod").read_text()
    text = text[:text.index("estimation(")] + ("estimation(order=1, datafile='fsdat_simul_logged', nobs=192, mode_compute=0, "
                                                "mh_replic=0);\n")
    (d / "fsdat_simul_logged.m").write_text((src / "fsdat_simul_logged.m").read_text())
    (d / "m.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(d / "m.mod")
    return r._est_ctx["est"]


@needs_helper
@pytest.mark.parametrize("x, code, penalty", CASES)
def test_rejections_carry_dynares_code_and_penalty(fs2000_ml, x, code, penalty):
    from pydyn.newrat import estimation_objective
    f = estimation_objective(fs2000_ml)
    fval, got_code, got_pen, _ = f(np.array(x))
    assert fval == np.inf
    assert (got_code, got_pen) == (code, penalty)
