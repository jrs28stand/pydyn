"""``options_.jacobian_flag = false`` in a .mod file: dynare_solve.m and its solvers then take forward differences.  The reference
values are those of Dynare 7.2 under Octave; the analytic Jacobian ends about 6e-9 (relative) away from them."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).parent / "data" / "jacobian_flag"
RTOL = 1e-11

# evaluate_steady_state([3;1;1], [], M_, options_, true) of steady.mod for each options_.solve_algo
STEADY = {
    0: [1.1298672136005663, 0.89346033630990562, 2.8450922993374577],
    1: [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
    2: [1.1280828986529203, 0.89722113665367531, 2.8462635403241983],
    3: [1.1280828928415405, 0.89722114906465023, 2.8462639136672907],
    4: [1.1280828986529203, 0.89722113665367531, 2.8462635404098138],
    6: [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
    9: [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
    12: [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
}


def copy(tmp_path, name):
    for f in (name, "es_data.m"):
        shutil.copy(DATA / f, tmp_path / f)
    return tmp_path / name


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = copy(tmp_path_factory.mktemp("jf"), "steady.mod")
    return pydyn.Model(pydyn.run_preprocessor(path))


@pytest.mark.parametrize("algo", sorted(STEADY))
def test_steady_each_solver(model, algo):
    ys, _ = pydyn.steady_state(model, solve_algo=algo, guess=[3.0, 1.0, 1.0], tol=1e-3)
    # fsolve (0) amplifies the rounding of numpy's QR (PYDYN_OCTAVE_EXACT=1 gives Octave's bits)
    np.testing.assert_allclose(ys, STEADY[algo], rtol=1e-8 if algo == 0 else RTOL)


@pytest.mark.parametrize("algo,message", [(7, "ilu: A must be a sparse square matrix"),
                                          (8, "ilu: A must be a sparse square matrix"),
                                          (13, "solve_algo=13 needs computed Jacobian"),
                                          (14, "solve_algo=13 needs computed Jacobian")])
def test_steady_errors_as_dynare(model, algo, message):
    with pytest.raises(Exception, match=message):
        pydyn.steady_state(model, solve_algo=algo, guess=[3.0, 1.0, 1.0], tol=1e-3)


BLOCKS = [1.1280828986529203, 0.89722113665367531, 2.8462635404098138]
PRINTED = {
    "blk.mod": BLOCKS, "bc.mod": BLOCKS, "bcb.mod": BLOCKS,
    "bc6.mod": [1.1280828918849624, 0.89722115110746981, 2.846263914587754],       # the MEX solver ignores the flag
    "bwd.mod": [1.2, 1, 1.3233469474502382, 1.3586404443064706, 1.1758637434917076, 1.084461075490232, 1.1691472777532324,
                1.0158695543977048, 1.1684477463330973, 1.0007964509125127],
    "fwd.mod": [1.1682914459018778, 0.99662868864847753, 1.3225208839936515, 1.3577458493983041, 1.1734022037094616,
                1.0072082217718363, 1.1684610931417254, 0.99697884401785219, 1.1682969710607385, 0.99664052236938694,
                1.1682915179894173, 0.99662924638804673, 1.1682914459018778, 0.99662868864847753],
    "stst.mod": [1.1682928964112416, 0.99662585936957493, 0.33203167931801997, 0.67978918836464031],
    "estm.mod": [1.0001876973826935, 1.0622541598683217, 0.97229933048007466, 1.1682928964112416, 0.99662585936957493],
}


@pytest.mark.parametrize("name", sorted(PRINTED))
def test_commands(tmp_path, capsys, name):
    pydyn.dynare(copy(tmp_path, name))
    values = []
    for line in capsys.readouterr().out.splitlines():
        try:
            values.append(float(line))
        except ValueError:
            pass
    np.testing.assert_allclose(values[-len(PRINTED[name]):], PRINTED[name], rtol=RTOL)


def test_stacked_solve_algo_13_is_an_error(tmp_path):
    with pytest.raises(pydyn.ResultsError, match="needs computed Jacobian"):
        pydyn.dynare(copy(tmp_path, "fwd13.mod"))


def test_extended_path_refuses(tmp_path):
    text = (DATA / "fwd.mod").read_text()
    text = text[:text.index("perfect_foresight_setup")].replace("shocks; var e; periods 1; values 0.5; end;",
                                                               "shocks; var e; stderr 0.1; end;")
    (tmp_path / "ep.mod").write_text(text + "extended_path(periods=3);\n")
    with pytest.raises(Exception, match="options_.jacobian_flag = false with extended_path"):
        pydyn.dynare(tmp_path / "ep.mod")
