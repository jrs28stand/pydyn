# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf6: Dynare's ``bayestopt_`` (set_prior.m, dynare_estimation_init.m) in full.  reference/rf6/bayestopt_octave.mat is
``bayestopt_`` after the estimation statement of reference/rf6/btq.mod (fs2000 at mode_compute=0, smoother) in Dynare 7.2
under Octave 8.4; btq.mod copies every field into a variable ``bt_<field>`` and saves them."""
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "rf6"


def test_bayestopt_fields_equal_octave(tmp_path):
    for f in ("btq.mod", "fsdat_simul.m"):
        shutil.copy(REF / f, tmp_path / f)
    pydyn.dynare(tmp_path / "btq.mod")
    a = loadmat(tmp_path / "bt_py.mat", squeeze_me=False, struct_as_record=True)
    b = loadmat(REF / "bayestopt_octave.mat", squeeze_me=False, struct_as_record=True)["bayestopt_"][0, 0]
    assert set(b.dtype.names) == {k[3:] for k in a if k.startswith("bt_")}
    for n in b.dtype.names:
        x, y = a["bt_" + n], b[n]
        assert x.shape == y.shape, n
        if y.dtype == object:
            assert [str(u.ravel()[0]) for u in x.ravel()] == [str(u.ravel()[0]) for u in y.ravel()], n
        else:
            np.testing.assert_array_equal(x, y, err_msg=n)           # bit for bit (inf and nan in the same places)


def test_save_append_and_subfolder(tmp_path):
    """``save('<fname>/x.mat', 'b', '-append')``: a MAT-file below the .mod folder, only if pydyn wrote it."""
    (tmp_path / "sv.mod").write_text("var y; varexo e; model; y = e; end;\nshocks; var e; stderr 0.01; end;\nsteady;\n"
                                     "a = 1; b = [1 2 3];\nsave('sv/x.mat', 'a');\nsave('sv/x.mat', 'b', '-append');\n")
    pydyn.dynare(tmp_path / "sv.mod")
    d = loadmat(tmp_path / "sv" / "x.mat")
    assert float(d["a"].item()) == 1.0 and d["b"].ravel().tolist() == [1.0, 2.0, 3.0]
