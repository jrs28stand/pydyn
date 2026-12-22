# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``mh_recover`` after a crash that had saved several files of a chain (Dynare bug ``mh-recover-several-saved-files``).

The model and mode of tests/test_mh_files.py (10 draws per file). The second chain's files after ``keep`` are deleted, then
``mh_recover`` runs. Corrected (default): every file equals the uninterrupted chain's. ``replicate_dynare_bugs``: the files are those of
Dynare 7.2 under Octave 8.4 for the same .mod file (``tests/data/mh_files/octave_recover/<second session>_<keep>``) and the run stops.
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).parent / "data" / "mh_files"
EST = ("estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, %s mh_replic=%d, "
       "mh_nblocks=2, mh_jscale=0.8, nodiagnostic, nograph);\n")


def _run(folder, second, keep, **kw):
    """Five files per chain: one session of 41 draws or, with ``second``, 19 draws (file 2 partly full) and 31 more."""
    src = (DATA / "mhf.mod").read_text()
    s = src[:src.index("estimation(order=1")] + EST % ("", 19 if second else 41)
    if second:
        s += EST % ("load_mh_file,", 31)
    path = "[M_.dname filesep 'metropolis' filesep M_.dname '_mh%d_blck2.mat']"
    s += "".join(f"copyfile({path % f},['orig_mh{f}_blck2.mat'])\n" for f in range(1, 6))
    s += "".join(f"delete({path % f})\n" for f in range(keep + 1, 6))
    s += EST % ("mh_recover,", 31 if second else 41)
    (folder / "mhf.mod").write_text(s)
    shutil.copy(DATA / "mode_in.mat", folder)
    shutil.copy(DATA.parent / "ad" / "fsdat_simul.m", folder)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            pydyn.dynare(str(folder / "mhf.mod"), **kw)
            err = None
        except Exception as e:                   # noqa: BLE001 (the message is checked by the caller)
            err = e
    return err, any("mh_recover goes on in the wrong file" in str(x.message) for x in w)


@pytest.mark.parametrize("second,keep", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)])
def test_recovered_files_are_those_of_the_uninterrupted_chain(tmp_path, second, keep):
    err, warned = _run(tmp_path, second, keep)
    assert err is None
    assert warned == (keep > (2 if second else 1))      # the bug is reached with two or more files of the crashed run only
    for f in range(1, 6):
        a, b = loadmat(tmp_path / f"orig_mh{f}_blck2.mat"), loadmat(tmp_path / "mhf" / "metropolis" / f"mhf_mh{f}_blck2.mat")
        assert np.array_equal(a["x2"], b["x2"]) and np.array_equal(a["logpo2"], b["logpo2"]), f


@pytest.mark.parametrize("second,keep", [(0, 3), (1, 3), (1, 4)])
def test_replicate_dynare_bugs_gives_octaves_files_and_stops(tmp_path, second, keep):
    err, warned = _run(tmp_path, second, keep, replicate_dynare_bugs=True)
    assert warned and err is not None and "cannot find the file mhf_mh" in str(err)
    ref = DATA / "octave_recover" / f"{second}_{keep}"
    here = tmp_path / "mhf" / "metropolis"
    assert sorted(p.name for p in here.glob("mhf_mh?_blck2.mat")) == sorted(p.name for p in ref.glob("*.mat"))
    for p in sorted(ref.glob("*.mat")):
        a, b = loadmat(p), loadmat(here / p.name)
        assert a["x2"].shape == b["x2"].shape, p.name
        np.testing.assert_allclose(b["x2"], a["x2"], rtol=1e-9, atol=1e-12, err_msg=p.name)
        np.testing.assert_allclose(b["logpo2"], a["logpo2"], rtol=1e-9, atol=1e-12, err_msg=p.name)
