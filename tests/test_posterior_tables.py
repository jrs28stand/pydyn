# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The figures of identification.plot and the tables and TeX loaders of an estimation's posterior analysis against Dynare 7.2 under Octave
(tests/data/posterior_tables: expected.json.gz has the panels' titles, sums over the drawn data, and the TeX files without their date line)."""
import contextlib
import gzip
import io
import json
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsa_compare import run_figures  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "posterior_tables"
EXPECTED = json.loads(gzip.decompress((DATA / "expected.json.gz").read_bytes()))
pytestmark = pytest.mark.filterwarnings("ignore")

PRINTED = (
    "Posterior mean variance decomposition (in percent)\n             ea      eu      er\nyobs      85.70    9.39    4.91\n"
    "piobs     59.34   39.30    1.36\n",
    "Posterior mean variance decomposition (in percent) with measurement error\n             ea      eu      er      ME\n"
    "yobs      67.50    7.33    3.75   21.43\n",
    "Posterior mean conditional variance decomposition (in percent) Period 4\n             ea      eu      er\nyobs      85.65    9.23    5.12\n",
    "Posterior mean conditional variance decomposition (in percent) with measurement error Period 1\n             ea      eu      er      ME\n"
    "yobs      61.56    3.56    4.02   30.86\n")


def run(name, tmp_path, monkeypatch=None, text=None, **kw):
    import pydyn
    from pydyn import replay
    from pydyn.gfx import Gfx
    if monkeypatch is not None:
        monkeypatch.setattr(Gfx, "saveas", lambda self, stem, formats=None: setattr(self._cur, "saved", str(stem)) or [])
    for f in DATA.iterdir():
        if f.suffix in (".m", ".inc"):
            shutil.copy(f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text or (DATA / f"{name}.mod").read_text())
    recorded, replayed = DATA / f"{name}_replay.txt.gz", contextlib.nullcontext()
    if recorded.exists():
        (tmp_path / "replay.txt").write_bytes(gzip.decompress(recorded.read_bytes()))
        replayed = replay.using(tmp_path / "replay.txt")
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(), replayed:
        warnings.simplefilter("ignore")
        res = pydyn.dynare(mod, **{"nograph": False, "octave_exact": True, "replicate_dynare_bugs": True, **kw})
    res.printed = out.getvalue()
    return res


@pytest.mark.parametrize("name", ["i_adv", "i_mct", "i_cal", "t_post"])
def test_against_dynare(name, tmp_path, monkeypatch):
    """i_adv: identification(advanced=1); i_mct: with prior_mc; i_cal: no estimated_params; t_post: estimation with moments_varendo,
    bayesian_irf, smoother, filtered_vars and forecast."""
    res = run(name, tmp_path, monkeypatch)
    figures = run_figures(res.gfx)
    assert EXPECTED["figures"][name]
    for f, (titles, numbers, order) in EXPECTED["figures"][name].items():
        mine_titles, mine, sub = figures[f]
        order = order if sub else range(len(titles))
        assert mine_titles == [titles[i] for i in order], f
        for i, panel in zip(order, mine):
            assert len(panel) == len(numbers[i]), f
            if panel:
                np.testing.assert_allclose(panel, numbers[i], rtol=1e-6, atol=1e-6, err_msg=f)
    files = {k: v for k, v in EXPECTED["tex"].items() if k.startswith(name + "/")}
    assert files or name == "i_cal"
    for k, lines in files.items():
        got = [s for s in (tmp_path / k).read_text().splitlines() if not re.match(r"% *\d\d-\w{3}-\d{4}", s)]
        assert got == lines, k
    if name == "t_post":
        for table in PRINTED:                                                        # as in Dynare's log
            assert table in res.printed


def test_figures_are_written(tmp_path):
    """graph_format=(pdf) is a cell of strings, which the identification files hold too."""
    pytest.importorskip("matplotlib")
    text = (DATA / "i_adv.mod").read_text().replace("nodisplay", "nodisplay,graph_format=(pdf)")
    run("i_adv", tmp_path, None, text, octave_exact=False)
    made = {p.name for p in (tmp_path / "i_adv" / "identification").glob("*.pdf")}
    assert {"i_adv_ident_strength_prior_mean.pdf", "i_adv_ident_collinearity_prior_mean_1.pdf", "i_adv_ident_pattern_prior_mean_2.pdf"} <= made


def test_graph_options_stay_for_the_next_commands(tmp_path):
    """The driver writes nograph of identification into options_: the impulse responses after it are not drawn (checked in Octave)."""
    text = (DATA / "i_adv.mod").read_text().replace("nodisplay", "nograph") + "\nstoch_simul(order=1,irf=5,nodisplay);\n"
    run("i_adv", tmp_path, None, text, octave_exact=False)
    assert not list(tmp_path.rglob("*.eps"))
