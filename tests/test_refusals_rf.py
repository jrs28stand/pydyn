"""Fixes of the refused acceptance files (docs/REFUSALS.md, pass 'rf')."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

AR = """var y; varexo e;
parameters rho;
rho = 0.5;
model;
y = rho*y(-1) + e;
end;
shocks; var e; stderr 0.1; end;
steady;
"""


def run(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(path))


def test_load_and_delete_of_a_file_pydyn_wrote_in_a_neighbouring_folder(tmp_path):
    """var-expectations/4 reads and deletes ../3/weights.mat that /3 saved: allowed for that form of path and only for a file
    pydyn.dynare() wrote there (hash record); a file it did not write, or any other path, is refused."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "w.mod").write_text(AR + "w = [1 2 3];\nsave('weights.mat', 'w');\n")
    (tmp_path / "b" / "r.mod").write_text(AR + "S = load('../a/weights.mat');\nif any(S.w ~= [1 2 3]), error('bad'); end\n"
                                          "delete('../a/weights.mat');\n")
    run(tmp_path / "a" / "w.mod")
    assert (tmp_path / "a" / "weights.mat").exists()
    run(tmp_path / "b" / "r.mod")
    assert not (tmp_path / "a" / "weights.mat").exists()
    # a file pydyn did not write
    (tmp_path / "a" / "foreign.mat").write_bytes((tmp_path / "a" / "w.mod").read_bytes())
    (tmp_path / "b" / "r2.mod").write_text(AR + "S = load('../a/foreign.mat');\n")
    with pytest.raises(Exception, match="neighbouring folder"):
        run(tmp_path / "b" / "r2.mod")
    (tmp_path / "b" / "r3.mod").write_text(AR + "S = load('../../x.mat');\n")
    with pytest.raises(Exception, match="load with options or a path|neighbouring"):
        run(tmp_path / "b" / "r3.mod")
