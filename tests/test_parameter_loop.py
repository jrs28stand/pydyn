# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The loop that reads the parameters in steady-state files and prior restrictions, done directly: the same variables as the loop run
statement by statement, and the loop itself wherever its text could mean something else."""
import numpy as np
import pytest

from pydyn import matlab as ml

LOOP = """for ii = 1:n
  paramname = M_.param_names{ii};
  eval([ paramname ' = M_.params(' int2str(ii) ');']);
end
"""


def _run(code, M, n, direct, monkeypatch):
    used = []
    real = ml.Interpreter._parameter_loop

    def loop(self, s, sc, values):
        r = direct and real(self, s, sc, values)
        used.append(r)
        return r
    monkeypatch.setattr(ml.Interpreter, "_parameter_loop", loop)
    I = ml.Interpreter(None)
    body, funcs = ml.parse(code)
    sc = ml.Scope(funcs=funcs)
    sc.vars.update(M_=M, n=np.float64(n))
    err = None
    try:
        I.exec_block(body, sc)
    except Exception as e:  # noqa: BLE001
        err = str(e)
    monkeypatch.setattr(ml.Interpreter, "_parameter_loop", real)
    return {k: v for k, v in sc.vars.items() if k != "M_"}, err, any(used)


@pytest.mark.parametrize("names,n,direct,code", [
    (["alp", "bet", "x1"], 3, True, LOOP),
    (["alp", "bet", "x1"], 2, True, LOOP),
    (["alp", "bet", "x1"], 3, True, LOOP.replace("ii", "k").replace("paramname", "p")),
    (["alp", "bet", "x1"], 4, False, LOOP),                       # out of bounds: the interpreter's error
    (["alp", "ii", "x1"], 3, False, LOOP),                        # a parameter with the name of the loop variable
    (["alp", "paramname", "x1"], 3, False, LOOP),
    (["alp", "bet", "x1"], 3, False, LOOP.replace("end", "  z = ii;\nend")),
    (["alp", "bet", "x1"], 3, False, LOOP.replace("1:n", "n:-1:1")),
    (["alp", "bet", "x1"], 3, False, LOOP.replace("M_.params(", "2*M_.params(")),
])
def test_same_as_the_interpreted_loop(names, n, direct, code, monkeypatch):
    M = ml.Struct(param_names=ml.Cell(list(names), (len(names), 1)), params=np.array([[0.3], [np.nan], [-0.0]]))
    a, ea, ua = _run(code, M, n, True, monkeypatch)
    b, eb, _ = _run(code, M, n, False, monkeypatch)
    assert ua is direct and ea == eb and list(a) == list(b)
    for k in a:
        assert type(a[k]) is type(b[k])
        if isinstance(a[k], str):
            assert a[k] == b[k]
        else:
            assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes()
