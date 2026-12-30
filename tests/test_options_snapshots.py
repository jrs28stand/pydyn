"""options_ handed to the model without needless copies: the same dicts as from a full walk, and MATLAB's value semantics kept."""
import numpy as np
import pytest

import pydyn
from pydyn import results as R
from pydyn.matlab import Struct, StructArray

MOD = """var c k a; varexo e; parameters bet g al de rh; bet=0.99; g=2; al=0.36; de=0.025; rh=0.9;
model; c^(-g)=bet*c(+1)^(-g)*(al*exp(a(+1))*k^(al-1)+1-de); k=exp(a)*k(-1)^al+(1-de)*k(-1)-c; a=rh*a(-1)+e; end;
steady_state_model; a=0; k=((1/bet-1+de)/al)^(1/(al-1)); c=k^al-de*k; end;
shocks; var e; stderr 0.01; end;
steady;
before = options_; oo0 = oo_;
for i=1:4
  stoch_simul(order=1, irf=0, noprint, nograph);
  if i==1, first = oo_; opt1 = options_; dr1 = oo_.dr; end
  if i==2, options_.irf = 7; options_.particle.mine = 3; saved = options_; options_.particle.mine = 4; end
  if i==3, options_.new_struct.x = 1; oo_.dr.ghx(1,1) = 99; oo_.mine = i; end
end
stoch_simul(order=2, irf=0, noprint, nograph, ar=3);
last = options_;
options_.ar = 4;
stoch_simul(order=1, irf=5, noprint, nograph);
"""


def _leaves(s):
    return {k: v for k, v in R.flatten(s).items() if not isinstance(v, StructArray) and k != "time"}  # oo_.time: wall clock


def _same(a, b):
    a, b = _leaves(a), _leaves(b)
    return list(a) == list(b) and all(R.same_value(a[k], b[k]) for k in a)


def _run(tmp_path, check=False, monkeypatch=None):
    (tmp_path / "m.mod").write_text(MOD)
    if check:
        real, seen = R._Core._pull_options, []

        def pull(self):
            real(self)
            flat = R.flatten(self.options_)
            assert R._same_objects(self._flat, flat)
            assert R._same_objects(R.flatten(self.model.matlab_options), R.flatten(R._tree(flat)))
            seen.append(self.model.matlab_options)
        monkeypatch.setattr(R._Core, "_pull_options", pull)
    r = pydyn.dynare(str(tmp_path / "m.mod"))
    if check:
        assert len(seen) > 12 and len({id(x) for x in seen}) < len(seen)         # some of them without a new copy
    return r


def test_the_same_options_and_results_as_with_full_copies(tmp_path, monkeypatch):
    r = _run(tmp_path, True, monkeypatch)
    monkeypatch.undo()
    monkeypatch.setattr(R._Snapshot, "diff", lambda self, s, adopt=False: None)
    q = _run(tmp_path)
    for a, b in ((r.options_, q.options_), (r.oo_, q.oo_), (r.M_, q.M_)):
        assert _same(a, b)
    for k in ("before", "oo0", "first", "opt1", "dr1", "saved", "last"):
        assert _same(r.vars[k], q.vars[k]), k


def test_structs_saved_earlier_stay_as_they_were(tmp_path):
    v = _run(tmp_path).vars
    assert float(v["before"]["ar"]) == 5 and "new_struct" not in v["before"]
    assert float(v["saved"]["particle"]["mine"]) == 3 and "mine" not in v["opt1"]["particle"]
    assert float(v["saved"]["irf"]) == 7 and float(v["opt1"]["irf"]) == 0
    assert float(v["last"]["ar"]) == 3 and float(v["last"]["order"]) == 2
    assert np.size(v["oo0"]["dr"]) == 0 or "ghx" not in v["oo0"]["dr"]
    assert float(np.ravel(v["dr1"]["ghx"])[0]) != 99 and "mine" not in v["first"]
    assert np.array_equal(v["dr1"]["ghx"], v["first"]["dr"]["ghx"])


@pytest.mark.parametrize("change", ["value", "new", "gone", "order", "inner", "struct_to_leaf", "leaf_to_struct", "empty_struct"])
def test_every_change_is_seen(change):
    def make():
        return Struct(a=1.5, b=Struct(x=x, y=Struct(z="t")), c=x)
    x = np.zeros(3)
    s, one = make(), 1.5
    s["a"] = one
    node = R._Snapshot(s)
    assert node.unchanged(s) and node.unchanged(R._copy_tree(s))
    if change == "value":
        s["c"] = np.zeros(3)
    elif change == "new":
        s["d"] = 1
    elif change == "gone":
        del s["c"]
    elif change == "order":
        s["a"] = s.pop("a")
    elif change == "inner":
        s["b"]["y"]["z"] = "u"
    elif change == "struct_to_leaf":
        s["b"]["y"] = None
    elif change == "leaf_to_struct":
        s["c"] = Struct()
    else:
        s["b"]["y"]["w"] = Struct()
    assert not node.unchanged(s)


def test_the_models_own_writes_do_not_stay(tmp_path):
    r = _run(tmp_path)
    r.pull()
    r.model.matlab_options["instruments"] = "x"
    r.model.matlab_options["particle"]["mine"] = 77
    r.pull()
    assert "instruments" not in r.model.matlab_options or r.model.matlab_options["instruments"] != "x"
    assert float(r.model.matlab_options["particle"]["mine"]) == 4
    assert float(r.options_["particle"]["mine"]) == 4
