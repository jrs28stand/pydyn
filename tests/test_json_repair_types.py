"""The repairs of Dynare's JSON (a bare Inf among them) leave whole numbers whole."""
import math

from pydyn import Model, run_preprocessor


def test_repairing_a_bare_inf_keeps_integers(tmp_path):
    (tmp_path / "t.mod").write_text("var y; varexo e; parameters r; r = 0.5;\nmodel(linear); y = r*y(-1) + e; end;\n")
    out = run_preprocessor(tmp_path / "t.mod")
    j = out / "modfile.json"
    text = j.read_text()
    assert '"statements":' in text
    probe = '{"statementName": "probe", "options": {"periods": 40, "one": Inf, "list": [2, Inf, -Inf, 007], "half": .5}}'
    head, tail = text.split('"statements":', 1)
    start = tail.index("[") + 1
    rest = tail[start:]
    j.write_text(head + '"statements":' + tail[:start] + probe + ("" if rest.lstrip().startswith("]") else ", ") + rest)
    o = next(s for s in Model(out).raw["statements"] if s["statementName"] == "probe")["options"]
    assert type(o["periods"]) is int and o["periods"] == 40
    assert o["one"] == "Inf" and o["half"] == 0.5
    assert [type(v) for v in o["list"]] == [int, float, float, int] and o["list"][0] == 2 and o["list"][3] == 7
    assert math.isinf(o["list"][1]) and o["list"][2] == -math.inf
