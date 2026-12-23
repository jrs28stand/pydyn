"""read_m_data: a data script beyond the simple reader is run once by the interpreter when its result depends on its text only."""
import numpy as np

from pydyn import estimation as est


def test_script_results_are_cached_only_when_self_contained(tmp_path, monkeypatch):
    calls = []
    run = est._run_data_script
    monkeypatch.setattr(est, "_run_data_script", lambda p, t: calls.append(p) or run(p, t))
    f = tmp_path / "d.m"
    f.write_text("data = [1 2 3 4 5 6]; % reshape's comment\ndata = reshape(data, 2, 3)';\ny_obs = data(:,1);\nR_obs = data(:,2);\n")
    a = est.read_m_data(f)
    a["y_obs"][0] = 99.0                                         # the caller's copy
    b = est.read_m_data(f)
    assert len(calls) == 1
    np.testing.assert_array_equal(b["y_obs"], [1, 3, 5])
    np.testing.assert_array_equal(b["R_obs"], [2, 4, 6])
    f.write_text(f.read_text().replace("[1 2", "[7 2"))           # a changed file is read again
    assert est.read_m_data(f)["y_obs"][0] == 7 and len(calls) == 2


def test_scripts_that_use_other_names_are_not_self_contained():
    ok = est._self_contained_names
    assert ok("a = [1 2];\nb = log(a(:,1));") == {"a", "b", "log"}
    assert ok("a = randn(3,1);") is None
    assert ok("run_other\na = [1 2];") is None
    assert ok("a = '%'; b = foo(1);") is None
    assert ok("a = 1; if a == 2, b = c; end") is None


def test_a_file_named_as_a_function_of_the_script_is_not_ignored(tmp_path, monkeypatch):
    calls = []
    run = est._run_data_script
    monkeypatch.setattr(est, "_run_data_script", lambda p, t: calls.append(p) or run(p, t))
    (tmp_path / "reshape.m").write_text("function y = reshape(x, a, b)\ny = x;\n")
    f = tmp_path / "e.m"
    f.write_text("q = [1 2 3 4];\nq = reshape(q, 4, 1);\nz_obs = q;\n")
    est.read_m_data(f)
    est.read_m_data(f)
    assert len(calls) == 2
