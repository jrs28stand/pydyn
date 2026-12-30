"""Faults found by the second review in commands, MATLAB lines and dseries. Numbers marked Octave are from Dynare 7.2."""

import warnings

import numpy as np
import pytest

import pydyn

_AR = """var x yo pio;
varexo ex ep;
parameters rho kap;
rho=0.7; kap=0.2;
model(linear);
x=rho*x(-1)+ex;
yo=x;
pio=0.5*pio(-1)+kap*x+ep;
end;
shocks; var ex; stderr 0.5; var ep; stderr 0.3; end;
"""


def _write_data(path, n, gaps=()):
    rows, y, p = ["dates,yo,pio"], 0.0, 0.0
    for i in range(n):
        y = 0.7 * y + 0.5 * np.sin(1.7 * i + 0.3)
        p = 0.5 * p + 0.2 * y + 0.3 * np.cos(2.3 * i)
        rows.append(f"{1990 + i // 4}Q{i % 4 + 1},{'NaN' if i in gaps else f'{y:.6f}'},{p:.6f}")
    path.write_text("\n".join(rows) + "\n")


def _run(tmp_path, text, **kw):
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, **kw)


@pytest.mark.parametrize("replicate", [False, True])
def test_second_data_command_starts_a_new_sample(tmp_path, replicate):
    _write_data(tmp_path / "a.csv", 60)
    _write_data(tmp_path / "b.csv", 60, gaps=(7, 20))
    est = "estimation(mode_compute=0,mh_replic=0,smoother,consider_all_endogenous,nograph);\n"
    r = _run(tmp_path, _AR + """estimated_params; rho, 0.6, beta_pdf, 0.5, 0.2; stderr ex, 0.5, inv_gamma_pdf, 0.5, inf; end;
varobs yo pio;
data(file='a.csv');
""" + est + "x1=oo_.SmoothedVariables.x;\ndata(file='b.csv',first_obs=1991Q1);\n" + est, replicate_dynare_bugs=replicate)
    assert int(np.ravel(r.options_["nobs"])[0]) == 56                            # Octave: 56
    assert np.size(r.vars["x1"]) == 60
    assert np.size(r.oo_["SmoothedVariables"]["x"]) == 56


def test_mode_file_of_another_parameter_list(tmp_path):
    """N11: the values of the parameters the file has are taken, standard errors included (check_mode_file.m)."""
    from pydyn.estimation import Estimation
    _write_data(tmp_path / "a.csv", 60)
    (tmp_path / "m.mod").write_text(_AR + """estimated_params; stderr ex, 0.5, inv_gamma_pdf, 0.5, inf; kap, 0.2, normal_pdf, 0.2, 0.1;
rho, 0.6, beta_pdf, 0.5, 0.2; end;
estimated_params; stderr ep, 0.7, inv_gamma_pdf, 0.3, inf; end;
varobs yo pio;
""")
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    e = Estimation(m, datafile="a.csv")
    assert e.names == ["stderr ex", "stderr ep", "kap", "rho"]
    for names in (["stderr ex", "kap", "rho"], ["SE_ex", "kap", "rho"], ["ex", "kap", "rho"]):
        np.savez(tmp_path / "old.npz", xparam1=[0.3, 0.15, 0.8], hh=np.eye(3), parameter_names=np.array(names))
        with pytest.warns(UserWarning, match="stderr ep not in it"):
            x, hh = e.load_mode("old", partial=True)
        np.testing.assert_allclose(x, [0.3, 0.7, 0.15, 0.8])
        assert hh is None
    np.savez(tmp_path / "old.npz", xparam1=[0.8, 0.15, 0.4, 0.3], hh=np.diag([4.0, 3.0, 2.0, 1.0]),
             parameter_names=np.array(["rho", "kap", "ep", "ex"]))           # bare names of an older Dynare, another order
    x, hh = e.load_mode("old")
    np.testing.assert_allclose(x, [0.3, 0.4, 0.15, 0.8])
    np.testing.assert_allclose(np.diag(hh), [1, 2, 3, 4])


def test_second_bayesian_irf_keeps_the_other_variables(tmp_path):
    """FI-15: PosteriorIRF.m assigns oo_.PosteriorIRF.dsge.<stat>.<name> one by one."""
    _write_data(tmp_path / "a.csv", 60)
    opts = "datafile='a.csv',mode_compute=4,mh_replic=200,mh_nblocks=1,mh_jscale=0.8,nodiagnostic,nograph,bayesian_irf,irf=3"
    r = _run(tmp_path, _AR + """estimated_params; rho, 0.6, beta_pdf, 0.5, 0.2; end;
varobs yo pio;
estimation(""" + opts + """) yo x;
estimation(""" + opts + """) yo;
""")
    mean = r.oo_["PosteriorIRF"]["dsge"]["Mean"]
    assert "x_ex" in mean and "yo_ex" in mean


def test_say_that_no_chain_is_run(tmp_path):
    """FI-9."""
    _write_data(tmp_path / "a.csv", 60)
    (tmp_path / "m.mod").write_text(_AR + """estimated_params; rho, 0.6, beta_pdf, 0.5, 0.2; end;
varobs yo pio;
estimation(datafile='a.csv',mode_compute=0,mh_replic=1200,nograph);
""")
    with pytest.warns(UserWarning, match="no Metropolis chain is run"):
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True)


def test_hp_then_bandpass(tmp_path):
    """The earlier hp_filter stays set; th_autocovariances.m takes the band-pass filter (Octave: var 1.6470, then 1.3850)."""
    r = _run(tmp_path, """var y; varexo e; parameters r; r=0.9;
model(linear); y=r*y(-1)+e; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1,irf=0,hp_filter=1600);
a=oo_.var;
stoch_simul(order=1,irf=0,bandpass_filter=[6 32]);
""")
    np.testing.assert_allclose([np.squeeze(r.vars["a"]), np.squeeze(r.oo_["var"])], [1.6470, 1.3850], atol=5e-5)


def test_integer_values_in_a_mod_file(tmp_path, capsys):
    """N3: what Octave 8.4 prints for the same lines; a loop (translated and interpreted) gives Octave's values."""
    (tmp_path / "m.mod").write_text("""var y; varexo e; model(linear); y=e; end;
x=int32(5)
w=int8([1 -2 3])
disp(int32([1 22; -3 4]))
fprintf('%d;\\n', int32([1 2]));
disp(sprintf('%d %.2f %s|', int32(5), int8(3), num2str(int16([10 -2]))))
a=int8(100)+int8(100);
disp(a)
k=int32(10); n=0; t=0; for i=1:500, k=k+int32(3); n=n+double(k); t=t-k+2.4; end;
""")
    r = pydyn.dynare(str(tmp_path / "m.mod"), nosave=True)
    out = capsys.readouterr().out
    assert "x = 5\nw =\n\n   1  -2   3\n\n    1   22\n   -3    4\n1;\n2;\n5 3.00 10  -2|\n127\n" in out
    assert [r.vars["n"], r.vars["k"].value, r.vars["t"].value] == [380750, 1510, -379750]


_SERIES = "a = dseries([1;2;4;7;11;16;22;29], '2000Q1', 'u');\n"


def test_method_without_arguments_is_called_inside_expressions(tmp_path):
    """``a.ydiff * 2``, ``size(a.log)``, ``[a.ydiff, b]``: a method that needs no argument is called (TB-13)."""
    r = _run(tmp_path, _AR + _SERIES + """n = size(a.ydiff);
k = isdseries(a.ydiff);
w = a.ydiff * 2;
c = {a.log};
both = [a.ydiff, a.rename('w')];
v = vobs(both);
m = a.log.mean;
s.q = a;
q = numel(s.q.ydiff.data);
""")
    assert np.array_equal(r.vars["n"], [[8, 1]]) and bool(r.vars["k"])
    u = np.array([1, 2, 4, 7, 11, 16, 22, 29.0])
    np.testing.assert_allclose(r.vars["w"].data[4:, 0], 2 * (u[4:] - u[:-4]))
    np.testing.assert_allclose(r.vars["c"].items[0].data[:, 0], np.log(u))
    assert float(np.squeeze(r.vars["v"])) == 2
    np.testing.assert_allclose(float(np.squeeze(r.vars["m"])), np.log(u).mean())
    assert float(np.squeeze(r.vars["q"])) == 8


@pytest.mark.parametrize("code, changes", [     # what Octave 8.4 with Dynare 7.2 does to ``a`` after ``b = a``
    ("b(d+1:d+2) = dseries([100;200], d+1, 'u');", True), ("b(d+1) = 77;", True), ("b.init = d+4;", True),
    ("b.dates = d+8:d+15;", True), ("b.log_();", True), ("s.q = a; s.q(d) = 3;", True), ("c = {a}; c{1}.log_();", True),
    ("b = [a]; b.log_();", True), ("b = a(0); b(d) = 5;", True), ("for i=1:3, b(d+i) = i; end", True),
    ("b{'u'}(d+1) = 55;", False), ("b.u(d+1) = 56;", False), ("b{'v'} = dseries([9;9], d, 'v');", False),
    ("b = b.log();", False), ("b = copy(a); b.log_();", False), ("b = a{'u'}; b.log_();", False),
    ("b = [a, dseries()]; b.log_();", False), ("b = a.lag(0); b(d) = 5;", False),
])
def test_series_is_a_handle(code, changes):
    """TB-3: ``b = a`` is the same series in Dynare; which operations on ``b`` show in ``a``."""
    from pydyn.matlab import run
    base = _SERIES + "d = dates('2000Q1'); b = a;\n"
    before, after = run(base)["a"], run(base + code)["a"]
    same = str(before.init) == str(after.init) and before.names == after.names and np.array_equal(before.data, after.data)
    assert same != changes


def test_detrend_leaves_the_missing_values_alone():
    """TB-2: ``detrend`` removes the mean of the observed values (demean.m: nanmean). Numbers of Octave 8.4."""
    from pydyn.matlab import run
    b = run("a = dseries([1 2;NaN 3;4 NaN;7 9;11 12], '2000Q1', {'u';'v'}); b = a.detrend(); c = a.detrend(1);")
    nan = np.nan
    np.testing.assert_array_equal(b["b"].data, [[-4.75, -4.5], [nan, -3.5], [-1.75, nan], [1.25, 2.5], [5.25, 5.5]])
    assert np.isnan(b["c"].data).all()
