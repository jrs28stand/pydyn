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


_OBJECTS = """a = dseries([1;2;4], '2000Q1', 'u'); c = dseries([5;6], '2000Q2', 'v'); c2 = dseries([50;60], '2000Q3', 'u');
b = dseries([1;NaN;-Inf], '2000Q1', 'u'); e = dseries([8;9], '2000Q4', 'u'); d = dates('2000Q1'); dd = d:d+3;
"""
_nan = np.nan


@pytest.mark.parametrize("expr, octave", [     # Octave 8.4 with Dynare 7.2: dates as strings, series as (first period, data)
    ("[d, d+4]", "2000Q1 2001Q1"), ("[d; d+4]", "2000Q1 2001Q1"), ("remove(dd, d+1)", "2000Q1 2000Q3 2000Q4"),
    ("dd.remove(d+1:d+2)", "2000Q1 2000Q4"), ("setdiff(dd, d+1)", "2000Q1 2000Q3 2000Q4"), ("+d", "2000Q2"),
    ("-d", "1999Q4"),
    ("merge(a, c)", ("2000Q1", [[1, _nan], [2, 5], [4, 6]])), ("merge(a, c2)", ("2000Q1", [[1], [2], [50], [60]])),
    ("diff(a)", ("2000Q1", [[_nan], [1], [2]])), ("tex_rename(a, 'U')", ("2000Q1", [[1], [2], [4]])),
    ("[a; e]", ("2000Q1", [[1], [2], [4], [8], [9]])), ("flip(a)", ("2000Q1", [[4], [2], [1]])),
    ("subsample(a, d+1, d+2)", ("2000Q2", [[2], [4]])), ("a.subsample(d, d+1)", ("2000Q1", [[1], [2]])),
    ("isequal(a, a)", [1]), ("isequal(a, c)", [0]), ("isnan(b)", [0, 1, 0]), ("isinf(b)", [0, 0, 1]),
    ("a > 1", [0, 1, 1]), ("1 < a", [0, 1, 1]), ("a <= 2", [1, 1, 0]), ("a == a", [1, 1, 1]), ("a > [0;3;3]", [1, 0, 1]),
    ("numel(a)", [1]), ("isreal(a)", [1]),
])
def test_functions_of_dates_and_series(expr, octave):
    """TB-7: forms that Dynare runs and pydyn refused."""
    from pydyn.matlab import run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run(_OBJECTS + f"r = {expr};")["r"]
    if isinstance(octave, str):
        assert " ".join(r.strings()) == octave
    elif isinstance(octave, tuple):
        assert str(r.init) == octave[0]
        np.testing.assert_array_equal(r.data, octave[1])
    else:
        np.testing.assert_array_equal(np.ravel(r).astype(float), octave)


@pytest.mark.parametrize("expr, message", [
    ("a == 1", "Both input arguments must be dseries"), ("[a; c]", "Variables must be common"),
    ("subsample(a, d+2, d)", "second date must be greater"), ("[d, 1]", "must be dates objects"),
])
def test_functions_of_dates_and_series_errors(expr, message):
    from pydyn.matlab import run
    with pytest.raises(Exception, match=message):
        run(_OBJECTS + f"r = {expr};")


@pytest.mark.parametrize("block", [
    "epilogue;\ng = x - x(-1);\nh = exp(g);\nend;\n",
    "epilogue; g=x-x(-1); h=exp(g); end;\n",
    "x_dummy = 1; epilogue; g = x - x(-1); // end;\n h = exp(g); end;\n",
    "epilogue;\n/* end; */ g = x - x(-1);\nh = exp(g); end\n;\n",
])
def test_epilogue_block_on_any_lines(block):
    """TB-4: ``end;`` need not start a line."""
    from pydyn.epilogue import parse
    assert [(n, e.replace(" ", "")) for n, e in parse(_AR + block)] == [("g", "x-x(-1)"), ("h", "exp(g)")]


def test_epilogue_names_that_contain_end():
    from pydyn.epilogue import parse
    assert [n for n, _ in parse("epilogue; trend = x; x_end = trend; endo = x_end; end;")] == ["trend", "x_end", "endo"]


_PAC_MCE = """// --+ options: json=compute +--
var z v g;
varexo ez ev eg x;
parameters ec z1 z2 lam k1 k2 beta gg;
ec=.5; z1=.2; z2=-.1; lam=.7; k1=.4; k2=.3; beta=.9; gg=1;
pac_model(discount=beta, model_name=pacman, growth=g(-1));
model;
[name='v'] v = v(-1) + g(-1) + ev;
[name='g'] g = 0.5*g(-1) + eg;
[name='pac'] diff(z) = lam*(ec*(v(-1)-z(-1)) + z1*diff(z(-1)) + z2*diff(z(-2)) + pac_expectation(pacman) + k1*x) + (1-lam)*(k2*diff(v(-1))) + ez;
end;
pac.initialize('pacman');
pac.bgp.set('pacman', 'pac', 'x', FLAG);
pac.mce.parameters('pacman');
p = M_.params;
"""


@pytest.mark.parametrize("replicate", [False, True])
def test_pac_mce_with_a_weighted_exogenous_variable(tmp_path, replicate):
    """TB-12: Dynare stops (Octave: 'equations' undefined near line 84); the correction is the sibling loops' one."""
    p = {}
    for flag in ("false", "true"):
        r = _run(tmp_path, _PAC_MCE.replace("FLAG", flag), replicate_dynare_bugs=replicate)
        p[flag] = np.ravel(r.vars["p"])
    changed = np.flatnonzero(~np.isclose(p["true"], p["false"], rtol=0, atol=1e-13))
    assert changed.size == 1                                            # the growth neutrality parameter
    np.testing.assert_allclose(p["true"][changed] - p["false"][changed], -0.4, atol=1e-13)


def test_pac_equation_without_a_lagged_change_says_so(tmp_path):
    """TB-6: Dynare stops in a2alpha.m with "a(2): out of bound 1"."""
    text = _PAC_MCE.replace(" + z1*diff(z(-1)) + z2*diff(z(-2))", "").replace("pac.bgp.set('pacman', 'pac', 'x', FLAG);", "")
    with pytest.raises(Exception, match="no lagged change"):
        _run(tmp_path, text)


def test_estimation_object_follows_the_shock_variances(tmp_path):
    """N7: as with set_param, a change of the model's shock variances after the object was made counts."""
    _write_data(tmp_path / "data.csv", 40)
    (tmp_path / "m.mod").write_text(_AR + "varobs yo pio;\nestimated_params; rho, beta_pdf, 0.5, 0.1; end;\n")
    model = pydyn.Model(pydyn.run_preprocessor(str(tmp_path / "m.mod")))
    data = str(tmp_path / "data.csv")
    est = pydyn.Estimation(model, data)
    first = est.log_likelihood([0.7])
    for change in (lambda: model.set_shock_stderr("ex", 1.0), lambda: model.Sigma_e.__setitem__((1, 1), 0.5)):
        before = est.log_likelihood([0.7])
        change()
        after = est.log_likelihood([0.7])
        assert after != before
        assert after == pydyn.Estimation(model, data).log_likelihood([0.7])
    assert first != after


@pytest.mark.parametrize("exact", [False, True])
def test_conditional_forecast_with_a_shock_that_cannot_move_the_variable(tmp_path, exact):
    """N4: Octave warns that the matrix is singular and gives NaN; pydyn says so too (no "Singular matrix")."""
    text = _AR + """stoch_simul(order=1, irf=0, noprint);
conditional_forecast_paths; var x; periods 1:2; values 1; end;
conditional_forecast(parameter_set=calibration, controlled_varexo=(ep), periods=4, replic=10);
"""
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, octave_exact=exact or None)
    assert any("cannot move x" in str(w.message) for w in said)
    cf = r.oo_.conditional_forecast
    x = np.ravel(cf.cond.Mean.x)
    assert x[0] == 0 and np.isnan(x[1:]).all()


@pytest.mark.parametrize("replicate", [False, True])
def test_loglinear_with_a_zero_steady_state_and_noprint_says_so(tmp_path, replicate):
    """N18: Dynare goes on without a word, with oo_.steady_state = [-Inf; -Inf] (Octave 8.4)."""
    (tmp_path / "m.mod").write_text("""var x y; varexo ex;
model; x=0.5*x(-1)+ex; y=1+0.5*y(-1)+ex; end;
shocks; var ex; stderr 1; end;
stoch_simul(order=1, loglinear, noprint, nograph, irf=3);
""".replace("y=1+", "y="))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nosave=True, replicate_dynare_bugs=replicate)
    assert any("not strictly positive" in str(w.message) for w in said)
    assert np.all(np.isneginf(r.oo_.steady_state))


def test_smoother_after_order_3_holds_the_first_order_rule_of_the_k_order_solver(tmp_path):
    """N22: oo_.dr after stoch_simul(order=3) and calib_smoother, with Octave's numbers."""
    y = " ".join(f"{1.6 + 0.01 * np.sin(i):.6f}" for i in range(20))
    (tmp_path / "data.m").write_text(f"y = [{y}];\n")
    r = _run(tmp_path, """var y c k; varexo e;
parameters a b d; a=0.33; b=0.96; d=0.1;
model;
1/c = b/c(+1)*(a*exp(e(+1))*k^(a-1)+1-d);
y = exp(e)*k(-1)^a;
k = y - c + (1-d)*k(-1);
end;
steady_state_model; k = (a/(1/b-1+d))^(1/(1-a)); y=k^a; c=y-d*k; end;
shocks; var e; stderr 0.01; end;
varobs y;
stoch_simul(order=3, noprint, nograph, irf=0);
calib_smoother(datafile=data);
""")
    dr = r.oo_.dr
    assert set(dr.keys()) >= {"g_0", "g_1", "ghx", "ghu"} and not {"g_2", "ghxx"} & set(dr.keys())
    np.testing.assert_array_equal(dr.g_0, np.zeros((4, 1)))
    np.testing.assert_allclose(dr.g_1, [[0.141667, 1.516640], [0.182719, 0.266034], [0.858948, 1.250606],
                                        [-0.157179, -0.079665]], atol=5e-7)


def test_identification_at_the_prior_mode_of_a_uniform_prior(tmp_path, capsys):
    """TA-05: Dynare says info = 22 and draws from the prior; the draw is Octave's (rho 0.775537, kap 0.138758)."""
    (tmp_path / "m.mod").write_text(_AR.replace("varobs yo pio;\n", "") + """varobs x pio;
estimated_params; rho, uniform_pdf, , , 0.1, 0.9; kap, normal_pdf, 0.2, 0.05; end;
identification(parameter_set=prior_mode, nograph);
""")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "m.mod"), nosave=True)
    out = capsys.readouterr().out
    assert "info = 22" in out and "Found a random draw from the priors" in out
    assert "0.775537" in out and "0.138758" in out


def test_identification_file_has_name_tex_and_load_takes_mat(tmp_path):
    """TA-06 (Octave: a 2x1 cell of empties with estimated_params and without options_.TeX)."""
    (tmp_path / "m.mod").write_text(_AR + """varobs x pio;
estimated_params; rho, beta_pdf, 0.5, 0.2; stderr ex, inv_gamma_pdf, 0.5, 0.2; end;
identification(nograph);
s = load('m/identification/m_identif', '-mat');
c = class(s.store_options_ident.name_tex);
z = size(s.store_options_ident.name_tex);
""")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    assert r.vars["c"] == "cell" and np.array_equal(r.vars["z"], [[2, 1]])


@pytest.mark.parametrize("order", [2, 3])
def test_identification_above_order_1_of_a_backward_model_stops(tmp_path, order):
    """TA-08: Octave stops with this message at both orders."""
    text = f"""var x y; varexo e; varobs x y;
parameters a b; a=0.5; b=0.2;
model; x=a*x(-1)+e; y=b*x(-1)^2+0.3*y(-1); end;
shocks; var e; stderr 0.1; end;
identification(order={order}, nograph);
"""
    with pytest.raises(Exception, match="not implemented for purely backward models"):
        _run(tmp_path, text)


def test_tex_tables_of_the_conditional_variance_decomposition(tmp_path):
    """TB-14: <name>_th_var_decomp_cond_h<k>.tex, one per period."""
    (tmp_path / "m.mod").write_text("""var x y; varexo ex ey;
model(linear); x=0.5*x(-1)+ex; y=0.7*y(-1)+0.2*x+ey; end;
shocks; var ex; stderr 1; var ey; stderr 0.5; end;
stoch_simul(order=1, irf=0, TeX, conditional_variance_decomposition=[1 4], nograph);
""")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    for h in (1, 4):
        text = (tmp_path / "m" / "latex" / f"m_th_var_decomp_cond_h{h}.tex").read_text()
        assert f"Period {h}" in text and "created by display_conditional_variance_decomposition" in text
    assert "13.79" in (tmp_path / "m" / "latex" / "m_th_var_decomp_cond_h1.tex").read_text()


@pytest.mark.parametrize("observed, written", [("x yo", True), ("yo", False)])
def test_zero_smoothed_measurement_errors(tmp_path, observed, written):
    """With a measurement error of variance 0 the driver starts M_.H as zeros(n, n), which equals the scalar 0 only
    for one observed variable; store_smoother_results.m writes the (zero) errors otherwise (Octave)."""
    _write_data(tmp_path / "data.csv", 30)
    (tmp_path / "data.csv").write_text((tmp_path / "data.csv").read_text().replace("dates,yo,pio", "dates,yo,x"))
    r = _run(tmp_path, f"""var x yo; varexo ex ez;
model(linear); x=0.5*x(-1)+ez; yo=0.7*yo(-1)+ex; end;
shocks; var ex; stderr 0.5; var ez; stderr 1; var yo; stderr 0; end;
varobs {observed};
calib_smoother(datafile=data);
h = M_.H;
m = isfield(oo_, 'SmoothedMeasurementErrors');
""")
    assert bool(r.vars["m"]) == written
    if written:
        assert np.array_equal(r.vars["h"], np.zeros((2, 2)))
        assert not np.any(r.oo_.SmoothedMeasurementErrors.yo)


def test_mcmc_with_cova_compute_0_and_a_mode_file_says_that_dynare_stops(tmp_path):
    """OB-10: Octave stops with "MCMC cannot start"; pydyn goes on with the Hessian of the file and says so."""
    _write_data(tmp_path / "data.csv", 40)
    (tmp_path / "m.mod").write_text(_AR + """varobs yo;
estimated_params; rho, beta_pdf, 0.6, 0.1; end;
estimation(datafile=data, mode_compute=4, mh_replic=0, nograph, plot_priors=0);
estimation(datafile=data, mode_compute=0, mode_file='m/Output/m_mode', cova_compute=0, mh_replic=20, mh_nblocks=1,
           nograph, plot_priors=0, nodiagnostic);
""")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    assert any("MCMC cannot start" in str(w.message) for w in said)
    assert "posterior_mean" in r.oo_.keys()
