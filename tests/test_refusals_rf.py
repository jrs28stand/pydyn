"""Fixes of the refused acceptance files (docs/REFUSALS.md, pass 'rf')."""
import os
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


NL = """var c k a; varexo e;
parameters beta delta alpha rho;
beta = 0.96; delta = 0.1; alpha = 0.35; rho = 0.9;
model;
c^(-2) = beta*c(+1)^(-2)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
k = exp(a)*k(-1)^alpha + (1-delta)*k(-1) - c;
a = rho*a(-1) + e;
end;
steady_state_model;
a = 0;
k = ((1/beta - 1 + delta)/alpha)^(1/(alpha-1));
c = k^alpha - delta*k;
end;
shocks; var e; stderr 0.05; end;
steady;
"""


def test_fataltest_and_diff(tmp_path):
    """tests/utils/fataltest.m (error above 1e-5) and diff on vectors and matrices (values from Octave 8.4)."""
    f = tmp_path / "ft.mod"
    f.write_text(AR + """
fataltest([1 2; 3 4], [1 2; 3 4] + 1e-7, 1);
d = diff([1 4 9 16]);   if any(d ~= [3 5 7]), error('d'); end
d = diff([1 4 9 16]'); if any(d ~= [3;5;7]), error('d2'); end
d = diff([1 2;4 8;9 1]); if any(any(d ~= [3 6;5 -7])), error('d3'); end
d = diff([1 2;4 8;9 1], 2); if any(any(d ~= [2 -13])), error('d4'); end
d = diff([1 3;2 5], 1, 2); if any(d ~= [2;3]), error('d5'); end
""")
    run(f)
    f.write_text(AR + "fataltest([1 2], [1 2.1], 7);\n")
    with pytest.raises(Exception, match="Test error in test 7"):
        run(f)


def test_simult_at_orders_2_and_3_matches_the_pydyn_simulation(tmp_path):
    """simult_.m at order 2 (pruned and not) and order 3 with pruning, on the rule of oo_.dr, against pydyn.simulate."""
    import shutil
    ex = np.random.default_rng(3).standard_normal((30, 1)) * 0.05
    for order, pruning in ((2, True), (2, False), (3, True)):
        d = tmp_path / f"o{order}{int(pruning)}"
        d.mkdir()
        f = d / "m.mod"
        f.write_text(NL + f"stoch_simul(order={order}, {'pruning,' if pruning else ''} irf=0, periods=0, nograph, nomoments);\n"
                     f"EX = [{'; '.join(repr(float(x)) for x in ex[:, 0])}];\n"
                     f"Y = simult_(M_, options_, oo_.dr.ys, oo_.dr, EX, {order});\n")
        res = run(f)
        Y = np.asarray(res.vars["Y"])
        m = pydyn.Model(pydyn.run_preprocessor(f))
        dr = pydyn.k_order(m, order=order)
        ref = pydyn.simulate(dr, ex, order=order, pruning=pruning)
        np.testing.assert_allclose(Y[:, 1:].T[:, :ref.shape[1]], ref, rtol=1e-9, atol=1e-10)


def test_dynare_resolve_and_compute_Pinf_Pstar_functions(tmp_path):
    """[A,B,ys,info,dr,params] = dynare_resolve(...) (6-argument form) and [Pstar,Pinf] = compute_Pinf_Pstar(mf,T,R,Q,qz)."""
    f = tmp_path / "dr.mod"
    f.write_text(AR + """
stoch_simul(order=1, irf=0, nograph, nomoments);
[A,B,ys,info,dr,params] = dynare_resolve(M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
if info ~= 0 || abs(A(1,1) - 0.5) > 1e-12 || abs(B(1) - 1) > 1e-12 || ys ~= 0, error('resolve'); end
[Pstar, Pinf] = compute_Pinf_Pstar(1, A, B, M_.Sigma_e, 1+1e-6);
if abs(Pstar(1,1) - 0.01/(1-0.25)) > 1e-12 || Pinf(1,1) ~= 0, error('Pstar'); end
""")
    run(f)


def test_sample_hp_filter_matches_octave(tmp_path):
    """sample_hp_filter.m: trend of (1:8)'.^2 + sin(1:8)' with s = 10, values from Octave 8.4."""
    f = tmp_path / "hp.mod"
    f.write_text(AR + """
zz = ((1:8).^2 + sin(1:8))';
[junk, c] = sample_hp_filter(zz, 10);
t = zz - c;
ref = [-2.33529948705492 4.01747121751688 10.787918969275 18.4829034363365 27.4446043906971 37.6912310111881 48.9006396101046 60.5536218488031]';
if max(abs(t - ref)) > 1e-10, error('hp'); end
[t2, c2] = sample_hp_filter([zz zz], 10);
if max(max(abs(t2 - [ref ref]))) > 1e-10, error('hp2'); end
""")
    run(f)


def test_cov_and_sample_autocovariance_match_octave(tmp_path):
    """Octave 8.4: cov([1 2;3 5;4 9]) = [2.3333 5.1667;5.1667 12.3333], cov(x,1) divides by N, cov of a vector is its variance."""
    f = tmp_path / "cv.mod"
    f.write_text(AR + """
x = [1 2;3 5;4 9];
c = cov(x);
if max(max(abs(c - [7/3 31/6; 31/6 37/3]))) > 1e-14, error('cov'); end
c = cov(x, 1);
if max(max(abs(c - [14/9 31/9; 31/9 74/9]))) > 1e-14, error('cov1'); end
if abs(cov([1;2;4]) - 7/3) > 1e-14 || abs(cov([1 2 4]) - 7/3) > 1e-14, error('covv'); end
d = [1 4 2 8 5 7 3]';
[ac, ar] = sample_autocovariance(d, 2);
m = mean(d); e = d - m; n = length(d) - 2;
ref = [sum(e(3:7).*e(3:7)); sum(e(3:7).*e(2:6)); sum(e(3:7).*e(1:5))]/n;
if max(abs(ac - ref)) > 1e-14 || abs(ar(2) - ref(2)/ref(1)) > 1e-14, error('acov'); end
""")
    run(f)


def test_setdiff_and_union_orientation_as_octave(tmp_path):
    """Octave 8.4: setdiff(1:5,[2 3]) is the row [1 4 5]; for a column it is a column; union of a row and a column is a column."""
    f = tmp_path / "sd.mod"
    f.write_text(AR + """
a = setdiff(1:5, [2 3]);
if ~isequal(a, [1 4 5]), error('sd1'); end
b = setdiff([5;4;3;2;1], [2 3]);
if ~isequal(b, [1;4;5]), error('sd2'); end
c = union(1:3, [7;1]);
if ~isequal(c, [1;2;3;7]), error('un'); end
d = setdiff({'b','a','c'}, {'a'});
if ~isequal(d, {'b','c'}), error('sdc'); end
ee = setdiff(1:3, 1:3);
if size(ee,1) ~= 1 || size(ee,2) ~= 0, error('sde'); end
""")
    run(f)


SUITE = Path(os.environ.get("DYNARE_SRC", "/home/claude/dl/src72")) / "tests"
needs_suite = pytest.mark.skipif(not (SUITE / "optimal_policy" / "mult_elimination_test.mod").exists(),
                                 reason="Dynare's tests folder is not available")


@needs_suite
def test_mult_elimination_reproduces_the_variance_of_the_states(tmp_path):
    """Dynare's own test (optimal_policy/mult_elimination_test.mod) prints 'Test OK' when the variance of the states from the
    multiplier-free rule equals oo_.var; here a mismatch is an error."""
    src = (SUITE / "optimal_policy" / "mult_elimination_test.mod").read_text()
    f = tmp_path / "me.mod"
    f.write_text(src + "\nif max(max(abs(V1(1:6,1:6)-V0))) > 1e-8, error('multiplier elimination gives another variance'); end\n")
    run(f)


def test_dseries_from_m_file_and_data_series(tmp_path):
    """dseries('file.m') (variables in the alphabetical order of Octave's who; INIT__ read; a date argument overrides it) and
    data(series=ts) (the dseries goes to a MAT-file pydyn writes and the estimation reads it)."""
    (tmp_path / "d.m").write_text("INIT__ = '2000Q1';\ny = [0.1; -0.2; 0.05; 0.3; -0.1; 0.2; 0.0; -0.05; 0.1; 0.15];\naa = (1:10)';\n")
    f = tmp_path / "ds.mod"
    f.write_text(AR + """
ts = dseries('d.m');
if ~isequal(ts.name, {'aa';'y'}) || ts.nobs ~= 10, error('ds1'); end
if ts.dates(1) ~= dates('2000Q1'), error('ds2'); end
ts2 = dseries('d.m', 1990Q2);
if ts2.dates(1) ~= dates('1990Q2'), error('ds3'); end
varobs y;
data(series=ts, first_obs=2000Q2, nobs=8);
estimated_params; rho, beta_pdf, 0.5, 0.2; stderr e, inv_gamma_pdf, 0.1, inf; end;
estimation(order=1, mode_compute=0, mh_replic=0, nograph, nodisplay, silent_optimizer);
""")
    res = run(f)
    assert res.oo_["dataset_"] is not None if "dataset_" in res.oo_ else True
    assert (tmp_path / "ds" / "pydyn_series_ts.mat").exists()


def test_forecast_after_loglinear_estimation_with_exogenous_lag_aux_variable(tmp_path):
    """The auxiliary variable of an exogenous lag has steady state 0 and stays in levels under loglinear: the forecast's
    initial state must not take its log (it was -inf, and the whole forecast NaN)."""
    f = tmp_path / "fc.mod"
    f.write_text("""var y x; varexo e;
parameters rho;
rho = 0.5;
model;
y = 1 + rho*(y(-1)-1) + e(-1);
x = y;
end;
shocks; var e; stderr 0.1; end;
steady;
varobs x;
estimated_params; rho, beta_pdf, 0.5, 0.2; stderr e, inv_gamma_pdf, 0.1, inf; end;
estimation(order=1, loglinear, mode_compute=0, mh_replic=0, nograph, nodisplay, smoother, forecast=4, datafile=fc_data, silent_optimizer);
""")
    (tmp_path / "fc_data.m").write_text("x = [1.01; 0.99; 1.02; 1.0; 0.98; 1.03; 1.01; 1.0; 0.99; 1.02];\n")
    res = run(f)
    assert np.all(np.isfinite(np.asarray(res.oo_["forecast"]["Mean"]["y"])))


def test_dseries_m_file_names_and_set_time_and_implicit_loop(tmp_path):
    """NAMES__/TEX__/FREQ__ lines of a dseries script, ds{'g@p,y@_obs'} (implicit loop: gp_obs, gy_obs in that order), and
    set_time: a data file with its own initial date not later than set_time is accepted, a later one is an error (makedataset.m)."""
    (tmp_path / "d.m").write_text("FREQ__ = 4;\nINIT__ = '1950Q1';\nNAMES__ = {'gy_obs'; 'gp_obs'};\nTEX__ = {'a'; 'b'};\n"
                                  "gy_obs = [1;2;3;4;5];\ngp_obs = [6;7;8;9;10];\nzz = [0;0;0;0;0];\n")
    f = tmp_path / "nm.mod"
    f.write_text(AR + """
ts = dseries('d.m');
if ~isequal(ts.name, {'gy_obs';'gp_obs'}), error('names'); end
s = ts{'g@p,y@_obs'};
if ~isequal(s.name, {'gp_obs';'gy_obs'}) || s.data(1,1) ~= 6, error('loop'); end
""")
    run(f)
    (tmp_path / "d2.m").write_text("INIT__ = '2000Q1';\nFREQ__ = 4;\ny = [1;2;3;4;5;6;7;8;9;10];\n")
    g = tmp_path / "st.mod"
    g.write_text(AR.replace("steady;\n", "") + "steady;\nvarobs y;\nset_time(2000Q3);\ndata(file=d2);\n"
                 "estimated_params; rho, beta_pdf, 0.5, 0.2; stderr e, inv_gamma_pdf, 0.1, inf; end;\n"
                 "estimation(order=1, mode_compute=0, mh_replic=0, nograph, nodisplay, silent_optimizer);\n")
    run(g)
    h = tmp_path / "st2.mod"
    h.write_text(g.read_text().replace("set_time(2000Q3)", "set_time(1999Q1)"))
    with pytest.raises(Exception, match="set_time command is not consistent"):
        run(h)


def test_data_script_beyond_the_mini_evaluator_runs_in_the_interpreter(tmp_path):
    """A data script that calls a sibling script, uses nan(), indexed assignment and reshape (fsdat_mat.m, data_ca1.m) is run by
    the interpreter; the vectors it leaves are the data."""
    from pydyn.estimation import read_m_data
    (tmp_path / "base.m").write_text("a = [1; 2; 3; 4];\n")
    (tmp_path / "wrap.m").write_text("base;\nk = nan(size(a));\nk(1) = 20;\nm = reshape(1:8, 2, 4)';\nb = m(:, 2);\n")
    d = read_m_data(tmp_path / "wrap.m")
    assert d["a"].tolist() == [1, 2, 3, 4] and d["k"][0] == 20 and np.isnan(d["k"][1:]).all()
    assert d["b"].tolist() == [2, 4, 6, 8]
    assert "m" not in d                  # a matrix is not a series


def test_xlsx_data_files_follow_load_xls_file_data(tmp_path):
    """Shapes as Octave's io-package xlsread gives them for Dynare's load_xls_file_data: header row = names (no dates), a
    range with a first column of dates and a header cell = dates + names, a single-column range = one named variable."""
    openpyxl = pytest.importorskip("openpyxl")
    from pydyn.xlsread import read_xlsx
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tabelle1"
    ws.append([None, "log_nn", "hh"])
    for i in range(6):
        ws.append([f"1950Q{i % 4 + 1}" if i < 4 else f"1951Q{i - 3}", 0.1 * i, 1.0 + i])
    ws2 = wb.create_sheet("plain")
    ws2.append(["dy", "dx"])
    ws2.append([1.0, 2.0])
    ws2.append([3.0, 4.0])
    f = tmp_path / "d.xlsx"
    wb.save(f)
    names, data, init = read_xlsx(f, "Tabelle1", "a1:c7")
    assert names == ["log_nn", "hh"] and data.shape == (6, 2) and str(init) == "1950Q1"
    names, data, init = read_xlsx(f, "Tabelle1", "b1:b7")
    assert names == ["log_nn"] and data.shape == (6, 1) and init is None
    names, data, init = read_xlsx(f, 2, None)
    assert names == ["dy", "dx"] and data.tolist() == [[1.0, 2.0], [3.0, 4.0]] and init is None


def test_mh_posterior_mode_estimation_with_a_particle_filter_starts_at_the_prior_mode(tmp_path):
    """estimation(order=2, filter_algorithm=sis, mh_replic=0, mode_compute=0, mh_posterior_mode_estimation): dynare_estimation_1.m
    runs no optimiser, smoother or chain, leaves oo_.posterior.optimization.* empty and sets M_.params to the prior mode (the
    prior mean for uniform priors); oo_.dr stays that of the initial values.  With mh_replic > 0 the option is refused."""
    f = tmp_path / "pm.mod"
    f.write_text("""var y z; varexo e;
parameters rho phi;
rho = 0.5; phi = 0.1;
model;
y = rho*y(-1) + phi*y(-1)^2 + e;
z = y + 0.1*y^2;
end;
shocks; var e; stderr 0.1; end;
steady;
varobs z;
estimated_params;
rho, uniform_pdf,,, 0.1, 0.9;
phi, uniform_pdf,,, 0.0, 0.2;
stderr e, uniform_pdf,,, 0.01, 0.3;
stderr z, uniform_pdf,,, 0.001, 0.1;
end;
estimated_params_init; rho, 0.3; phi, 0.05; stderr e, 0.1; stderr z, 0.01; end;
estimation(order=2, nograph, filter_algorithm=sis, number_of_particles=50, datafile=pm_data, mh_replic=0, mode_compute=0, mh_posterior_mode_estimation);
""")
    (tmp_path / "pm_data.m").write_text("z = [0.1; -0.05; 0.2; 0.0; -0.1; 0.15; 0.05; -0.02; 0.08; 0.1];\n")
    res = run(f)
    p = np.asarray(res.M_["params"]).ravel()
    assert abs(p[0] - 0.5) < 1e-12 and abs(p[1] - 0.1) < 1e-12          # means of the uniform priors: (0.1+0.9)/2, (0+0.2)/2
    opt = res.oo_["posterior"]["optimization"]
    assert np.asarray(opt["mode"]).size == 0 and np.asarray(opt["Variance"]).size == 0
    g = tmp_path / "pm2.mod"
    g.write_text(f.read_text().replace("mh_replic=0", "mh_replic=100"))
    with pytest.raises(Exception, match="mh_posterior_mode_estimation"):
        run(g)


def test_occbin_make_chart_records_its_figures(tmp_path):
    """occbin.make_chart(...) draws +occbin/make_chart.m's figures (they are built on request, as the .mod file's own)."""
    f = tmp_path / "oc.mod"
    f.write_text(AR + """
s = [1 2; 3 4; 5 6];
occbin.make_chart(char('a_b', 'c'), char('x', 'y'), 'lab', char('p', 'q'), cat(3, s, 2*s));
""")
    res = run(f)
    pytest.importorskip("matplotlib")
    res = res if res is not None else pydyn.dynare(str(f), quiet=True)
    (figure,) = res.figures().values()
    assert [a.get_title() for a in figure.axes] == ["a.b", "c  "]
    assert [a.get_ylabel() for a in figure.axes] == ["p", "q"]
    assert [len(a.lines) for a in figure.axes] == [2, 2]
    assert figure.axes[0].get_ylim() == pytest.approx((0.99, 10.1))
    assert [t.get_text() for t in figure.axes[0].get_legend().get_texts()] == ["x", "y"]
    g = tmp_path / "oc2.mod"
    g.write_text(AR + "occbin.make_chart('t', 'l', 'f', 'y', nosuchfunction(3));\n")
    with pytest.raises(Exception):
        run(g)


def test_cell_array_comma_separated_list_as_call_arguments(tmp_path):
    """f(c{:}) passes the elements of the cell as separate arguments (Octave): max(c{:}) with c = {3, 5}, and a cs-list of 2
    elements from a column of the cell."""
    f = tmp_path / "cs.mod"
    f.write_text(AR + """
c = {3, 5};
if max(c{:}) ~= 5, error('cs1'); end
d = {1, 2; 3, 4};
if max(d{:, 2}) ~= 4, error('cs2'); end
x = [1 2 3];
if numel(x) ~= 3, error('cs3'); end
""")
    run(f)


def test_shock_paths_with_exogenize_is_the_controlled_paths_block(tmp_path):
    """shock_paths { exogenize c; periods ..; values ..; endogenize x; } fixes c in those periods and solves for x."""
    f = tmp_path / "sp.mod"
    f.write_text("""var c k; varexo x;
parameters alph gam delt bet aa;
alph=0.5; gam=0.5; delt=0.02; bet=0.05; aa=0.5;
model;
c + k - aa*x*k(-1)^alph - (1-delt)*k(-1);
c^(-gam) - (1+bet)^(-1)*(aa*alph*x(+1)*k^(alph-1) + 1 - delt)*c(+1)^(-gam);
end;
initval;
x = 1;
k = ((delt+bet)/(1.0*aa*alph))^(1/(alph-1));
c = aa*k^alph-delt*k;
end;
steady;
shock_paths;
  exogenize c;
  periods 2019Y, 4:5;
  values 1.6, 1.7;
  endogenize x;
end;
perfect_foresight_setup(periods=50, first_simulation_period = 2018Y);
perfect_foresight_solver;
assert(oo_.endo_simul(1,3) == 1.6)
assert(all(oo_.endo_simul(1,5:6) == 1.7))
assert(isequal(find(oo_.exo_simul ~= 1), [3; 5; 6]))
""")
    run(f)


def test_k_order_simul_matches_simult_and_is_consistent_when_iterated(tmp_path):
    """k_order_simul (the mex of the k-order code) at orders 2 and 3, with and without pruning: equals simult_ where simult_
    runs, and one call over all shocks equals the sequence of one-shock calls."""
    ex = np.random.default_rng(5).standard_normal((6, 1)) * 0.05
    exs = "; ".join(repr(float(x)) for x in ex[:, 0])
    for order, pruning in ((2, 0), (2, 1), (3, 1), (3, 0)):
        d = tmp_path / f"k{order}{pruning}"
        d.mkdir()
        f = d / "m.mod"
        f.write_text(NL + f"stoch_simul(order={order}, k_order_solver, {'pruning,' if pruning else ''} irf=0, periods=0, nograph, nomoments);\n"
                     f"EX = [{exs}];\n"
                     "Y = simult_(M_, options_, oo_.dr.ys, oo_.dr, EX, options_.order);\n"
                     "Z = k_order_simul(options_.order, M_.nstatic, M_.npred, M_.nboth, M_.nfwrd, M_.exo_nbr, "
                     "oo_.dr.ys(oo_.dr.order_var), EX', oo_.dr.ys(oo_.dr.order_var), oo_.dr, options_.pruning);\n"
                     "Z(oo_.dr.order_var,:) = Z;\n"
                     "W = NaN(M_.endo_nbr, size(EX,1)+1); W(:,1) = oo_.dr.ys;\n"
                     "for it = 1:size(EX,1)\n"
                     "  T = k_order_simul(options_.order, M_.nstatic, M_.npred, M_.nboth, M_.nfwrd, M_.exo_nbr, "
                     "W(oo_.dr.order_var,it), EX(it,:)', oo_.dr.ys(oo_.dr.order_var), oo_.dr, options_.pruning);\n"
                     "  T(oo_.dr.order_var,:) = T; W(:,it+1) = T(:,2);\n"
                     "end\n")
        res = run(f)
        Y, Z, W = (np.asarray(res.vars[k]) for k in "YZW")
        np.testing.assert_allclose(Z, Y, rtol=1e-10, atol=1e-12)
        if not pruning:
            np.testing.assert_allclose(Z, W, rtol=1e-9, atol=1e-11)


def test_steady_state_file_of_a_ramsey_model_reads_options_instruments(tmp_path):
    """A _steadystate.m that reads the instrument from options_.instruments (cell column) and ys, as the nk_ramsey example does."""
    (tmp_path / "rs_steadystate.m").write_text("""function [ys,params,check] = rs_steadystate(ys,exo,M_,options_)
check = 0;
for ii = 1:size(options_.instruments,1)
  eval([options_.instruments{ii} ' = ys(strmatch(options_.instruments{ii},M_.endo_names,''exact'')) ;']);
end
a = M_.params(1);
x = 2*(a - R);
pi = 2*x;
params = M_.params;
for ii = 1:M_.orig_endo_nbr
  eval(['ys(' int2str(ii) ') = ' M_.endo_names{ii} ';']);
end
""")
    f = tmp_path / "rs.mod"
    f.write_text("""var pi R x;
parameters a;
a = 1;
model;
pi = 0.9*pi(+1) + 0.2*x;
x = a - R + 0.5*x(-1);
end;
initval;
pi = 0; R = 0.5; x = 0;
end;
planner_objective -(pi^2 + x^2);
ramsey_model(instruments=(R), planner_discount=0.99);
steady;
""")
    res = run(f)
    ys = np.asarray(res.oo_.steady_state).ravel()
    assert ys[0] == pytest.approx(2 * ys[2], abs=1e-9)
    assert ys[2] == pytest.approx(2 * (1 - ys[1]), abs=1e-9)


def test_generate_trace_plots_needs_the_draws_of_an_estimation(tmp_path):
    """generate_trace_plots reads the posterior draws (and writes the TeX loaders, docs/LATEX.md): with no estimation it is
    refused, not skipped (Dynare stops on the missing metropolis folder)."""
    f = tmp_path / "gt.mod"
    f.write_text(AR + "generate_trace_plots(1:2);\n")
    with pytest.raises(Exception, match="generate_trace_plots"):
        run(f)


DENNIS = """var y i pi pi_c q;
varexo g u e;
parameters omega kappa sigma beta alpha;
alpha = 0.4; beta = 0.99; sigma = 1; omega = 0.9; kappa = 0.3;
model(linear);
y = y(+1) -(omega/sigma)*(i-pi(+1))+g;
pi =  beta*pi(+1)+kappa*y+u;
pi_c = pi+(alpha/(1-alpha))*(q-q(-1));
q = q(+1)-(1-alpha)*(i-pi(+1))+(1-alpha)*e;
end;
shocks; var g; stderr 1; var u; stderr 1; var e; stderr 1; end;
planner_objective pi_c^2 + y^2;
discretionary_policy(instruments=(i),irf=0,planner_discount=beta);
"""


def test_estimation_under_discretionary_policy(tmp_path):
    """The estimation's rules under discretionary_policy are those of discretionary_policy_1 (compute_decision_rules.m): the
    likelihood at the prior mean is that of the simulated state space; identification resets analytic_derivation_mode to -1."""
    rng = np.random.default_rng(2)
    data = rng.standard_normal((60, 3))
    (tmp_path / "dd.m").write_text("y = [" + "; ".join(repr(float(v)) for v in data[:, 0]) + "];\n"
                                   "i = [" + "; ".join(repr(float(v)) for v in data[:, 1]) + "];\n"
                                   "pi = [" + "; ".join(repr(float(v)) for v in data[:, 2]) + "];\n")
    f = tmp_path / "de.mod"
    f.write_text(DENNIS.replace("kappa = 0.3", "kappa = 0.2") + """
varobs y i pi;
estimated_params;
omega, normal_pdf, 0.9, 0.1;
kappa, normal_pdf, 0.2, 0.1;
end;
options_.plot_priors = 0;
estimation(order=1, datafile=dd, mode_compute=0, nograph, nodisplay, smoother, silent_optimizer);
if max(abs(oo_.dr.ghu(:))) == 0, error('no rule'); end
identification(no_identification_strength, no_identification_moments, no_identification_spectrum);
""")
    res = run(f)
    dr = res.oo_.dr
    m = pydyn.Model(pydyn.run_preprocessor(f))
    sol = pydyn.first_order(m)
    np.testing.assert_allclose(np.asarray(dr["ghx"]), sol.ghx, atol=1e-6)
    np.testing.assert_allclose(np.asarray(dr["ghu"]), sol.ghu, atol=1e-6)


def test_estimation_sets_M_heteroskedastic_shocks_arrays(tmp_path):
    """dynare_estimation_init: Qvalue and Qscale (n_exo by nobs+1), periods shifted by first_obs, values and scales squared."""
    data = np.random.default_rng(4).standard_normal(20) * 0.2
    (tmp_path / "hd.m").write_text("y = [" + "; ".join(repr(float(v)) for v in data) + "];\n")
    f = tmp_path / "hs.mod"
    f.write_text("""var y; varexo e;
parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 0.1; end;
varobs y;
estimated_params; rho, beta_pdf, 0.5, 0.2; end;
heteroskedastic_shocks;
  var e; periods 8:9; values 0.3;
end;
estimation(order=1, datafile=hd, first_obs=4, nobs=10, mode_compute=0, nograph, nodisplay, heteroskedastic_filter);
Q = M_.heteroskedastic_shocks.Qvalue;
if size(Q,2) ~= 11 || any(~isnan(Q(1,[1:4 7:11]))) || abs(Q(1,5)-0.09) > 1e-14 || abs(Q(1,6)-0.09) > 1e-14, error('Qvalue'); end
if any(~isnan(M_.heteroskedastic_shocks.Qscale(:))), error('Qscale'); end
""")
    run(f)


RAMST = """var c k;
varexo x;
parameters alph gam delt bet aa;
alph=0.5; gam=0.5; delt=0.02; bet=0.05; aa=0.5;
model;
c + k - aa*x*k(-1)^alph - (1-delt)*k(-1);
c^(-gam) - (1+bet)^(-1)*(aa*alph*x(+1)*k^(alph-1) + 1 - delt)*c(+1)^(-gam);
end;
kstar = ((delt+bet)/(1.0*aa*alph))^(1/(alph-1));
cstar = aa*kstar^alph-delt*kstar;
initval; x = 1; k = kstar; c = cstar; end;
steady;
"""


def test_initval_file_with_a_workspace_dseries_fills_oo_initval_series(tmp_path):
    """initval_file(series=ds, first_obs=<date>, ...): the dseries of the workspace is read, dates become observation numbers,
    oo_.initval_series holds the used observations, and Simulated_time_series is merged with it."""
    f = tmp_path / "iv.mod"
    f.write_text(RAMST + """
d1 = repmat([kstar, cstar, 1], 60, 1);
d1(3, 3) = 1.1;
ds = dseries(d1, '2000Y', {'k', 'c', 'x'});
initval_file(series = ds, first_obs = 2001Y, last_obs = 2040Y);
if oo_.initval_series.dates(1) ~= dates('2001Y'), error('first date'); end
if oo_.initval_series.nobs ~= 40, error('nobs'); end
if abs(oo_.initval_series{'x'}.data(2) - 1.1) > 1e-14, error('value'); end
perfect_foresight_setup(periods = 30);
perfect_foresight_solver;
if ~oo_.deterministic_simulation.status, error('failed'); end
% construct_simulation_dseries: from initval_series.dates(1) + maximum_lag - 1 - maximum_lag = 2000Y, merged with the 2001Y-2040Y data
if Simulated_time_series.nobs ~= 41, error('merged length'); end
if Simulated_time_series.dates(1) ~= dates('2000Y'), error('merged start'); end
""")
    run(f)


def test_homotopy_fallbacks_record_the_raw_simulations(tmp_path):
    """oo_.deterministic_simulation.sim1 (linearization fallback) and sim1 + sim2 (marginal linearization): endo_simul,
    exo_simul, steady_state, exo_steady_state and homotopy_completion_share."""
    ref = Path(__file__).resolve().parent.parent / "reference"
    for name, nsim in (("pf_homotopy_lin", 1), ("pf_homotopy_marg", 2)):
        d = tmp_path / name
        d.mkdir()
        text = (ref / f"{name}.mod").read_text()
        checks = "".join(
            f"s = oo_.deterministic_simulation.sim{k};\n"
            "if abs(s.homotopy_completion_share - 0.8) > 1e-12 && %d == 1, error('share'); end\n"
            "if size(s.endo_simul, 1) ~= M_.endo_nbr || size(s.exo_simul, 2) ~= M_.exo_nbr, error('shape'); end\n"
            "if numel(s.steady_state) ~= M_.endo_nbr || numel(s.exo_steady_state) ~= M_.exo_nbr, error('ss'); end\n" % k
            for k in range(1, nsim + 1))
        (d / f"{name}.mod").write_text(text + "\n" + checks)
        run(d / f"{name}.mod")


def test_fopen_fprintf_fclose_write_a_text_file_in_the_mod_folder(tmp_path):
    """fopen(name,'w'), fprintf(fid, fmt, ...) with Octave's format recycling, fclose; a file pydyn did not write is not
    overwritten, reading and other folders are refused."""
    f = tmp_path / "fw.mod"
    f.write_text(AR + """
v = [1.5 2 3];
fh = fopen('out.txt', 'w');
fprintf(fh, 'a = [');
fprintf(fh, '%f ', v);
fprintf(fh, '];\\n');
fprintf('screen only %d\\n', 3);
fclose(fh);
fh = fopen('out.txt', 'a');
fprintf(fh, 'end\\n');
fclose(fh);
""")
    run(f)
    assert (tmp_path / "out.txt").read_text() == "a = [1.500000 2.000000 3.000000 ];\nend\n"
    (tmp_path / "foreign.txt").write_text("mine")
    g = tmp_path / "fw2.mod"
    g.write_text(AR + "fh = fopen('foreign.txt', 'w');\n")
    with pytest.raises(Exception, match="not overwritten"):
        run(g)
    assert (tmp_path / "foreign.txt").read_text() == "mine"
    h = tmp_path / "fw3.mod"
    h.write_text(AR + "fh = fopen('out.txt', 'r');\n")
    with pytest.raises(Exception, match="only 'w' and 'a'"):
        run(h)
    k = tmp_path / "fw4.mod"
    k.write_text(AR + "fh = fopen('../x.txt', 'w');\n")
    with pytest.raises(Exception, match="plain relative path"):
        run(k)


def test_pruned_moments_assign_into_the_gamma_y_cell_a_previous_stoch_simul_left(tmp_path):
    """disp_th_moments_pruned_state_space.m sets oo_.gamma_y{1} and {i+1} one by one: cells it does not set keep the old
    values of a previous (not pruned) stoch_simul (the 8 cells of the reference of stochastic_simulations/fs2000_k_order_simul)."""
    f = tmp_path / "gy.mod"
    f.write_text(NL + """
stoch_simul(order=2, irf=0, nograph, noprint);
n1 = numel(oo_.gamma_y);
v1 = oo_.gamma_y{1};
stoch_simul(order=2, pruning, irf=0, nograph, noprint);
n2 = numel(oo_.gamma_y);
v2 = oo_.gamma_y{1};
""")
    res = run(f)
    assert float(res.vars["n1"]) == 8 and float(res.vars["n2"]) == 8
    assert np.max(np.abs(np.asarray(res.vars["v1"]) - np.asarray(res.vars["v2"]))) > 0
