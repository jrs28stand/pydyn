"""The Dynare-bug registry, its anchors in docs/DYNARE_BUGS.md, and the DynareBugWarning at every ``replicate_dynare_bugs`` branch point."""
import ast
import io
import re
import tokenize
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import dynare_bugs as DB
from pydyn.octave_rng import OctaveRandom

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "pydyn"
FLAG_NAMES = {"replicate_dynare_bugs", "_replicate_dynare_bugs", "replicate_bugs", "compat", "ss_presample_bug"}
COND = {"if", "and", "or", "not", "else"}
#: flag lines that only move the flag around or give it a default, never choose between the paths
PLUMBING = {
    # hand the flag on to the report object, whose write and compile call dynare_bug
    ("sur.py", "rep = report if report is not None else Report(replicate_dynare_bugs=replicate_dynare_bugs)"),
    ("sur.py", "replicate = replicate_dynare_bugs or rep._replicate"),
    ("host.py", "create_sur_report(sur, Report(files=ModFiles(ws), replicate_dynare_bugs=replicates(ws)) if sur else None)"),
    # behaviours of Dynare awaiting a ruling: kept in both modes behind a module's AS_DYNARE set, not registered bugs
    # dseries: the model in the workspace carries the flag
    ("dseries.py", 'return bool(getattr(getattr(HOST, "model", None), "_replicate_dynare_bugs", False))'),
    # periodic solutions (noted bug pkf-cycle-two-states, no corrected path): pydyn's warning and option are not under replicate
    ("occbin_estimation.py", 'if getattr(self.model, "_replicate_dynare_bugs", False):'),
    ("occbin_filter.py", 'if v != "dynare" and getattr(model, "_replicate_dynare_bugs", False):'),
    ("occbin_filter.py", 'if not len(periods) or getattr(model, "_replicate_dynare_bugs", False) or model.__dict__.get(key):'),
    # partial information: Dynare's filter algorithm goes with the flag, the cases where results differ call dynare_bug; the warning about
    # loglinear is given by _pcl_resol
    ("results_pinfo.py", "dynare = replicate and (added is None or bool(np.all(added > 0)))"),
    ("results_pinfo.py", "if added is None and not declared and (replicate or not all_observed):"),
    ("results_oo.py", 'if not (self.opt_flag("partial_information") and getattr(self.model, "_replicate_dynare_bugs", False)):   # (stoch_simul.m skips it there)'),
    ("perturbation.py", 'if so.get("partial_information") and "_replicate_dynare_bugs" not in model.__dict__:                 # (set by pydyn.dynare())'),
    ("results_pinfo.py", 'old = self.oo_.get("autocorr") if getattr(m, "_replicate_dynare_bugs", False) else None'),     # as in results_oo.py
    ("nonlinear_estimation.py", 'if getattr(model, "_replicate_dynare_bugs", False):'),      # refusals of Dynare (_refuse_as_dynare)
    ("korder.py", "if replicate_bugs is None:"),
    # corrected without a warning (owner's ruling): stale cells of oo_.autocorr, noprint left on by prior irfs
    ("results_oo.py", 'old = self.oo_.get("autocorr") if getattr(m, "_replicate_dynare_bugs", False) else None'),
    ("results_prior.py", 'if want_irfs and not want_moments and getattr(m, "_replicate_dynare_bugs", False):'),
    # hands the flag to the reduction's solver, which calls dynare_bug
    ("perturbation.py", 'reduction.setdefault("replicate", getattr(model, "_replicate_dynare_bugs", False))'),
    ("results_oo.py", 'spec["replicate"] = bool(getattr(self.model, "_replicate_dynare_bugs", False))      # a logarithmic reduction without solution'),
    # what M_.sigma_e_is_diagonal and options_.logged_steady_state show; the computations that go by them call dynare_bug
    ("results.py", 'self.set_M("sigma_e_is_diagonal", np.bool_(m._sigma_e_flag if getattr(m, "_replicate_dynare_bugs", False) else diagonal))'),
    ("results_oo.py", 'if not getattr(self.model, "_replicate_dynare_bugs", False):                  # bookkeeping of the flag only'),
    ("results_est.py", "mean = 0.0 if rep else np.zeros(npar)"),
    ("results_oo.py", 'spec["check"] = bool(kind == "cycle" and getattr(self.model, "_replicate_dynare_bugs", False))'),
    # hands the flag to the derivatives of the decision rules, which call dynare_bug
    ("identification.py", 'mode=-2 if numerical else 0, replicate_dynare_bugs=bool(getattr(m, "_replicate_dynare_bugs", False)))'),
    ("identification.py", 'bool(getattr(model, "_replicate_dynare_bugs", False)), system=not opts["no_identification_spectrum"])'),
    ("identification.py", 'system=False if flag == 1 else "only", replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))'),
    # the way without the state space, for the corrected moments only: it names the mistakes itself
    ("pruned_octave.py", 'if order > 1 and (len(indx) >= _SMALL.get(order, 0) if derivs is not None else not system) and not only and not replicate_dynare_bugs and _rl.regroup():'),
    # pydyn's own early stop before an estimation (no Dynare behaviour behind it): replicate runs are left as they were
    ("results_est.py", 'if not (searches or chains) or getattr(m, "_replicate_dynare_bugs", False):'),
    # Dynare's refusal of a filter without measurement errors, which pydyn's nlkf does not need
    ("results_post.py", 'if n < len(est.varobs) and (filt != "nlkf" or getattr(self.model, "_replicate_dynare_bugs", False)):'),
    # hands the rule to the compiled solver; curb_note calls dynare_bug where the two rules have differed
    ("occbin_kernel.py", 'return 0 if not on else 2 if getattr(ob.model, "_replicate_dynare_bugs", False) else 1'),
    # a tolerance for equal likelihoods (rounding), agreed with JDyn; not a bug with a corrected version
    ("occbin_filter.py", 'self.tie = 0.0 if _rl.exact() or getattr(ob.model, "_replicate_dynare_bugs", False) else TIE'),
    # only what a warning says
    ("results_fd.py", "if not replicate:                                # (Dynare's zeros are taken)"),
    ("results_fd.py", 'trends = (np.any(res.TrendCoeffs) or res.options.get("prefilter")) and getattr(self.model, "_replicate_dynare_bugs", False)'),
    # not a bug with a corrected version: Dynare does not see that the particles of the online sampler have collapsed
    ("online.py", "if not rep:"),
    # a refusal of the corrected likelihood (heteroskedastic-filter-ignored); Dynare goes on
    ("occbin_estimation.py", "if outside and not replicate:"),
    # not bugs with a corrected version: options Dynare has at order 1 only (pydyn.nonlinear_options warns with a message of its own)
    ("nonlinear_options.py", "if replicate and stop:"),
    ("nonlinear_options.py", '"It is ignored here too (replicate_dynare_bugs)." if replicate else'),
    ("nonlinear_options.py", "on[name] = not replicate"),
    # which options the refusal of smoother and forecast names; the block itself is ignored through dynare_bug (initial-state-block-ignored)
    ("nonlinear_options.py", 'self.names = [k for k in on if on[k]] + ["filter_initial_state"] * (self.initial_state and not replicate)'),
    # the same for the endogenous prior at order 1 (EndogenousPriorNote)
    # whether chains may run in processes: the numbers are the same, only the order of the chains is decided here
    ("stopped_chains.py", 'if (getattr(est, "global_rng", None) is not None and getattr(est.model, "_replicate_dynare_bugs", False)'),
    # a setting of pydyn (max_rule_size), not a registered bug: owner's ruling of 30 December 2026
    ("occbin.py", 'if np.isinf(self.max_rule_size) or getattr(self.model, "_replicate_dynare_bugs", False):'),
    ("estimation.py", 'if o["conditional_likelihood"] and replicate:'),
    ("estimation.py", '+ ("It is ignored here too (replicate_dynare_bugs)." if replicate else "pydyn adds the prior to the posterior."),'),
    ("estimation.py", '"" if ep.replicate else " (endogenous_prior_finite_sample = true allows them)"))'),
}


def _calls():
    """(file, bug id) of every ``dynare_bug("<id>", ...)`` call in the package."""
    out = []
    for f in sorted(PKG.rglob("*.py")):
        if f.name == "dynare_bugs.py":
            continue
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "dynare_bug":
                out.append((f.name, n.args[0].value, n.lineno))
    return out


def test_registry_has_a_readme_anchor_each():
    readme = (ROOT / "docs" / "DYNARE_BUGS.md").read_text()
    assert "Dynare bugs pydyn corrects" in readme
    for b in DB.BUGS.values():
        assert b.id in b.anchor and b.title and "\n" not in b.title
        assert f'<a id="{b.anchor}"></a>' in readme, b.id
    anchors = re.findall(r'<a id="(dynare-bug-[^"]+)"></a>', readme)
    assert sorted(anchors) == sorted(b.anchor for b in DB.BUGS.values())      # no undocumented or unregistered section


def test_every_registered_bug_has_a_call_site_and_every_call_site_is_registered():
    calls = _calls()
    # a noted bug (no corrected path, no replicate switch) has no call site: it never warns
    assert {c[1] for c in calls} == {k for k, b in DB.BUGS.items() if not b.noted}
    assert len(calls) >= len(DB.BUGS) - sum(b.noted for b in DB.BUGS.values())


def test_every_replicate_branch_point_goes_through_the_helper():
    bad = []
    for f in sorted(PKG.rglob("*.py")):
        if f.name == "dynare_bugs.py":
            continue
        src = f.read_text()
        tree = ast.parse(src)
        names = set(FLAG_NAMES)
        for n in ast.walk(tree):                                  # aliases: x = <something with the flag>
            if isinstance(n, ast.Assign):
                has = any((isinstance(m, ast.Name) and m.id in FLAG_NAMES) or (isinstance(m, ast.Attribute) and m.attr in FLAG_NAMES)
                          or (isinstance(m, ast.Constant) and m.value in FLAG_NAMES) for m in ast.walk(n.value))
                only_flag = all(getattr(m.func, "id", None) in ("bool", "getattr") for m in ast.walk(n.value) if isinstance(m, ast.Call))
                if has and only_flag:
                    names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        lines = src.splitlines()
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        by_line = {}
        for t in toks:
            by_line.setdefault(t.start[0], []).append(t)
        for lineno, ts in by_line.items():
            used = [t for t in ts if (t.type == tokenize.NAME and t.string in names) or
                    (t.type == tokenize.STRING and t.string.strip("'\"") in FLAG_NAMES)]
            if not used or not any(t.type == tokenize.NAME and t.string in COND for t in ts):
                continue
            text = lines[lineno - 1].strip()
            if "dynare_bug(" in text or (f.name, text) in PLUMBING:
                continue
            # a multi-line condition: the helper call may be on the neighbouring physical lines of the same statement
            if any("dynare_bug(" in lines[k] for k in range(max(0, lineno - 3), min(len(lines), lineno + 2))):
                continue
            bad.append(f"{f.name}:{lineno}: {text}")
    assert not bad, "replicate branch points that bypass dynare_bug():\n" + "\n".join(bad)


def test_the_plumbing_allowlist_has_no_stale_entry():
    for fname, text in PLUMBING:
        files = list(PKG.rglob(fname))                              # the optional parts have files of the same name (bugs.py)
        assert files and any(l.strip() == text for f in files for l in f.read_text().splitlines()), (fname, text)


def test_warning_is_exported_and_filterable():
    assert pydyn.DynareBugWarning is DB.DynareBugWarning and issubclass(DB.DynareBugWarning, UserWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=pydyn.DynareBugWarning)
        with DB.run_scope():
            DB.dynare_bug("simpsa-contraction", False)


def test_helper_returns_the_flag_and_warns_once_per_run():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for _ in range(2):
            with DB.run_scope():
                assert DB.dynare_bug("simpsa-contraction", False) is False
                assert DB.dynare_bug("simpsa-contraction", False) is False
    assert len(w) == 2                                            # once per run, not per call
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with DB.run_scope():
            assert DB.dynare_bug("simpsa-contraction", True) is True
    assert len(w) == 1 and "REPRODUCING" in str(w[0].message)


def test_warning_obeys_the_users_filters_inside_silenced_numerical_blocks():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with DB.run_scope():
            with warnings.catch_warnings():            # what pydyn does around many numerical calls
                warnings.simplefilter("ignore")
                DB.dynare_bug("simpsa-contraction", False)
    assert len(w) == 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=pydyn.DynareBugWarning)
        with DB.run_scope():
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                DB.dynare_bug("simpsa-contraction", False)
    assert not w


def _bug_warnings(w):
    return [x for x in w if issubclass(x.category, pydyn.DynareBugWarning)]


def _check_text(msg, bug_id, replicate):
    b = DB.BUGS[bug_id]
    assert b.title in msg and f"#{b.anchor}" in msg and "docs/DYNARE_BUGS.md" in msg and "believed Dynare 7.2 bug" in msg
    if replicate:
        assert "REPRODUCING" in msg and "leave replicate_dynare_bugs out" in msg
    else:
        assert "corrected behaviour (the default)" in msg and "replicate_dynare_bugs=True" in msg and "REPRODUCING" not in msg


def _tf4(x):
    return (100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2 + 3 * (x[2] - 0.7) ** 2 + (x[3] - 0.2) ** 4
            + 0.5 * x[0] * x[2] + (x[3] - x[2]) ** 2)


@pytest.mark.parametrize("rep", [False, True])
def test_simpsa_warns_once_per_call_in_both_modes(rep):
    from pydyn.simpsa import simpsa, simpsa_options
    o = simpsa_options({"verbosity": 0})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        simpsa(_tf4, np.array([-.5, .4, .3, .1]), -2 * np.ones(4), 2 * np.ones(4), o, OctaveRandom(0), replicate_dynare_bugs=rep)
    ws = _bug_warnings(w)
    assert len(ws) == 1                                           # hundreds of iterations, one warning
    _check_text(str(ws[0].message), "simpsa-contraction", rep)
    assert "pydyn.simpsa.simpsa(" in str(ws[0].message)


def test_simpsa_does_not_warn_without_a_multiple_contraction():
    from pydyn.simpsa import simpsa, simpsa_options
    o = simpsa_options({"verbosity": 0, "MaxIter": 1})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        simpsa(lambda x: float(np.sum(np.asarray(x) ** 2)), np.array([.5, .4]), -2 * np.ones(2), 2 * np.ones(2), o, OctaveRandom(0))
    assert not _bug_warnings(w)


A0 = np.array([[0.3, -0.1, 0], [0.05, 0.2, 0.1], [0, 0.1, 0.25]])
A1 = -np.array([[2, 0.2, 0], [0.1, 2.2, 0.3], [0, 0.1, 1.9]])
A2 = np.array([[0.4, 0.1, 0], [0, 0.35, 0.05], [0.1, 0, 0.3]])


def _cycle(scale, check):
    from pydyn.perturbation import BlanchardKahnError, solve_linear_re
    red = dict(kind="cycle", tol=1e-7, maxiter=100, check=check, dynare_call=True)
    args = (scale * A0, scale * A1, scale * A2, np.ones((3, 1)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with DB.run_scope():
            try:
                solve_linear_re(*args, lead_lag_incidence=np.ones((3, 3)), reduction=red)
            except BlanchardKahnError:
                pass
    return _bug_warnings(w)


def test_cycle_reduction_check_warns_only_on_a_badly_scaled_model():
    ws = _cycle(1e11, False)
    assert len(ws) == 1
    _check_text(str(ws[0].message), "cycle-reduction-check", False)
    ws = _cycle(1e11, True)
    assert len(ws) == 1
    _check_text(str(ws[0].message), "cycle-reduction-check", True)
    assert _cycle(1.0, False) == [] and _cycle(1.0, True) == []        # the bug does not affect this run


@pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")
@pytest.mark.octave_exact
def test_particle_order_4_warns_once_per_dynare_run(tmp_path):
    from test_higher_order import _particle_model
    mod = _particle_model(tmp_path, 4, ",filter_algorithm=sis")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(mod)
        first = _bug_warnings(w)
        pydyn.dynare(mod)                                          # a new run warns again
        assert len(_bug_warnings(w)) == 2
    assert len(first) == 1
    _check_text(str(first[0].message), "particle-iterate-law-of-motion", False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(pydyn.ResultsError):
            pydyn.dynare(mod, replicate_dynare_bugs=True)
    ws = _bug_warnings(w)
    assert len(ws) == 1
    _check_text(str(ws[0].message), "particle-iterate-law-of-motion", True)


@pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")
@pytest.mark.octave_exact
def test_particle_order_2_does_not_reach_the_bug(tmp_path):
    """At order 2 the particle filter does not go through iterate_law_of_motion.m's order-4 shock bug. With the default
    nonlinear_filter_initialization=1, Dynare 7.2 (Octave 8.4) stops in initial_estimation_checks on this model (info 201:
    the Lyapunov covariance of the states is singular, smallest eigenvalue about 1e-20, and Octave's chol rejects it), so the
    run uses nonlinear_filter_initialization=2; the likelihood at the initial values is Octave's to the last bit."""
    from test_higher_order import _particle_model
    mod = _particle_model(tmp_path, 2, ",filter_algorithm=sis,nonlinear_filter_initialization=2")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(mod, replicate_dynare_bugs=True)
    assert not _bug_warnings(w)
    lik = float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0])
    assert lik == -361.51958684487676                                  # Octave 8.4, Dynare 7.2


@pytest.mark.skipif(not pydyn.korder.have_mex(), reason="k-order library with Dynare's MEX files not built")
@pytest.mark.octave_exact
def test_particle_order_2_default_initialization_stops_as_dynare(tmp_path):
    """The same model with nonlinear_filter_initialization=1: Octave's chol rejects the singular state covariance and Dynare
    stops (info 201). In Octave mode pydyn does too (numpy's Cholesky can accept the matrix on the default path)."""
    from test_higher_order import _particle_model
    mod = _particle_model(tmp_path, 2, ",filter_algorithm=sis")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(pydyn.ResultsError, match="initial_estimation_checks:: Particle Filter: Initial covariance of the "
                                                     "states is not positive definite"):
            pydyn.dynare(mod, replicate_dynare_bugs=True)
    with warnings.catch_warnings(record=True) as w:                 # corrected: a singular initial covariance is legitimate
        warnings.simplefilter("always")
        r = pydyn.dynare(mod)
    assert [str(x.message) for x in _bug_warnings(w) if "nonlinear-singular-initial-covariance" in str(x.message)]
    assert np.isfinite(float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0]))


def test_initial_guess_redraw_picks_the_default_entries():
    """backward-initial-guess-redraw: dynare_solve.m redraws find(x), the non-zero entries; pydyn the zero and non-finite ones."""
    from pydyn.steady import _redraw_index
    y0 = np.array([1.5, 0.0, np.nan, 2.0, 0.0])
    with pytest.warns(pydyn.DynareBugWarning, match="backward-initial-guess-redraw"):
        assert list(_redraw_index(y0, False, DB.Run())) == [1, 2, 4]
    with pytest.warns(pydyn.DynareBugWarning, match="backward-initial-guess-redraw"):
        assert list(_redraw_index(y0, True, DB.Run())) == [0, 2, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", pydyn.DynareBugWarning)       # the rules agree: no warning
        assert list(_redraw_index(np.zeros(3), False, DB.Run())) == [0, 1, 2]
        assert list(_redraw_index(np.ones(3), False, DB.Run())) == [0, 1, 2]
        # Octave: any([0; NaN]) is false, so dynare_solve.m takes the branch that redraws everything
        assert list(_redraw_index(np.array([0.0, np.nan]), False, DB.Run())) == [0, 1]


def test_initial_guess_redraw_keeps_the_users_values_in_a_solve():
    """A guess with a log(0) entry: the corrected rule redraws only that entry and keeps the user's other values."""
    from pydyn.steady import dynare_solve

    def fun(x):
        with np.errstate(all="ignore"):
            f = np.array([np.log(x[0]) - 1.0, x[1] - 3.0])
            j = np.array([[1.0 / x[0], 0.0], [0.0, 1.0]])
        return f, j
    with pytest.warns(pydyn.DynareBugWarning, match="backward-initial-guess-redraw"):
        x, err, restarted = dynare_solve(fun, np.array([0.0, 3.0]), 1e-10, 1e-10, 50, 4, run=DB.Run())
    assert restarted and not err and abs(x[0] - np.e) < 1e-8 and x[1] == 3.0


def test_numgrad5_restores_x_unless_replicating():
    """numgrad5_.m (NumgradAlgorithm 15) leaves x(i) at xiold-2h: later coordinates are differentiated at a shifted point."""
    from pydyn.estimation import _csm_numgrad
    A = np.array([[2.0, 0.7, 0.3], [0.7, 1.5, 0.4], [0.3, 0.4, 1.0]])
    f = lambda x: float(0.5 * x @ A @ x + 0.1 * x[0] * x[1] * x[2])
    x = np.array([0.3, -0.2, 0.5])
    h = 1e-3
    exact = A @ x + 0.1 * np.array([x[1] * x[2], x[0] * x[2], x[0] * x[1]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g, _, nev = _csm_numgrad(f, f(x), x, 15, h, replicate_dynare_bugs=False)
    assert np.max(np.abs(g - exact)) < 1e-8 and nev == 12
    bw = [str(m.message) for m in w if issubclass(m.category, DB.DynareBugWarning)]
    assert bw and all("corrected behaviour" in t for t in bw)          # outside a run: once per call site hit; inside a run: once per run
    with pytest.warns(DB.DynareBugWarning, match="REPRODUCING"):
        gr, _, _ = _csm_numgrad(f, f(x), x, 15, h, replicate_dynare_bugs=True)
    assert abs(gr[0] - exact[0]) < 1e-8 and np.max(np.abs(gr[1:] - exact[1:])) > 1e-3     # shifted by -2h: O(h) error
    # replicate = the same loop with x left at xiold-2h by hand
    xs = x.copy(); ref = np.zeros(3)
    for i in range(3):
        xi = xs[i]; vals = []
        for d in (h, -h, 2 * h, -2 * h):
            xs[i] = xi + d; vals.append(f(xs))
        ref[i] = (8 * (vals[0] - vals[1]) + vals[3] - vals[2]) / (12 * h)
    np.testing.assert_array_equal(gr, ref)
    # the other methods never had the bug and never warn
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _csm_numgrad(f, f(x), x, 5, h, replicate_dynare_bugs=True)
    assert not [m for m in w if issubclass(m.category, DB.DynareBugWarning)]
