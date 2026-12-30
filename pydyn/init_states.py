"""Estimated initial states (``estimate_initial_states_endogenous_prior``): the routines of Dynare 7.2's estimation folder that
act on the 'init <variable>' parameters, ported statement for statement.

* ``get_pstar.m``                       -> :meth:`InitStates.get_pstar`
* ``set_init_state.m``                  -> :meth:`InitStates.set_init_state`
* ``draw_init_state_from_smoother.m``   -> :meth:`InitStates.draw`
* the initial-state branches of ``slice_sampler.m`` are in :func:`pydyn.samplers.slice_iteration` (they call this object)

All vectors over the states are in the order of ``dr.state_var`` (declaration indices in decision-rule order), which is also
the order of the 'init ' parameters in ``xparam1`` and of ``bayestopt_.mf0`` in the restricted state vector.  Only the entries
of Dynare's full-size vectors (``alphahat0``, ``state_uncertainty0``, ``a``) that are indexed through
``dr.restrict_var_list(bayestopt_.mf0)`` are ever used, so only those are kept.  In Octave mode (``reflapack.exact()``) the
matrix operations are Octave's own (dgesvd, dgemm / dgemv, LU solves); otherwise numpy's."""
from __future__ import annotations

import math

import numpy as np

from . import reflapack as _rl
from .dynare_bugs import dynare_bug

__all__ = ["InitStates", "InitStateError"]


class InitStateError(Exception):
    pass


def _log(x):
    """Octave's ``log`` (the C library's) in Octave mode, numpy's otherwise."""
    return _rl.log(x) if _rl.exact() else np.log(np.asarray(x, float))


def _exp(x):
    return _rl.exp(x) if _rl.exact() else np.exp(np.asarray(x, float))


class InitStates:
    """The estimated initial states of one sampler run.

    ``est``: the :class:`~pydyn.estimation.Estimation`; ``kernel_bounds`` (``BoundsInfo``, the bounds the posterior kernel and
    ``check_bounds_and_definiteness_estimation`` use) and ``sampler_bounds`` (``sampler_options.bounds``): ``(lb, ub)`` pairs."""

    def __init__(self, est, kernel_bounds, sampler_bounds, fast_rejection=False, replicate_bugs=False, rotated_draws=False):
        o = est.options
        self.est = est
        self.mlb, self.mub = (np.asarray(kernel_bounds[0], float), np.asarray(kernel_bounds[1], float))
        self.slb, self.sub = (np.asarray(sampler_bounds[0], float), np.asarray(sampler_bounds[1], float))
        self.state_var = np.asarray(est._state_var, int)
        self.mf0 = np.asarray(est._restrict_columns, int)
        ni = len(est._groups["i"])
        self.index = np.arange(est._i_offset, est._i_offset + ni)            # index_init_state (IB), 0-based
        self.kalman_tol = float(o["kalman_tol"])
        self.eps = np.finfo(float).eps
        self.loglinear = bool(o["loglinear"])
        self.fast_rejection = bool(fast_rejection)          # sampler option fast_likelihood_evaluation_for_rejection
        self.replicate_bugs = bool(replicate_bugs)
        self.rotated_draws = bool(rotated_draws)            # sampler option draw_init_state_with_rotated_slice
        # OccBin's piecewise Kalman filter is the likelihood (options_.occbin.likelihood.status)
        self.occbin = bool(getattr(est, "uses_piecewise_kalman_filter", lambda: False)())
        self.last_occbin_smoother = None
        self._tied = False
        self.saw_untied = False                             # a solved point without a tie (pydyn.samplers: chains in processes)
        self.last_draw = None                               # the corrected draw's last call: proposals and acceptances by kind
        self.n_calls = {"pstar": 0, "set_init_state": 0, "draw": 0, "smoother": 0}

    # ------------------------------------------------------------------ pieces of Dynare's workspace
    def _svd(self, S):
        if _rl.exact():
            U, sv, _ = _rl.svd_full(S)
            return U, sv
        U, sv, _ = np.linalg.svd(S)
        return U, sv

    def _mtimes(self, A, B, ta=False):
        if _rl.exact():
            return _rl.mtimes(A, B, ta=ta)
        A = np.asarray(A, float)
        return (A.T if ta else A) @ np.asarray(B, float)

    def ys_of(self, theta):
        """``evaluate_steady_state`` at the parameters of ``theta`` (``set_all_parameters`` first)."""
        from .perturbation import BlanchardKahnError
        from .steady import steady_state
        est = self.est
        try:
            return np.asarray(est.solve(np.asarray(theta, float))[0], float)
        except BlanchardKahnError:
            return np.asarray(steady_state(est.model, est.model_params(np.asarray(theta, float)))[0], float)

    def _info(self, theta):
        """``check_bounds_and_definiteness_estimation.m``, then ``dynare_resolve(..., 'restrict')``: ``(Q, ys, T, R, info)``."""
        from .estimation import _ispd, _consistent_covariances
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        est = self.est
        x = np.asarray(theta, float)
        if np.any(x < self.mlb):
            return None, None, None, None, 41
        if np.any(x > self.mub):
            return None, None, None, None, 42
        Q, Hm = est.covariances(x)
        if est._groups["cx"] and not _ispd(Q[np.ix_(est._Q_check, est._Q_check)]):
            return None, None, None, None, 43
        if (est._groups["cn"] or est._calibrated_cov_ME) and not _ispd(Hm[np.ix_(est._H_check, est._H_check)]):
            return None, None, None, None, 44
        if est._calibrated_cov_ME and not _consistent_covariances(Hm):
            return None, None, None, None, 72
        try:
            ys, G, Hs, _ = est.solve(x)
        except (SteadyStateError, BlanchardKahnError):
            return None, None, None, None, 1
        r = est._restrict
        T, R = G[np.ix_(r, r)], Hs[r, :]
        if not (np.all(np.isfinite(T)) and np.all(np.isfinite(R))):
            return None, None, None, None, 6
        return Q, np.asarray(ys, float), T, R, 0

    # ------------------------------------------------------------------ get_pstar.m (lik_init = 1)
    def get_pstar(self, theta):
        """``[Pstar, info] = get_pstar(xparam1, ...)`` with ``lik_init = 1``: the unconditional covariance of the restricted state
        vector (``lyapunov_solver``) or ``(None, info)``."""
        from . import kalman
        self.n_calls["pstar"] += 1
        Q, ys, T, R, info = self._info(theta)
        if info:
            return None, info
        try:
            return kalman.lyapunov_solver(self.est.model, T, R, Q, self.est.options), 0
        except kalman.LyapunovError as exc:
            raise InitStateError(str(exc)) from None

    # ------------------------------------------------------------------ set_init_state.m
    def set_init_state(self, xparam1, ys0):
        """``[xparam1, icheck] = set_init_state(xparam1, ys0, ...)``: projects the initial states on the null space of the
        unconditional state covariance; ``icheck`` is true only if ``xparam1`` was modified."""
        from . import kalman
        self.n_calls["set_init_state"] += 1
        x = np.array(xparam1, float)
        Q, ys, T, R, info = self._info(x)
        if info:
            return x, False                       # "error code is neither returned nor handled"
        try:
            Pstar = kalman.lyapunov_solver(self.est.model, T, R, Q, self.est.options)
        except kalman.LyapunovError as exc:
            raise InitStateError(str(exc)) from None
        mf0 = self.mf0
        P0 = Pstar[np.ix_(mf0, mf0)]
        UP, sv = self._svd(0.5 * (P0 + P0.T))
        isp = np.flatnonzero(sv > self.kalman_tol)
        dd = sv[isp]
        if dd.size == 0:
            raise InitStateError("index (_,1): out of bound; value 1 out of bound 0 (set_init_state.m: no singular value above "
                                 "kalman_tol)")
        isp = isp[:int(np.sum((dd / dd[0]) > self.eps))]
        n = len(sv)
        UPN = UP[:, len(isp):n]
        nn = UPN.shape[1]
        sv_ = self.state_var
        # a = get_init_state(zeros, ...) + dr.ys - ys0, restricted to the states (in decision-rule order)
        values = x[self.index]
        if self.loglinear:
            # get_init_state.m: log(values) - log(dr.ys), then + log(dr.ys) - log(ys0) (dr.ys, ys0 in levels)
            ysl, ys0l = _log(ys[sv_]), _log(ys0[sv_])
            a = ((_log(values) - ysl) + ysl) - ys0l
        else:
            a = ((values - ys[sv_]) + ys[sv_]) - ys0[sv_]
        if nn == 0:
            return x, False
        im = np.argmax(np.abs(UPN), axis=0)
        if len(np.unique(im)) < len(im):
            # make sure we identify as many states as the null singular values
            inn = np.full(nn, np.nan)
            for k in range(nn):
                tmp = int(np.argmax(np.abs(UPN[:, k])))
                if tmp not in inn:
                    inn[k] = tmp
                else:
                    order = np.argsort(np.abs(UPN[:, k]), kind="stable")
                    offset = 0
                    while True:
                        offset += 1
                        if offset >= len(order):
                            raise InitStateError("index out of bound in set_init_state.m (no free state left)")
                        cand = int(order[len(order) - 1 - offset])
                        if cand not in inn:
                            inn[k] = cand
                            break
            im = inn.astype(int)
        check = self._mtimes(UPN, a, ta=True).ravel()
        mycheck = np.max(np.abs(check))
        if not (mycheck > self.kalman_tol):
            return x, False
        ns = len(sv_)
        rest = np.setdiff1d(np.arange(ns), im)
        a1 = a.copy()
        A = UPN[im, :].T
        rhs = self._mtimes(UPN[rest, :], a[rest], ta=True).ravel()
        if _rl.exact():
            sol = _rl.mldivide(-A, rhs)
        else:
            sol = np.linalg.solve(-A, rhs)
        a1[im] = np.ravel(sol)
        # xparam1(IB) = exp(alphahat01(dr.state_var)).*dr.ys(dr.state_var) under loglinear
        x[self.index] = (_exp(a1) * ys[sv_]) if self.loglinear else a1 + ys[sv_]
        return x, True

    # ------------------------------------------------------------------ get_init_state_prior.m
    def get_init_state_prior(self, theta):
        """``[UP, XP] = get_init_state_prior(xparam1, ...)``: the eigenvectors (columns of ``UP``, the restricted states in the order of
        ``dr.state_var``) and the variances (``XP``, a vector) of the unconditional covariance of the states, the directions above
        ``kalman_tol`` only."""
        Pstar, info = self.get_pstar(theta)
        if info:
            raise InitStateError(f"get_init_state_prior.m: the model cannot be solved at the current draw (info {info}): its outputs "
                                 "are undefined")
        P0 = Pstar[np.ix_(self.mf0, self.mf0)]
        UP, sv = self._svd(0.5 * (P0 + P0.T))
        isp = np.flatnonzero(sv > self.kalman_tol)
        dd = sv[isp]
        if dd.size == 0:
            raise InitStateError("index (_,1): out of bound; value 1 out of bound 0 (get_init_state_prior.m: no singular value above "
                                 "kalman_tol)")
        isp = isp[:int(np.sum((dd / dd[0]) > self.eps))]
        return UP[:, isp], sv[isp]

    def rotated_draw(self, logpost, theta, lb, ub, r, rejection=None, rejection_penalty=10.0):
        """The end of ``slice_sampler.m`` with ``draw_init_state_with_rotated_slice``: the initial states are drawn by the rotated slice
        sampler along the eigenvectors of their unconditional covariance (three standard deviations as the step, the 1e-10 quantiles of
        the normal as the bounds), the other parameters fixed.  Returns ``(theta, fxsim, neval1)`` (``neval1``: the evaluations of the ``nslice`` directions)."""
        from .samplers import rotated_slice_iteration
        from .octave_specfun import norminv
        V, D = self.get_init_state_prior(theta)
        nslice = V.shape[1]
        V1 = np.zeros((len(theta), nslice))
        V1[self.index, :] = V                 # V(IS,:): the 'init' parameters are in the order of the restricted states
        sd = np.sqrt(D)
        WR = sd * 3
        rth = np.column_stack([[norminv(1e-10, 0.0, x) for x in sd], [norminv(1 - 1e-10, 0.0, x) for x in sd]])
        in_logs = self.loglinear and not dynare_bug("slice-loglinear-initial-states-in-levels", self.replicate_bugs)
        if in_logs:
            # the covariance and the density of the states are those of their logs: the logs move along the eigenvectors, which also
            # keeps the relations between tied states
            def levels(y):
                x = np.array(y, float)
                x[self.index] = _exp(x[self.index])
                return x
            in_levels, reject_levels = logpost, rejection

            def logpost(y):
                return in_levels(levels(y))
            if rejection is not None:
                def rejection(y, threshold):
                    return reject_levels(levels(y), threshold)
            theta = np.array(theta, float)
            theta[self.index] = _log(theta[self.index])
        th, fx, nev = rotated_slice_iteration(logpost, theta, lb, ub, V1, WR, r, rejection=rejection,
                                              rejection_penalty=rejection_penalty, rthetaprior=rth)
        if in_logs:
            th = levels(th)
        return th, fx, nev[:nslice]

    def tied(self, theta):
        """Whether the states obey exact relations (a singular unconditional covariance) at ``theta``: the parameter steps of the slice
        samplers then go through :meth:`standardised` (Dynare bug slice-initial-states-fixed-values), from the first time on."""
        if not self._tied:
            Pstar, info = self.get_pstar(theta)
            self._tied = not info and len(self._range(Pstar)[1]) < len(self.mf0)
            self.saw_untied = self.saw_untied or (not info and not self._tied)
        return self._tied and not dynare_bug("slice-initial-states-fixed-values", self.replicate_bugs)

    def _range(self, Pstar):
        """The eigenvectors and the variances of the states' unconditional covariance above set_init_state.m's tolerances."""
        P0 = Pstar[np.ix_(self.mf0, self.mf0)]
        UP, sv = np.linalg.svd(0.5 * (P0 + P0.T))[:2]
        keep = np.flatnonzero(sv > self.kalman_tol)
        keep = keep[:int(np.sum(sv[keep] / sv[keep[0]] > self.eps))] if keep.size else keep
        return UP[:, keep], sv[keep]

    def standardised(self, theta, r):
        """For a step in the other parameters: the states in deviations from the steady state (logs under loglinear) are
        ``a = P^(1/2) c``, ``P`` their unconditional covariance and ``c`` standard normal a priori, and ``c`` is held fixed while
        the parameters move.  Returns ``trial(theta) -> (theta with the states that belong to it, minus the log prior density of
        the states)``: the posterior density of the parameters given ``c`` is the log posterior plus that number, with no
        Jacobian, and every trial point satisfies the relations between the states of its own parameters.  ``trial`` gives
        ``-inf`` where the model has no solution or a state leaves its bounds.  The components of ``c`` that do not enter ``a`` are drawn
        from their distribution."""
        IB, sv_ = self.index, self.state_var

        def steady(x):
            ys = self.ys_of(x)[sv_]
            return _log(ys) if self.loglinear else ys

        def trial(x):
            x = np.array(x, float)
            Pstar, info = self.get_pstar(x)
            if info:
                return x, -np.inf
            U, var = self._range(Pstar)
            w = U.T @ c
            v = steady(x) + U @ (np.sqrt(var) * w)
            x[IB] = _exp(v) if self.loglinear else v
            if not (np.all(x[IB] >= self.slb[IB]) and np.all(x[IB] <= self.sub[IB])):
                return x, -np.inf
            return x, 0.5 * float(np.sum(np.log(var)) + w @ w)
        x0 = np.asarray(theta, float)
        U, var = self._range(self.get_pstar(x0)[0])
        a = (_log(x0[IB]) if self.loglinear else x0[IB]) - steady(x0)
        z = np.asarray(r.randn(len(IB)), float).reshape(-1)
        c = U @ (U.T @ a / np.sqrt(var)) + z - U @ (U.T @ z)
        return trial

    def _occbin_smoothed_initial_state(self, theta):
        """``occbin.DSGE_smoother`` at ``theta`` as draw_init_state_from_smoother.m runs it (``lik_init = 1``, the estimated initial
        states off, smoothed state uncertainty on): the smoothed period-0 state and its covariance restricted to the states, in the
        order of ``dr.state_var``."""
        from . import options as _opt
        self.n_calls["smoother"] += 1
        est = self.est
        # Dynare's draw_init_state_from_smoother.m sets smoother_redux (the OccBin smoother on the restricted state space, the observed
        # and predetermined variables); pydyn's OccBin smoother runs on every endogenous variable, which gives the same smoothed
        # states up to rounding
        _opt.warn_once(est.model, "draw_init_state_from_smoother: the OccBin smoother runs on the full state vector (Dynare: "
                                  "smoother_redux, the observed and predetermined variables); the smoothed initial states are the same "
                                  "up to rounding")
        sm = est._occbin_smoother_unconditional(theta)
        self.last_occbin_smoother = sm
        from .perturbation import dr_ordering
        _, _, cnt = dr_ordering(est.model.lead_lag_incidence)
        sdr = np.arange(cnt["nstatic"], cnt["nstatic"] + cnt["npred"] + cnt["nboth"])        # positions of dr.state_var in decision-rule order
        return np.asarray(sm.smoothed0, float)[self.state_var].copy(), np.asarray(sm.dr["V0"], float)[np.ix_(sdr, sdr)]

    # ------------------------------------------------------------------ the smoother (DsgeSmoother with lik_init = 1)
    def _smoothed_initial_state(self, theta):
        """``DsgeSmoother`` with ``M_.endo_initial_state.status = false``, ``lik_init = 1``, ``smoothed_state_uncertainty``:
        ``alphahat0`` and ``state_uncertainty0``, restricted to the states.  In Octave mode the statements of
        ``missing_DiffuseKalmanSmootherH1_Z.m`` (or ``H3_Z.m``, kalman_algo 2 or a singular forecast-error covariance) with Octave's
        operations (:meth:`_smoothed_initial_state_octave`); otherwise the smoother of :mod:`pydyn.smoother`."""
        from . import smoother
        self.n_calls["smoother"] += 1
        est = self.est
        if _rl.exact():
            got = self._smoothed_initial_state_octave(np.asarray(theta, float))
            if got is not None:
                return got
        constraints = getattr(est.model, "occbin_constraints", None)
        try:
            if constraints:
                est.model.occbin_constraints = []               # OccBin: the linear smoother of the reference regime, deliberately
            sm = smoother.smooth(est.model, estimation=est, theta=np.asarray(theta, float), lik_init=1,
                                 smoothed_state_uncertainty=True, _no_init_states=True)
        finally:
            if constraints:
                est.model.occbin_constraints = constraints
        a0 = np.asarray(sm.init_state, float)[self.state_var]
        V0 = np.asarray(sm.Init_State_uncertainty, float)[np.ix_(self.state_var, self.state_var)]
        return a0, V0

    def _smoothed_initial_state_octave(self, theta):
        """``DsgeSmoother.m`` (``smoother_redux``, ``lik_init = 1``, no diffuse periods) up to ``alphahat0`` and ``state_uncertainty0``:
        the forward recursion of ``missing_DiffuseKalmanSmootherH1_Z.m`` (``P_t``, ``v_t``, ``F_t^{-1}``, ``L_t``; the observed
        variables of each period only, ``data_index``) and its backward recursion for ``r_t`` and ``N_t``, every product as Octave's ``*``.
        Where Dynare switches to the univariate smoother (kalman_algo 2, or a singular ``F_t``) the statements of
        ``missing_DiffuseKalmanSmootherH3_Z.m`` (:meth:`_smoothed_initial_state_univariate`).  A ``filter_initial_state`` block gives
        the first prediction ``T a_0`` and the period-0 state ``a_0`` (Dynare bug ``filter-initial-state``: ``T a_0``)."""
        from . import kalman
        from .dynare_bugs import dynare_bug
        est = self.est
        o = est.options
        if o["heteroskedastic_filter"]:
            return None
        Q, ys, T, R, info = self._info(theta)
        if info:
            return None
        Q, Hm = est.covariances(theta)
        P0 = kalman.lyapunov_solver(est.model, T, R, Q, o)
        mm = T.shape[0]
        z = np.asarray(est._mf, int)
        pp = len(z)
        Z = np.zeros((pp, mm))
        Z[np.arange(pp), z] = 1.0
        const = ys[est._obs_decl]
        if self.loglinear:
            const = _log(const)
        _, _, _, params = est.solve(theta)
        Y = est._observed(const, params)                          # data - (constant + trend)
        smpl = Y.shape[1]
        ktol = float(o["kalman_tol"])
        mt = _rl.mtimes
        rr = Q.shape[0]
        QQ = mt(mt(R, Q), R.T)                                   # QQ = R*Q*transpose(R)
        a = np.zeros(mm)                                          # a_initial = T*zeros
        a0 = np.zeros(mm)
        # a filter_initial_state block (set_Kalman_starting_values.m, M_.endo_initial_state.status off here): a_initial = T*a_fis is
        # the first prediction and, in missing_DiffuseKalmanSmootherH1_Z.m, also the period-0 state a0 (Dynare bug
        # filter-initial-state: corrected, a0 = a_fis)
        afis = est._filter_initial_state(ys, params)
        if afis is not None:
            afis = np.asarray(afis, float)[est._restrict]
            if np.any(afis != 0):
                a = mt(T, afis).ravel()
                a0 = a.copy() if dynare_bug("filter-initial-state", self.replicate_bugs) else afis
        H = np.asarray(Hm, float)
        dix = est._data_index if est._data_index is not None else [np.arange(pp)] * smpl
        a_pred = a.copy()
        if int(o["kalman_algo"]) == 2:
            return self._smoothed_initial_state_univariate(T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
        P = P0.copy()
        vs, iFs, Ls = [], [], []
        got = self._forward_backward_compiled(T, Z, QQ, H, Y, dix, ktol, a_pred, P0, mt(Q, R.T))
        if got == 422:
            return self._smoothed_initial_state_univariate(T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
        for t in (range(smpl) if got is None else ()):
            P = np.tril(P) + np.tril(P, -1).T                     # make sure P is symmetric
            di = np.asarray(dix[t], int)
            if di.size == 0:
                # missing_DiffuseKalmanSmootherH1_Z.m: atilde = a, L = T, P = T*P*T' + QQ
                vs.append(np.zeros(0))
                iFs.append(np.zeros((0, 0)))
                Ls.append(T.copy())
                P = mt(mt(T, P), T.T) + QQ
                a = mt(T, a).ravel()
                continue
            ZZ = Z[di, :]
            v = Y[di, t] - mt(ZZ, a).ravel()                      # v = Y - ZZ*a
            F = mt(mt(ZZ, P), ZZ.T) + H[np.ix_(di, di)]           # F = ZZ*P*ZZ' + H
            res = kalman._forecast_error_inverse(F, ktol, True)   # sig = sqrt(diag(F)); inv(F./(sig*sig'))./(sig*sig')
            if res is None:
                return self._smoothed_initial_state_univariate(T, R, Q, H, Z, Y, dix, a_pred, a0, P0)
            iF = res[1]
            PZI = mt(mt(P, ZZ.T), iF)                             # P*ZZ'*iF
            atilde = a + mt(PZI, v).ravel()
            K = mt(T, PZI)
            L = T - mt(K, ZZ)
            P = mt(mt(T, P), L.T) + QQ                            # T*P*L' + QQ
            a = mt(T, atilde).ravel()
            vs.append(v)
            iFs.append(iF)
            Ls.append(L)
        r = np.zeros(mm)
        N = np.zeros((mm, mm))
        if got is not None:
            r, N = got
        for t in (range(smpl - 1, -1, -1) if got is None else ()):
            di = np.asarray(dix[t], int)
            if di.size == 0:
                r = mt(Ls[t], r, ta=True).ravel()                 # L = T
                N = mt(mt(Ls[t], N, ta=True), Ls[t])
                continue
            ZiF = mt(Z[di, :], iFs[t], ta=True)                   # ZZ'*iF
            r = mt(ZiF, vs[t]).ravel() + mt(Ls[t], r, ta=True).ravel()
            N = mt(ZiF, Z[di, :]) + mt(mt(Ls[t], N, ta=True), Ls[t])
        r0 = mt(T, r, ta=True).ravel()                            # L0'*r(:,1)
        alphahat0 = a0 + mt(P0, r0).ravel()                       # a0 + P0*r0
        N0 = mt(mt(T, N, ta=True), T)                             # L0'*N(:,:,1)*L0
        RQ = mt(R, Q)
        ptmp = np.block([[P0, RQ], [RQ.T, Q]])
        ntmp = np.zeros((mm + rr, mm + rr))
        ntmp[:mm, :mm] = N0
        V0 = ptmp - mt(mt(ptmp, ntmp), ptmp)
        mf0 = self.mf0
        return alphahat0[mf0].copy(), V0[:mm, :mm][np.ix_(mf0, mf0)]

    @staticmethod
    def _forward_backward_compiled(T, Z, QQ, H, Y, dix, ktol, a_pred, P0, QRt):
        """The two recursions of :meth:`_smoothed_initial_state_octave` in the compiled smoother (``_ckernels/kalman.c``: the same
        operations): ``(r_1, N_1)``, 422 when a forecast-error covariance is singular, None when the Python code has to run."""
        from . import _ckernel
        mm, (pp, smpl) = T.shape[0], Y.shape
        if _ckernel.lib() is None or smpl == 0:
            return None
        a, P, L = np.zeros((smpl + 1, mm)), np.zeros((smpl + 1, mm, mm)), np.zeros((smpl, mm, mm))
        a[0], P[0] = a_pred, P0
        v, iF = np.zeros((smpl, pp)), np.zeros((smpl, pp, pp))
        st, _ = _ckernel.smoother_forward(T, Z, QQ, H, Y, dix, ktol, 0, 1, a, P, np.zeros((smpl, mm)), v, iF, L,
                                          np.zeros((1, mm, smpl + 1)), None, octave=True)
        if st:
            return 422 if st == 422 else None
        r, N = np.zeros((smpl + 1, mm)), np.zeros((smpl + 1, mm, mm))
        _ckernel.smoother_backward(Z, dix, iF, v, L, a, P, QRt, 0, r, N, np.zeros((smpl, mm)), np.zeros((smpl, QRt.shape[0])),
                                   np.zeros((smpl, mm, mm)), octave=True)
        return r[0], N[0]

    def _smoothed_initial_state_univariate(self, T, R, Q, H, Z, Y, dix, a_pred, a0, P0):
        """The univariate smoother (``missing_DiffuseKalmanSmootherH3_Z.m``) on the restricted state space, for the period-0 state and
        its covariance (restricted to the states): kalman_algo 2, or the multivariate smoother's switch when the forecast-error
        covariance is singular.  Correlated measurement errors are put in the state vector (Durbin and Koopman, 2012, section 6.4.3), as
        DsgeSmoother.m does."""
        mm, pp = T.shape[0], Z.shape[0]
        ktol = self.kalman_tol
        if np.all(np.abs(H - np.diag(np.diag(H))) < 1e-14):
            a0s, V0s = self._univariate_period0(T, R, Q, np.diag(H).copy(), Z, Y, dix, a_pred, a0, P0, ktol)
        else:
            Tx = np.block([[T, np.zeros((mm, pp))], [np.zeros((pp, mm)), np.zeros((pp, pp))]])
            Rx = np.block([[R, np.zeros((mm, pp))], [np.zeros((pp, R.shape[1])), np.eye(pp)]])
            Qx = np.block([[Q, np.zeros((Q.shape[0], pp))], [np.zeros((pp, Q.shape[0])), H]])
            Zx = np.hstack([Z, np.eye(pp)])
            P0x = np.block([[P0, np.zeros((mm, pp))], [np.zeros((pp, mm)), H]])
            a0s, V0s = self._univariate_period0(Tx, Rx, Qx, np.zeros(pp), Zx, Y, dix, np.concatenate([a_pred, np.zeros(pp)]),
                                                np.concatenate([a0, np.zeros(pp)]), P0x, ktol)
            a0s, V0s = a0s[:mm], V0s[:mm, :mm]
        return a0s[self.mf0].copy(), V0s[np.ix_(self.mf0, self.mf0)]

    @staticmethod
    def _univariate_period0(T, R, Q, Hd, Z, Y, dix, a_pred, a0, P0, ktol):
        """``missing_DiffuseKalmanSmootherH3_Z.m`` (no diffuse periods, no OccBin, smoother_redux, smoothed state uncertainty) up to the
        period-0 state: ``(alphahat0, V0)``.  ``a_pred`` is the first prediction, ``a0``/``P0`` the period-0 state and covariance
        (``P0`` is also the first prediction's covariance, lik_init = 1).  Observations are processed one at a time; every product in
        Octave's order."""
        mt = _rl.mtimes
        mm, smpl, rr = T.shape[0], Y.shape[1], Q.shape[0]
        QQ = mt(mt(R, Q), R.T)                                   # R*Q*transpose(R)
        a = np.array(a_pred, float)
        P = np.array(P0, float)
        vs = [dict() for _ in range(smpl)]
        Fs = [dict() for _ in range(smpl)]
        Ks = [dict() for _ in range(smpl)]
        for t in range(smpl):
            for i in dix[t]:
                i = int(i)
                Zi = Z[i, :]
                v = Y[i, t] - float(mt(Zi.reshape(1, -1), a.reshape(-1, 1))[0, 0])           # Y(i,t) - Zi*a(:,t)
                F = float(mt(mt(Zi.reshape(1, -1), P), Zi.reshape(-1, 1))[0, 0]) + Hd[i]      # Zi*P*Zi' + H(i)
                K = mt(P, Zi.reshape(-1, 1)).ravel()                                           # P*Zi'
                vs[t][i], Fs[t][i], Ks[t][i] = v, F, K
                if F > ktol:
                    a = a + (K * v) / F
                    P = P - np.outer(K, K) / F
                    P = (P + P.T) / 2
            a = mt(T, a).ravel()                                  # T*a(:,t) + C
            P = mt(mt(T, P), T.T) + QQ
            P = (P + P.T) / 2
        ri = np.zeros(mm)
        Ni = np.zeros((mm, mm))
        Id = np.eye(mm)
        for t in range(smpl - 1, -1, -1):
            for i in reversed([int(k) for k in dix[t]]):
                F = Fs[t][i]
                if not F > ktol:
                    continue
                Zi = Z[i, :]
                Li = Id - np.outer(Ks[t][i], Zi) / F              # eye(mm) - Ki*Z(i,:)/Fi
                ri = (Zi / F) * vs[t][i] + mt(Li, ri, ta=True).ravel()            # Z(i,:)'/Fi*v + Li'*ri
                Ni = np.outer(Zi / F, Zi) + mt(mt(Li, Ni, ta=True), Li)           # Z(i,:)'/Fi*Z(i,:) + Li'*Ni*Li
            ri = mt(T, ri, ta=True).ravel()                       # T'*ri
            Ni = mt(mt(T, Ni, ta=True), T)                        # T'*Ni*T
        alphahat0 = a0 + mt(P0, ri).ravel()                       # a0 + P0*r0
        RQ = mt(R, Q)
        ptmp = np.block([[P0, RQ], [RQ.T, Q]])
        ntmp = np.zeros((mm + rr, mm + rr))
        ntmp[:mm, :mm] = Ni
        V0 = ptmp - mt(mt(ptmp, ntmp), ptmp)
        return alphahat0, V0[:mm, :mm]

    # ------------------------------------------------------------------ draw_init_state_from_smoother.m
    def draw(self, init, xparam1, logpost0, r):
        """``[xparam1, logpost0, ~, ~, neval] = draw_init_state_from_smoother(init, ...)``: a Metropolis-Hastings draw of the
        initial states around the smoothed (or the previous) ones (corrected: :meth:`_draw_exact`).  ``init``: ``True`` (initialisation: one draw, no
        acceptance step, the stationary covariance in place of the smoother's) or ``(False, n)`` / ``False`` (``n`` accepted draws,
        default 5).  ``r``: the random source (Dynare's global stream); ``logpost0``: the log posterior at ``xparam1``.
        Returns ``(xparam1, logpost0, neval)``."""
        self.n_calls["draw"] += 1
        est = self.est
        if not (isinstance(init, (bool, np.bool_)) and init) and not dynare_bug("init-state-draw-no-proposal-density", self.replicate_bugs):
            return self._draw_exact(5 if isinstance(init, (bool, np.bool_)) else int(init[1]), xparam1, logpost0, r)
        target = 5
        if not isinstance(init, (bool, np.bool_)):
            target = int(init[1])
            init = bool(init[0])
        if init:
            target = 1
        x = np.array(xparam1, float)
        neval = 0
        sv_, IB, mf0 = self.state_var, self.index, self.mf0
        ys0 = self.ys_of(x)
        ysl_s = ys0[sv_]                                       # dr.ys (levels)
        ys_s = _log(ysl_s) if self.loglinear else ysl_s        # log(dr.ys) of the states under loglinear
        loglin = self.loglinear
        slb, sub = self.slb, self.sub
        sqrt_eps = math.sqrt(self.eps)
        store = x[IB].copy()                                   # store_endo_initial_state.values(dr.state_var)
        if init:
            # the Pstar and the zero smoothed state set here are overwritten by the linear DsgeSmoother, which runs in either case at
            # the initialisation (OccBin: "use linear smoother to initialize")
            Pstar, info = self.get_pstar(x)
            if info:
                return x, logpost0, neval
        if self.occbin and not init:
            # OccBin: first check that the PKF with latent states (lik_init = 1, rejection threshold logpost0 - 10) gives a sensible
            # likelihood, then the OccBin smoother; the linear smoother when the check fails (error 313)
            logpost2 = est.rejection_log_posterior(x, logpost0 - 10, bounds=(self.mlb, self.mub), unconditional=True)
            neval += 1
            if (logpost0 - logpost2) < 1e3:
                alphahat0, V0 = self._occbin_smoothed_initial_state(x)
            else:
                alphahat0, V0 = self._smoothed_initial_state(x)
        else:
            alphahat0, V0 = self._smoothed_initial_state(x)
        U, sv = self._svd(0.5 * (V0 + V0.T))
        is_ = np.flatnonzero(sv > self.kalman_tol)
        if is_.size:
            X = np.diag(sv[is_])
            if _rl.exact():
                Rc, neg = _rl.chol(X)
                if neg:
                    raise InitStateError("chol: input matrix must be positive definite")
            else:
                Rc = np.linalg.cholesky(X).T
            S = Rc.T
        else:
            S = np.zeros((0, 0))
        rank = S.shape[1]
        U = U[:, is_]

        def clip(xp):
            if not (np.all(xp >= slb) and np.all(xp <= sub)):
                lo = xp < slb
                xp[lo] = slb[lo] + sqrt_eps
                hi = xp > sub
                xp[hi] = sub[hi] - sqrt_eps
            return xp

        def inside(xp):
            return bool(np.all(xp >= slb) and np.all(xp <= sub))

        logpost = lambda xp: est.log_posterior(xp, bounds=(self.mlb, self.mub))
        smooth_optimal = True
        logpostSMO = None
        if not init:
            xproposal = x.copy()
            # alphahat01(dr.state_var) + dr.ys(dr.state_var); loglinear: exp(alphahat01(dr.state_var)).*dr.ys(dr.state_var)
            xproposal[IB] = (_exp(alphahat0) * ysl_s) if loglin else alphahat0 + ys_s
            xproposal = clip(xproposal)
            xcheck, icheck = self.set_init_state(xproposal, ys0)
            if icheck:
                xproposal = xcheck
            logpost1 = logpost(xproposal)
            neval += 1
            if logpost1 < logpost0:
                smooth_optimal = False
            logpostSMO = logpost1
            if not smooth_optimal:
                alphahat0 = (_log(store) - ys_s) if loglin else store - ys_s     # store_endo_initial_state.values - dr.ys (logs: log - log)
        naccepted = 0
        nattempts = 0
        while naccepted < target and nattempts < 10:
            niter = 0
            nattempts += 1
            while naccepted < target and niter < 20:
                niter += 1
                out_of_bounds = True
                icount = 0
                while out_of_bounds and icount < 10:
                    icount += 1
                    draw_base = np.asarray(r.randn(rank), float).reshape(-1) if rank else np.zeros(0)
                    if is_.size:
                        yhat = self._mtimes(self._mtimes(U, S), draw_base).ravel() + alphahat0
                    else:
                        yhat = alphahat0.copy()
                    xproposal = x.copy()
                    # update_parameters_filter_initial_state: dr.ys + alphahat01, or exp(log(dr.ys) + alphahat01) under loglinear
                    xproposal[IB] = _exp(ys_s + yhat) if loglin else ys_s + yhat
                    if inside(xproposal):
                        out_of_bounds = False
                if out_of_bounds:
                    xproposal = clip(xproposal)
                xcheck, icheck = self.set_init_state(xproposal, ys0)
                if icheck:
                    xproposal = xcheck
                if init:
                    naccepted = 1
                    x = xproposal
                    break
                lnrand = math.log(r.rand())
                if self.fast_rejection:
                    # fast_likelihood_evaluation_for_rejection: the likelihood with an early-rejection threshold, recomputed in full
                    # when it passes
                    fval = lnrand + logpost0 - 10
                    logpost1 = est.rejection_log_posterior(xproposal, fval, bounds=(self.mlb, self.mub))
                    neval += 1
                    if logpost1 >= fval:
                        logpost1 = logpost(xproposal)
                        neval += 1
                else:
                    logpost1 = logpost(xproposal)
                    neval += 1
                if logpost1 < logpost0:
                    rr = logpost1 - logpost0
                    if logpost1 > -np.inf and lnrand < rr:
                        accepted = True
                        x = xproposal
                    else:
                        accepted = False
                        logpost1 = logpost0
                else:
                    x = xproposal
                    accepted = True
                if accepted:
                    logpost0 = logpost1
                    naccepted += 1
                    store = x[IB].copy()
                    if logpostSMO < logpost0:
                        smooth_optimal = False
                    if not smooth_optimal:
                        # draw_init_state_from_smoother.m line 314: alphahat0 = store_endo_initial_state.values - dr.ys, in levels also
                        # under loglinear (lines 216-220 take logs): Dynare 7.2 centres the next proposals on a level deviation where
                        # the states are log deviations (Dynare bug draw-init-state-loglinear-rw-center)
                        if loglin and not dynare_bug("draw-init-state-loglinear-rw-center", self.replicate_bugs):
                            alphahat0 = _log(store) - ys_s
                        else:
                            alphahat0 = store - ysl_s
            if init:
                break
            if naccepted == 0:
                S = S * 0.66
        return x, logpost0, neval

    # ------------------------------------------------------------------ the corrected draw (init-state-draw-no-proposal-density)
    def _proposal_moments(self, theta):
        """The smoothed period-0 state and its covariance without the estimated initial states, functions of the other parameters
        only: ``(alphahat0, V0, evaluations)``.  OccBin: its smoother, or the linear one where the likelihood without the initial states does not
        exist or the smoother fails (Dynare compares that likelihood with the posterior at the current draw, which would make the
        proposal depend on the current states)."""
        neval = 0
        if self.occbin:
            from .occbin_filter import OccbinError
            neval = 1
            if np.isfinite(self.est.unconditional_log_posterior(theta, bounds=(self.mlb, self.mub))):
                try:
                    a0, V0 = self._occbin_smoothed_initial_state(theta)
                    if np.all(np.isfinite(a0)) and np.all(np.isfinite(V0)):
                        return a0, V0, neval
                except (OccbinError, np.linalg.LinAlgError):
                    pass
        a0, V0 = self._smoothed_initial_state(theta)
        return a0, V0, neval

    def _draw_exact(self, n, xparam1, logpost0, r):
        """A draw of the initial states given the other parameters whose Markov kernel leaves their posterior invariant
        (docs/DYNARE_BUGS.md, init-state-draw-no-proposal-density): ``n + 1`` Metropolis-Hastings steps, a number fixed in advance,
        alternately a random walk and an independence proposal from the smoother's normal distribution, the last one independent.

        Coordinates: the deviations (logs under loglinear) of the states from the steady state are ``a = B*u``, ``B`` the scaled
        eigenvectors of their unconditional covariance above set_init_state.m's tolerances, so ``u`` has the prior N(0, I), every proposal satisfies the
        exact relations between the states and densities are on the space the posterior lives on."""
        est = self.est
        x = np.array(xparam1, float)
        sv_, IB = self.state_var, self.index
        slb, sub = self.slb, self.sub
        self.last_draw = tally = {"independent": [0, 0], "random walk": [0, 0]}        # proposals, acceptances
        Pstar, info = self.get_pstar(x)
        if info:
            return x, logpost0, 0
        P0 = Pstar[np.ix_(self.mf0, self.mf0)]
        UP, sv = np.linalg.svd(0.5 * (P0 + P0.T))[:2]
        keep = np.flatnonzero(sv > self.kalman_tol)
        if keep.size == 0:
            raise InitStateError("the states have no unconditional variance above kalman_tol: there is no initial state to draw")
        keep = keep[:int(np.sum(sv[keep] / sv[keep[0]] > self.eps))]
        sd = np.sqrt(sv[keep])
        B, Bi, null = UP[:, keep] * sd, (UP[:, keep] / sd).T, UP[:, len(keep):]
        ys = self.ys_of(x)[sv_]
        if self.loglinear:
            ys = _log(ys)

        def value(u):
            xp = x.copy()
            xp[IB] = _exp(ys + B @ u) if self.loglinear else ys + B @ u
            return xp

        def inside(xp):
            return bool(np.all(xp >= slb) and np.all(xp <= sub))

        a = (_log(x[IB]) if self.loglinear else x[IB]) - ys
        u = Bi @ a
        a0, V0, neval = self._proposal_moments(x)
        if null.shape[1] and np.max(np.abs(null.T @ a)) > self.kalman_tol:
            # the current states violate the relations between them (outside the posterior's support: the steady state moved since they
            # were drawn): start from their projection
            xp = value(u)
            if inside(xp):
                lp = est.log_posterior(xp, bounds=(self.mlb, self.mub))
                neval += 1
                if np.isfinite(lp):
                    x, logpost0 = xp, lp
        m = Bi @ a0
        W = Bi @ V0 @ Bi.T
        w, E = np.linalg.eigh(0.5 * (W + W.T))
        # the posterior variance is at most the prior's; the floor keeps the proposal's density defined where the data (nearly) reveal a
        # combination of the states
        S = E * np.sqrt(np.clip(w, 1e-12, 1.0))
        Si = (E / np.sqrt(np.clip(w, 1e-12, 1.0))).T
        d = len(m)

        def logq(v):
            z = Si @ (v - m)
            return -0.5 * float(z @ z)

        def normal():
            return np.asarray(r.randn(d), float).reshape(-1)

        for k in range(n, -1, -1):
            independent = k % 2 == 0
            xp = None
            if independent:
                # redrawn (10 times at most) until inside the bounds: this multiplies the density by a number that does not depend on the
                # current states, so it drops out of the ratio
                for _ in range(10):
                    v = m + S @ normal()
                    if inside(value(v)):
                        xp = value(v)
                        break
                dq = logq(u) - logq(v)
            else:
                # symmetric: the smoother's covariance or the prior's, each at three sizes; a proposal outside the bounds is a rejection
                pick = min(int(6 * float(r.rand())), 5)
                step = normal() * (2.38 / math.sqrt(d)) * (1.0, 0.25, 0.0625)[pick % 3]
                v = u + (S @ step if pick < 3 else step)
                if inside(value(v)):
                    xp = value(v)
                dq = 0.0
            count = tally["independent" if independent else "random walk"]
            count[0] += 1
            lnrand = math.log(r.rand())
            if xp is None:
                continue
            need = logpost0 + lnrand - dq                          # accepted if the log posterior is above this number
            if self.fast_rejection:
                # an upper bound below the threshold stops the filter: the decision is the same
                lp = est.rejection_log_posterior(xp, need - 10, bounds=(self.mlb, self.mub))
                neval += 1
                if lp >= need - 10:
                    lp = est.log_posterior(xp, bounds=(self.mlb, self.mub))
                    neval += 1
            else:
                lp = est.log_posterior(xp, bounds=(self.mlb, self.mub))
                neval += 1
            if lp > -np.inf and lp > need:
                x, u, logpost0 = xp, v, lp
                count[1] += 1
        return x, logpost0, neval
