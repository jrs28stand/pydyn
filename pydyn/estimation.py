# This file is part of pydyn.
#
# It follows, and in places is a Python port of, matlab/estimation/{dsge_likelihood, dynare_estimation_init,
# dynare_estimation_1, set_prior, initial_estimation_checks, posterior_sampler_core, posterior_sampler_iteration,
# posterior_sampler_initialization, set_mcmc_prior_bounds, check_bounds_and_definiteness_estimation}.m,
# matlab/optimization/{hessian, dynare_minimize_objective, penalty_objective_function}.m, matlab/ispd.m and the
# data-set utilities from Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in 2026.
# The csminwel optimiser is a port of matlab/optimization/{csminwel1, csminit1, bfgsi1, numgrad2, numgrad3, numgrad5,
# numgrad3_, numgrad5_, step_length_correction}.m of Dynare 7.2 (Copyright (C) 1993-2009 Christopher Sims,
# Copyright (C) 2006-2025 Dynare Team; GPL-3.0-or-later; original: http://sims.princeton.edu/yftp/optimize/).
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Likelihood-based estimation of first-order DSGE models, following Dynare 7.2.

Typical use::

    m = pydyn.Model(pydyn.run_preprocessor("model.mod"))
    est = estimation.Estimation(m)                # options and data file taken from the .mod file
    est.names, est.x0                             # ordering of Dynare's bayestopt_.name / xparam1
    est.log_likelihood(theta); est.log_prior(theta); est.log_posterior(theta)
    mode = est.mode()                             # posterior mode, Hessian, Laplace approximation
    mc = est.sample(replic=20000, mode=mode)      # random-walk Metropolis-Hastings
    est.posterior_statistics(mc); est.modified_harmonic_mean(mc); est.convergence_diagnostics(mc)
    est.posterior_irf(mc)                         # see pydyn.posterior and pydyn.posterior_plots
    est.calibration(theta)                        # {"params", "Sigma_e", "H"} implied by a parameter vector

The parameter vector is ordered as in Dynare: standard deviations of structural shocks,
standard deviations of measurement errors, correlations of structural shocks, correlations of
measurement errors, structural parameters; within each group in the order of the
``estimated_params`` block.

The model object is never modified by an evaluation: every call works on copies of the
parameter vector and covariance matrices, recomputes the steady state, and uses the parameters
returned by the steady state (which may have been updated by a ``steady_state_model`` block).

Implemented, with Dynare's defaults: ``datafile`` (``.m``, ``.mat``, ``.csv``), ``first_obs``,
``nobs``, ``loglinear``, ``logdata``, ``prefilter``, ``presample``, ``observation_trends``,
missing observations (NaN), ``lik_init`` 1 (stationary), 2 (large diagonal covariance), 3
(``diffuse_filter``), 4 (the Riccati solution, SLICOT's SB02OD as the kalman_steady_state MEX file) and 5 (the old diffuse filter on the unit-root states), ``kalman_algo`` 0-4 (multivariate and univariate filters, including the
automatic switch to the univariate filter when the forecast-error covariance is singular),
``kalman_tol``, ``diffuse_kalman_tol``, ``riccati_tol``, ``qz_criterium``, ``prior_trunc``.
Priors: beta, gamma, normal, inverse gamma 1 and 2, uniform, Weibull; none at all means maximum
likelihood.

Mode (``Estimation.mode``): ``mode_compute`` 1 (fmincon of the optim package), 2 (simulated annealing), 3 (fminunc), 4 (csminwel), 5 (newrat), 7 (fminsearch), 8 (simplex),
9 (CMA-ES), 10 (simpsa) and 101 (solvopt), all ported from Dynare/Octave, 0 with ``mode_file``; ``optim``, ``additional_optimizer_steps``, ``cova_compute``,
``use_penalized_objective_for_hessian``. When the ``.mod`` file gives no ``mode_compute`` (Dynare's
default is 5, newrat) csminwel is used: see ``mode`` for the reasons.

Sampler (``Estimation.sample``): random-walk Metropolis-Hastings with ``mh_replic``,
``mh_nblocks``, ``mh_jscale`` (and the per-parameter ``jscale``), ``mh_drop``,
``mh_init_scale_factor``, ``mcmc_jumping_covariance``, ``mh_tune_jscale``, ``mh_tune_guess``,
saving and continuing chains (the counterpart of ``load_mh_file``).
Other samplers (slice, TaRB, independent Metropolis-Hastings, the SMC samplers hssmc and dsmh), the
``posterior_sampler_options`` and Dynare's random numbers (``rng='octave'``): :mod:`pydyn.samplers`.

Options used by :mod:`pydyn.posterior` and :mod:`pydyn.posterior_plots` when they are given an
``Estimation``: ``mh_conf_sig``, ``sub_draws``, ``posterior_max_subsample_draws``, ``taper_steps``,
``geweke_interval``, ``raftery_lewis_diagnostics``, ``raftery_lewis_qrs``,
``brooks_gelman_plotrows``, ``bayesian_irf``, ``irf``, ``relative_irf``, ``irf_shocks``,
``mode_check`` and its three settings, ``huge_number``; by :mod:`pydyn.posterior_moments`: ``moments_varendo``, ``ar``,
``nodecomposition``, ``conditional_variance_decomposition``, ``contemporaneous_correlation``, the ``consider_*``
options, ``smoother``, ``filtered_vars``, ``filter_step_ahead``. As everywhere in pydyn a flag such as
``bayesian_irf`` or ``mode_check`` does not make ``Estimation`` compute anything by itself: the
corresponding function does, with the settings of the ``.mod`` file as defaults.

Every other option of the ``estimation`` command is listed in ``unsupported_options`` and reported
once in an ``UnsupportedOptionWarning`` (display-only options excepted).

Still refused or not available (the maintained list is docs/GAPS.md): ``mode_compute`` 11-13 and 102, the ``online`` sampler, posterior distributions of ``smoothed_state_uncertainty``, and the smoother for non-stationary
models.  An earlier version of this paragraph also listed orders above one, endogenous priors,
prior restrictions, calibrated and correlated measurement-error covariances, ``mh_recover``, ``load_mh_file``, forecasts and
``mode_compute`` 2 and 10 as not implemented: those exist (order > 1: ``NonlinearEstimation``; the others here or in
``pydyn.results_est``), with the evidence in docs/CAPABILITIES_EVIDENCE.md.
"""
from __future__ import annotations

import csv
import functools
import inspect
import math
import os
import re
from collections import OrderedDict
import warnings
from dataclasses import dataclass, field
from operator import is_ as _is
from pathlib import Path

import numpy as np
from scipy import linalg

from ._lazy import optimize
from . import _ckernel, kalman
from . import refblas as _rb
from . import reflapack as _rl
from . import _parallel, heteroskedastic
from . import options as _opt
from .dynare_bugs import dynare_bug, in_dynare_run, scoped as _scoped, warn_outer, quiet_numerics
from .declared import is_skew
from .model import ModelError, with_skewness
from .perturbation import _solution as _pt_solution
from .perturbation import (BlanchardKahnError, SolverOptionError, aim_solve, aim_solver_set, dr_ordering, first_order,
                           solve_first_order_octave, solve_linear_re)
from .priors import Prior, PriorError
from .skew_normal import BOUND as SKEW_BOUND
from ._quick_solution import _STEADY_STATE, quick as _quick
from .steady import SteadyStateError, steady_state

__all__ = ["Estimation", "BlockEstimation", "EstimationError", "ModeResult", "MCMCResult", "load_data", "read_m_data",
           "hessian", "metropolis_hastings", "csminwel", "Prior", "PriorError"]


_SCALAR_TYPES = (float, int, np.float64)


class EstimationError(Exception):
    pass


# ====================================================================== data files
class _MFile:
    """Evaluator for the subset of MATLAB found in Dynare data files: matrix literals and simple
    array expressions (``diff``, ``log``, indexing, element-wise arithmetic). Values are 2-D arrays."""

    _TOKEN = re.compile(r"""
        (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)
      | (?P<id>[A-Za-z_]\w*)
      | (?P<op>\.\*|\./|\.\^|\.'|==|~=|<=|>=|[-+*/^'()\[\],;:=<>])
      | (?P<nl>\n)
      | (?P<ws>[ \t\r]+)
    """, re.X)

    def __init__(self, text):
        text = re.sub(r"\.\.\.[^\n]*\n", " ", text)
        self.tokens = self._tokenise(text)
        self.pos = 0
        self.vars: dict[str, np.ndarray] = {}
        self._end_stack: list = []

    @staticmethod
    def _strip_comment(line):
        out, prev = [], ""
        for ch in line:
            if ch in "%#":
                break
            if ch == "'" and not (prev.isalnum() or prev in "_)].'"):
                raise EstimationError("character strings are not supported in data files")
            out.append(ch)
            if not ch.isspace():
                prev = ch
        return "".join(out)

    def _tokenise(self, text):
        text = "\n".join(self._strip_comment(line) for line in text.split("\n"))
        toks, depth, i, n = [], [], 0, len(text)      # depth: stack of '[' and '('
        operand_end = lambda: bool(toks) and (toks[-1][0] in ("num", "id") or toks[-1][1] in (")", "]", "'", ".'"))  # noqa: E731
        while i < n:
            mt = self._TOKEN.match(text, i)
            if not mt:
                raise EstimationError(f"cannot read data file near {text[i:i + 30]!r}")
            kind, val = mt.lastgroup, mt.group()
            i = mt.end()
            in_matrix = bool(depth) and depth[-1] == "["
            if kind == "ws":
                if in_matrix and operand_end() and i < n:
                    nxt = text[i]
                    if nxt.isalnum() or nxt in "._([" or (nxt in "+-" and i + 1 < n and not text[i + 1].isspace()):
                        toks.append(("sep", ","))
                continue
            if kind == "nl":
                if in_matrix:
                    if toks and toks[-1][1] not in ("[", ";"):
                        toks.append(("op", ";"))
                elif not depth:
                    toks.append(("end", "\n"))
                continue
            if kind == "op":
                if val in "[(":
                    depth.append(val)
                elif val in "])":
                    if not depth:
                        raise EstimationError("unbalanced brackets in data file")
                    depth.pop()
                    if val == "]" and toks and toks[-1] == ("op", ";"):
                        toks.pop()
                elif val == ";" and not depth:
                    toks.append(("end", ";"))
                    continue
                elif val == "," and in_matrix and toks and toks[-1][0] == "sep":
                    toks.pop()
            toks.append((kind, val))
        toks.append(("end", "\n"))
        return toks

    # -- token helpers
    def _peek(self):
        return self.tokens[self.pos]

    def _next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _accept(self, val):
        if self._peek()[1] == val and self._peek()[0] in ("op", "sep"):
            self.pos += 1
            return True
        return False

    def _expect(self, val):
        if not self._accept(val):
            raise EstimationError(f"data file: expected {val!r}, found {self._peek()[1]!r}")

    # -- statements
    def run(self):
        while self.pos < len(self.tokens):
            if self._peek()[0] == "end":
                self.pos += 1
                continue
            kind, name = self._next()
            if kind != "id" or not self._accept("="):
                raise EstimationError(f"data file: only assignments 'name = expression' are supported (near {name!r})")
            self.vars[name] = self._expr()
            if self._peek()[0] != "end":
                raise EstimationError(f"data file: unexpected {self._peek()[1]!r} after the assignment to {name}")
        return self.vars

    # -- expressions (MATLAB precedence)
    def _expr(self):
        left = self._additive()
        if self._peek() == ("op", ":"):
            self.pos += 1
            mid = self._additive()
            if self._accept(":"):
                stop = self._additive()
                return np.arange(left.item(), stop.item() + mid.item() * 1e-10, mid.item())[None, :]
            return np.arange(left.item(), mid.item() + 1e-10)[None, :]
        return left

    def _additive(self):
        v = self._term()
        while self._peek() in (("op", "+"), ("op", "-")):
            op = self._next()[1]
            w = self._term()
            v = v + w if op == "+" else v - w
        return v

    def _term(self):
        v = self._unary()
        while self._peek()[0] == "op" and self._peek()[1] in ("*", "/", ".*", "./"):
            op = self._next()[1]
            w = self._unary()
            if op == ".*" or (op == "*" and (v.size == 1 or w.size == 1)):
                v = v * w
            elif op == "*":
                v = v @ w
            elif op == "./" or w.size == 1:
                v = v / w
            else:
                raise EstimationError("data file: matrix right division is not supported")
        return v

    def _unary(self):
        if self._accept("-"):
            return -self._unary()
        if self._accept("+"):
            return self._unary()
        return self._power()

    def _power(self):
        v = self._postfix()
        while self._peek()[0] == "op" and self._peek()[1] in ("^", ".^"):
            op = self._next()[1]
            neg = self._accept("-")
            w = self._postfix()
            w = -w if neg else w
            if op == "^" and v.size != 1 and w.size != 1:
                raise EstimationError("data file: matrix power is not supported")
            v = v ** w
        return v

    def _postfix(self):
        v = self._primary()
        while self._peek()[0] == "op" and self._peek()[1] in ("'", ".'"):
            self.pos += 1
            v = v.T
        return v

    def _args(self, shape=None):
        args = []
        if self._accept(")"):
            return args
        while True:
            self._end_stack.append((shape, len(args)))
            if self._peek() == ("op", ":") and self.tokens[self.pos + 1][1] in (",", ")"):
                self.pos += 1
                args.append(slice(None))
            else:
                args.append(self._expr())
            self._end_stack.pop()
            if self._accept(")"):
                return args
            self._expect(",")

    _FUNCS = {"log": lambda x: _libm_elem(x, np.log, math.log), "exp": lambda x: _libm_elem(x, np.exp, math.exp),
              "sqrt": np.sqrt, "abs": np.abs, "log10": lambda x: _libm_elem(x, np.log10, math.log10),
              "transpose": np.transpose}

    def _primary(self):
        kind, val = self._next()
        if kind == "num":
            return np.array([[float(val.replace("d", "e").replace("D", "e"))]])
        if kind == "op" and val == "(":
            v = self._expr()
            self._expect(")")
            return v
        if kind == "op" and val == "[":
            return self._matrix()
        if kind != "id":
            raise EstimationError(f"data file: unexpected {val!r}")
        if val == "end" and self._end_stack:
            shape, k = self._end_stack[-1]
            if shape is None:
                raise EstimationError("data file: 'end' outside an index")
            return np.array([[float(shape)]])           # size along the dimension being indexed
        if val in self.vars:
            x = self.vars[val]
            if self._accept("("):
                return self._index(x)
            return x
        if val in ("NaN", "nan", "Inf", "inf", "pi"):
            const = {"nan": np.nan, "inf": np.inf, "pi": np.pi}[val.lower()]
            if self._accept("("):
                a = [int(v.item()) for v in self._args()]
                return np.full((a[0], a[-1]) if a else (1, 1), const)
            return np.array([[const]])
        if not self._accept("("):
            raise EstimationError(f"data file: unknown name {val!r}")
        args = self._args()
        return self._call(val, args)

    def _index(self, x):
        # 'end' needs the size along the indexed dimension: parse arguments one at a time
        args, k = [], 0
        start = self.pos
        nargs = self._count_args(start)
        while True:
            dim = x.size if nargs == 1 else x.shape[k]
            self._end_stack.append((dim, k))
            if self._peek() == ("op", ":") and self.tokens[self.pos + 1][1] in (",", ")"):
                self.pos += 1
                args.append(slice(None))
            else:
                args.append(self._expr())
            self._end_stack.pop()
            k += 1
            if self._accept(")"):
                break
            self._expect(",")
        conv = lambda a: a if isinstance(a, slice) else np.asarray(a, float).ravel().astype(int) - 1  # noqa: E731
        if len(args) == 1:
            flat = x.ravel(order="F")[conv(args[0])]
            if min(x.shape) == 1:                 # a vector keeps its orientation
                return flat[None, :] if x.shape[0] == 1 else flat[:, None]
            if isinstance(args[0], slice) or np.shape(args[0])[0] != 1:
                return flat[:, None]              # a(:) and column indices give a column
            return flat[None, :]
        if len(args) == 2:
            r, c = conv(args[0]), conv(args[1])
            r = np.arange(x.shape[0])[r] if isinstance(r, slice) else r
            c = np.arange(x.shape[1])[c] if isinstance(c, slice) else c
            return x[np.ix_(r, c)]
        raise EstimationError("data file: arrays with more than two dimensions are not supported")

    def _count_args(self, pos):
        depth, n = 0, 1
        while True:
            val = self.tokens[pos][1]
            kind = self.tokens[pos][0]
            if kind == "end":
                raise EstimationError("data file: unbalanced parentheses")
            if val in ("(", "["):
                depth += 1
            elif val in (")", "]"):
                if depth == 0:
                    return n
                depth -= 1
            elif val == "," and depth == 0:
                n += 1
            pos += 1

    def _call(self, name, args):
        def first_dim(x):
            return 1 if x.shape[0] == 1 else 0

        if name in self._FUNCS and len(args) == 1:
            with np.errstate(all="ignore"):
                return self._FUNCS[name](args[0])
        x = args[0] if args else None
        if name == "diff" and len(args) == 1:
            return np.diff(x, axis=first_dim(x))
        if name in ("cumsum", "cumprod") and len(args) == 1:
            return getattr(np, name)(x, axis=first_dim(x))
        if name in ("mean", "sum") and len(args) == 1:
            return getattr(np, name)(x, axis=first_dim(x), keepdims=True)
        if name in ("zeros", "ones") and args:
            a = [int(v.item()) for v in args]
            return getattr(np, name)((a[0], a[-1]))
        if name == "length" and len(args) == 1:
            return np.array([[float(max(x.shape))]])
        if name == "numel" and len(args) == 1:
            return np.array([[float(x.size)]])
        if name == "size" and len(args) == 2:
            return np.array([[float(x.shape[int(args[1].item()) - 1])]])
        raise EstimationError(f"data file: function {name!r} is not supported")

    def _matrix(self):
        rows, row = [], []
        while True:
            if self._accept("]"):
                break
            if self._accept(";"):
                rows.append(row)
                row = []
                continue
            if self._accept(","):
                continue
            row.append(self._expr())
        if row:
            rows.append(row)
        rows = [r for r in rows if r]
        if not rows:
            return np.zeros((0, 0))
        try:
            return np.vstack([np.hstack(r) for r in rows])
        except ValueError as exc:
            raise EstimationError(f"data file: inconsistent matrix dimensions ({exc})") from None


_SCRIPT_CACHE: dict = {}         # the last self-contained data script the interpreter ran
_M_DATA_CACHE = OrderedDict()      # parsed .m data files: the posterior smoother reloads the data for every draw


def _libm_elem(x, npf, mf):
    """Elementwise ``log``/``exp``/``log10`` of a data file: in Octave mode the C library's function of every element, as
    Octave computes it (numpy's vectorised versions differ from it in the last bit for some arguments; e.g. the logged data of
    kalman_filter_smoother/compare_results_simulation/fsdat_simul_logged.m); arguments outside the real domain (or a
    non-real array) as numpy gives them."""
    x = np.asarray(x)
    if not _rl.exact() or x.dtype != np.float64:
        return npf(x)
    with np.errstate(all="ignore"):
        out = npf(x)
    from . import _ckernel
    r = _ckernel.libm_array(getattr(mf, "__name__", ""), x) if out.flags.c_contiguous and out.shape == x.shape else None
    if r is not None:                       # the compiled loop: the C function's value for every element math does not raise on
        kout, nbad = r
        ko, of, xs = kout.reshape(-1), out.reshape(-1), x.reshape(-1)
        good = ~((np.isnan(ko) & ~np.isnan(xs)) | (np.isinf(ko) & np.isfinite(xs))) if nbad else slice(None)
        of[good] = ko[good]
        return out
    of = out.reshape(-1)
    for i, v in enumerate(x.reshape(-1).tolist()):
        try:
            of[i] = mf(v)
        except (ValueError, OverflowError):
            pass
    return out


_META_LINE = re.compile(r"^[ \t]*(INIT__|FREQ__|NAMES__|TEX__)[ \t]*=[ \t]*(.*?)[ \t]*;?[ \t]*(?:[%#][^\n]*)?$", re.M)


def split_m_metadata(text):
    """A dseries data script (``.m``) names its first date, frequency, variable names and TeX names in single-line statements
    (``INIT__ = '1950Q1';``, ``FREQ__ = 4;``, ``NAMES__ = {'a'; 'b'};``, ``TEX__ = {...};``): returns the script without them and
    ``{"INIT__": str, "FREQ__": int, "NAMES__": [str], "TEX__": [str]}`` of those present.  A form it cannot read is refused."""
    meta = {}

    def take(mt):
        key, val = mt.group(1), mt.group(2)
        if key == "INIT__":
            q = re.fullmatch(r"'([^'\n]*)'", val)
            if not q:
                raise EstimationError("data file: INIT__ must be a quoted date on one line")
            meta[key] = q.group(1)
        elif key == "FREQ__":
            if not re.fullmatch(r"\d+", val):
                raise EstimationError("data file: FREQ__ must be an integer")
            meta[key] = int(val)
        else:
            q = re.fullmatch(r"\{\s*((?:'[^'\n]*'\s*[;,]?\s*)*)\}", val)
            if not q:
                raise EstimationError(f"data file: {key} must be a cell array of quoted strings on one line")
            meta[key] = re.findall(r"'([^'\n]*)'", q.group(1))
        return ""
    return _META_LINE.sub(take, text), meta


def _run_data_script(path, text):
    """Run a data script with pydyn's MATLAB interpreter (no model, no Dynare functions): returns the numeric variables it leaves."""
    from . import matlab as ml
    I = ml.Interpreter(path.parent, None)
    I.steps = 0
    try:
        body, funcs = ml.parse(split_m_metadata(text)[0])
        sc = I.base
        sc.funcs = dict(funcs)
        I.exec_block(body, sc)
    except ml.Unsupported as exc:
        raise EstimationError(f"data file: {exc}") from None
    except ml.MatlabError as exc:
        raise EstimationError(f"data file: MATLAB error: {exc}") from None
    out = {}
    for k, v in sc.vars.items():
        if isinstance(v, (np.ndarray, float, int, np.floating, np.bool_)) and not isinstance(v, bool):
            a = np.asarray(v, float)
            out[k] = a if a.ndim == 2 else a.reshape(1, -1)
    return out


_PURE_FUNCS = frozenset("reshape zeros ones nan NaN NA inf Inf log exp size length numel end transpose".split())


@functools.lru_cache(maxsize=8)
def _self_contained_names(text):
    """The identifiers of a data script whose result depends on its text only: every name in it is assigned by one of its own statements or
    is one of a few pure functions.  None for any other script (or one with a quote before a comment sign, not analysed)."""
    lines = []
    for ln in text.splitlines():
        k = min((i for i in (ln.find("%"), ln.find("#")) if i >= 0), default=len(ln))
        if k < len(ln) and ("'" in ln[:k] or '"' in ln[:k]):
            return None
        lines.append(ln[:k])
    code = re.sub(r"(?m)^([ \t]*)clear((?:[ \t]+[A-Za-z_]\w*)+[ \t]*;?[ \t]*)$", r"\1\2", "\n".join(lines))      # clear <own variables>;
    names = set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", code))
    own = set(re.findall(r"(?:^|[;\n])[ \t]*([A-Za-z_]\w*)[ \t]*=(?!=)", code))
    return names if names <= (own | _PURE_FUNCS) else None


def read_m_data(path) -> dict:
    """Read a MATLAB ``.m`` data file of the kind used with Dynare's ``datafile`` option: a script
    that defines one vector per observed variable, possibly through simple expressions.
    Returns ``{name: 1-D array}`` for every vector the script defines. The result of the last few files is kept,
    keyed on the file's contents (a changed file is read again)."""
    text = Path(path).read_text()
    key = (text, _rl.exact())                   # the elementary functions of the file depend on the arithmetic mode
    hit = _M_DATA_CACHE.get(key)
    if hit is None or isinstance(hit, EstimationError):       # (an exception: the simple reader cannot read this text)
        cacheable, names = True, None
        try:
            if hit is not None:
                _M_DATA_CACHE.move_to_end(key)
                raise hit.with_traceback(None)
            values = _MFile(split_m_metadata(text)[0]).run()
        except EstimationError as first:
            if hit is None:
                _M_DATA_CACHE[key] = EstimationError(str(first))
                if len(_M_DATA_CACHE) > 4:
                    _M_DATA_CACHE.popitem(last=False)
            # beyond matrix literals and simple expressions (a call of another script, nan(...), indexed assignment, reshape ...):
            # the interpreter, with no model, so that nothing but plain MATLAB runs (scripts of the data file's own folder only)
            # the result depends on other files too, unless every name is the script's own or a pure function that no file of the folder replaces
            names = _self_contained_names(split_m_metadata(text)[0])
            folder = os.fspath(Path(path).parent)
            cacheable = names is not None and not any(os.path.exists(os.path.join(folder, n + ".m")) for n in names)
            if cacheable and (_SCRIPT_CACHE.get("key") == key):
                return {k: v.copy() for k, v in _SCRIPT_CACHE["hit"].items()}
            try:
                values = _run_data_script(Path(path), text)
            except EstimationError as exc:
                raise EstimationError(f"{first} (and the interpreter cannot run the file: {exc})") from None
        hit = {k: np.asarray(v, float).ravel(order="F") for k, v in values.items() if v.ndim == 2 and min(v.shape) == 1}
        if cacheable and names is not None:
            _SCRIPT_CACHE.update(key=key, hit=hit)
        elif cacheable:
            _M_DATA_CACHE[key] = hit
            if len(_M_DATA_CACHE) > 4:
                _M_DATA_CACHE.popitem(last=False)
    else:
        _M_DATA_CACHE.move_to_end(key)
    return {k: v.copy() for k, v in hit.items()}


def _read_csv(path) -> dict:
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    header, body = [h.strip() for h in rows[0]], rows[1:]

    def num(s):
        s = s.strip()
        if s == "" or s.lower() in ("nan", "na"):
            return np.nan
        return float(s)

    out = {}
    for j, name in enumerate(header):
        try:
            out[name] = np.array([num(r[j]) if j < len(r) else np.nan for r in body])
        except ValueError:
            continue                              # a column of dates or labels
    return out


def load_data(source, varobs, base_dir=None, xls_sheet=None, xls_range=None) -> np.ndarray:
    """Return a (periods, len(varobs)) array with the observed variables in ``varobs`` order.

    ``source`` may be a dict ``{name: series}``, an array whose columns follow ``varobs``, or the
    name of a ``.m``, ``.mat`` or ``.csv`` file (extension optional, as in Dynare; relative names
    are looked up in ``base_dir``)."""
    if isinstance(source, dict):
        table = source
    elif isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        if p.suffix.lower() not in (".m", ".mat", ".csv", ".xlsx", ".xls"):
            found = [q for q in (p.with_name(p.name + ext) for ext in (".m", ".mat", ".csv", ".xls", ".xlsx")) if q.exists()]
            if len(found) != 1:
                raise EstimationError(f"data file {p}: {'no' if not found else 'more than one'} "
                                      "file with extension .m, .mat, .csv, .xls or .xlsx")
            p = found[0]
        if not p.exists():
            raise EstimationError(f"data file {p} not found")
        if p.suffix.lower() in (".xlsx", ".xls"):
            from .xlsread import read_xlsx, XlsError
            try:
                names, mat, _ = read_xlsx(p, xls_sheet, xls_range, warn=True)
            except XlsError as exc:
                raise EstimationError(f"data file {p.name}: {exc}") from None
            table = {n: mat[:, i] for i, n in enumerate(names)}
        elif p.suffix.lower() == ".m":
            table = read_m_data(p)
        elif p.suffix.lower() == ".mat":
            from .mat73 import loadmat_any as loadmat
            table = {k: v for k, v in loadmat(p, squeeze_me=True).items() if not k.startswith("__")}
        else:
            table = _read_csv(p)
    else:
        arr = np.asarray(source, float)
        if arr.ndim != 2 or arr.shape[1] != len(varobs):
            raise EstimationError(f"data array must have one column per observed variable ({len(varobs)})")
        return arr.copy()
    missing = [v for v in varobs if v not in table]
    if missing:
        raise EstimationError(f"observed variables not found in the data: {missing}")
    cols = [np.asarray(table[v], float).ravel() for v in varobs]
    if len({len(c) for c in cols}) != 1:
        raise EstimationError("observed variables have different numbers of observations")
    return np.column_stack(cols)


# ====================================================================== numerical Hessian
def hessian(func, x, gstep=(1e-2, 1.0)):
    """Numerical Hessian of a scalar function, the algorithm of Dynare's ``hessian.m``
    (Abramowitz and Stegun 25.3.23 and 25.3.27) with the same step sizes."""
    x = np.asarray(x, float)
    n = x.size
    h1 = np.maximum(np.abs(x), np.sqrt(gstep[0])) * np.finfo(float).eps ** (1 / 6) * gstep[1]
    h_1 = h1.copy()
    h1 = (x + h1) - x
    h_1 = x - (x - h_1)
    f0 = func(x)
    f1, f_1 = np.zeros(n), np.zeros(n)
    for i in range(n):
        xh = x.copy()
        xh[i] = x[i] + h1[i]
        f1[i] = func(xh)
        xh[i] = x[i] - h_1[i]
        f_1[i] = func(xh)
    temp = f1 + f_1 - f0
    hh = np.zeros((n, n))
    for i in range(n):
        hh[i, i] = (f1[i] + f_1[i] - 2 * f0) / (h1[i] * h_1[i])
        for j in range(i + 1, n):
            xp, xm = x.copy(), x.copy()
            xp[i] = x[i] + h1[i]
            xp[j] = x[j] + h_1[j]
            xm[i] = x[i] - h1[i]
            xm[j] = x[j] - h_1[j]
            hh[i, j] = hh[j, i] = -(-func(xp) - func(xm) + temp[i] + temp[j]) / (2 * h1[i] * h_1[j])
    return hh


# ====================================================================== csminwel (mode_compute=4)
# Port of matlab/optimization/{csminwel1, csminit1, bfgsi1, numgrad2, numgrad3, numgrad5, numgrad3_, numgrad5_,
# penalty_objective_function, step_length_correction}.m of Dynare 7.2: Copyright (C) 1993-2009 Christopher Sims,
# Copyright (C) 2006-2025 Dynare Team, GPL-3.0-or-later (original at http://sims.princeton.edu/yftp/optimize/).
def _csm_numgrad(pfun, f0, x, method, epsilon, replicate_dynare_bugs=False):
    """Numerical gradient by the 2, 3 or 5 point formula (``method`` 2, 3, 5; 13 and 15 are the
    variants that set a component to zero at an apparent local minimum). Returns (g, badg, evaluations)."""
    n = x.size
    g = np.zeros(n)
    badg = False
    x = x.copy()
    h = epsilon
    if method not in (2, 3, 5, 13, 15):
        raise ValueError("csminwel: unknown method for gradient evaluation (use 2, 3, 5, 13 or 15)")
    for i in range(n):
        xiold = x[i]
        if method == 2:
            x[i] = x[i] + h
            g0 = (pfun(x) - f0) / h
        elif method in (3, 13):
            x[i] = xiold + h
            f1 = pfun(x)
            x[i] = xiold - h
            f2 = pfun(x)
            g0 = 0.0 if (method == 13 and f0 < f1 and f0 < f2) else (f1 - f2) / (2 * h)
        else:
            x[i] = xiold + h
            f1 = pfun(x)
            x[i] = xiold - h
            f2 = pfun(x)
            x[i] = xiold + 2 * h
            f3 = pfun(x)
            x[i] = xiold - 2 * h
            f4 = pfun(x)
            if method == 15 and f0 < f1 and f1 < f3 and f0 < f2 and f2 < f4:
                g0 = 0.0
            else:
                g0 = (8 * (f1 - f2) + f4 - f3) / (12 * h)
        if abs(g0) < 1e15:
            g[i] = g0
        else:
            g[i] = 0.0
            badg = True
        if method != 15 or not dynare_bug("numgrad5-unrestored-x", replicate_dynare_bugs):
            x[i] = xiold
        # method 15: numgrad5_.m of Dynare 7.2 does not restore x(i) (numgrad5.m does), so every later component is
        # differentiated at a point shifted by -2h in the earlier ones; replicate_dynare_bugs reproduces that.
    return g, badg, {2: 1, 3: 2, 13: 2, 5: 4, 15: 4}[method] * n


def _csminit(pfun, x0, f0, g0, badg, H0, log):
    """Line search of csminwel (``csminit1.m``). Returns (fhat, xhat, evaluations, retcode)."""
    ANGLE, THETA, FCHANGE, MINLAMB, MINDFAC = 0.005, 0.3, 1000, 1e-9, 0.01
    fcount = 0
    lam = 1.0
    xhat, fhat = x0, f0
    g = g0
    gnorm = _rb.norm2(g)
    retcode = None
    if gnorm < 1e-12 and not badg:
        return fhat, xhat, fcount, 1
    dx = -_rb.gemv_n(H0, g)
    dxnorm = _rb.norm2(dx)
    if dxnorm > 1e12:
        log("Near-singular H problem.")
        dx = dx * FCHANGE / dxnorm
    dfhat = _rb.ddot(dx, g0)
    if not badg:
        a = -dfhat / (gnorm * dxnorm)
        if a < ANGLE:
            dx = dx - (ANGLE * dxnorm / gnorm + dfhat / (gnorm * gnorm)) * g
            dfhat = _rb.ddot(dx, g)
            dxnorm = _rb.norm2(dx)
            log(f"Correct for low angle: {a:g}")
    log(f"Predicted improvement: {-dfhat / 2:18.9f}")
    done = False
    factor = 3.0
    shrink = True
    lambda_max = np.inf
    lambda_peak = 0.0
    f_peak = f0
    while not done:
        dxtest = x0 + dx * lam
        f = pfun(dxtest)
        log(f"lambda = {lam:10.5g}; f = {f:20.7f}")
        if f < fhat:
            fhat, xhat = f, dxtest
        fcount += 1
        shrink_signal = ((not badg) and (f0 - f < max(-THETA * dfhat * lam, 0))) or (badg and (f0 - f) < 0)
        grow_signal = (not badg) and (lam > 0) and (f0 - f > -(1 - THETA) * dfhat * lam)
        if shrink_signal and (lam > lambda_peak or lam < 0):
            if lam > 0 and ((not shrink) or lam / factor <= lambda_peak):
                shrink = True
                factor = factor ** 0.6
                while lam / factor <= lambda_peak:
                    factor = factor ** 0.6
                if abs(factor - 1) < MINDFAC:
                    retcode = 2 if abs(lam) < 4 else 7
                    done = True
            if lam < lambda_max and lam > lambda_peak:
                lambda_max = lam
            lam = lam / factor
            if abs(lam) < MINLAMB:
                if lam > 0 and f0 <= fhat:
                    lam = -lam * factor ** 6
                else:
                    retcode = 6 if lam < 0 else 3
                    done = True
        elif (grow_signal and lam > 0) or (shrink_signal and lam <= lambda_peak and lam > 0):
            if shrink:
                shrink = False
                factor = factor ** 0.6
                if abs(factor - 1) < MINDFAC:
                    retcode = 4 if abs(lam) < 4 else 7
                    done = True
            if f < f_peak and lam > 0:
                f_peak = f
                lambda_peak = lam
                if lambda_max <= lambda_peak:
                    lambda_max = lambda_peak * factor * factor
            lam = lam * factor
            if abs(lam) > 1e20:
                retcode = 5
                done = True
        else:
            done = True
            retcode = 7 if factor < 1.2 else 0
    log(f"Norm of dx {dxnorm:10.5g}")
    return fhat, xhat, fcount, retcode


def _bfgsi(H0, dg, dx, log):
    """BFGS update of the inverse Hessian (``bfgsi1.m``)."""
    Hdg = _rb.gemv_n(H0, dg)
    dgdx = _rb.ddot(dg, dx)
    if abs(dgdx) > 1e-12:
        return H0 + (1 + _rb.ddot(dg, Hdg) / dgdx) * np.outer(dx, dx) / dgdx - (np.outer(dx, Hdg) + np.outer(Hdg, dx)) / dgdx
    log("bfgs update failed.")
    return H0


_CSMINWEL_MESSAGES = {0: "normal step", 1: "zero gradient", 2: "back and forth on step length never finished",
                      3: "smallest step still improving too slow", 4: "back and forth on step length never finished",
                      5: "largest step still improving too fast",
                      6: "smallest step still improving too slow, reversed gradient",
                      7: "warning: possible inaccuracy in H matrix", 8: "warning: iteration count termination",
                      -1: "Bad initial parameter."}


@_scoped
def csminwel(fcn, x0, H0=None, crit=1e-7, nit=1000, method=2, epsilon=1e-6, rand=None, verbose=False, grad=None,
             analytic=None, replicate_dynare_bugs=False, failure_exit_flag=False):
    """Christopher Sims's quasi-Newton minimiser with BFGS updates of the inverse Hessian, as shipped
    with Dynare 7.2 (``csminwel1.m``, Dynare's ``mode_compute=4``), with numerical gradients.

    ``fcn(x)`` returns ``(value, code, penalty)``: where the function is not defined ``code`` is
    non-zero and the value used is the function value at the start of the current iteration plus
    ``penalty`` (Dynare's ``penalty_objective_function``). ``H0`` is the initial inverse Hessian
    (default ``1e-4 * I``), ``crit`` the convergence criterion on the function value, ``nit`` the
    maximum number of iterations, ``method`` the gradient formula (2, 3 or 5 points; 13, 15) and
    ``epsilon`` its step; ``grad(x) -> (g, badg)`` replaces the numerical gradient (Dynare's analytic-gradient mode,
    where the objective returns its gradient). When the line search hits a "cliff" the search direction is perturbed with
    uniform random numbers: ``rand(n)`` supplies them (default: a numpy generator seeded with 0, so
    results are reproducible; Dynare uses MATLAB's stream).

    ``analytic(x) -> (value, code, penalty, gradient)`` is Dynare's ``grad=1`` mode of ``csminwel1.m`` (``mode_compute=4`` with
    ``analytic_derivation``): the first gradient is the one returned with the value at ``x0``, and every later gradient costs
    one more evaluation of the objective (counted in ``fcount``) whose gradient output is used, flagged bad where the
    evaluation fails.  Dynare 7.2 takes the gradients it needs at ``x2``, ``x3`` and ``xh`` from an evaluation at ``x1``
    (a mistake: the gradient is then that of another point); pydyn evaluates at the right point unless
    ``replicate_dynare_bugs``.

    ``failure_exit_flag``: the ``exit_flag`` the objective returns where ``code`` is non-zero (penalty_objective_function.m's
    ``cost_flag``).  dsge_likelihood returns 0 there, so a failure at ``x0`` stops csminwel1.m ("Bad initial parameter.");
    osr.objective returns 1, so the start is the penalised value ``1e8 + penalty`` and the minimisation goes on.

    Returns a dict: ``f``, ``x``, ``g`` (gradient), ``H`` (inverse Hessian approximation),
    ``iterations``, ``fcount`` (function evaluations as counted by Dynare), ``retcode``, ``message``.
    The algorithm is deterministic and reproduces Dynare's iterates evaluation by evaluation as
    long as the two objective functions agree to rounding error."""
    x0 = np.array(x0, float).ravel()
    nx = x0.size
    H = 1e-4 * np.eye(nx) if H0 is None else np.array(H0, float)
    if rand is None:
        rand = np.random.default_rng(0).random
    log = print if verbose else (lambda *_: None)
    state = {"penalty": 1e8}

    def pfun(x):
        fval, code, pen = fcn(x)
        return state["penalty"] + pen if code else fval

    def stale(x, x1):
        """The point at which Dynare's csminwel1.m (analytic gradient) re-evaluates the gradient: x1 (a bug), None = x."""
        if analytic is None or np.array_equal(x, x1):
            return None
        return x1 if dynare_bug("csminwel-analytic-gradient", replicate_dynare_bugs) else None

    def numgrad(f, x, xe=None):
        if analytic is not None:                   # csminwel1.m with grad=1: another evaluation of the objective
            _, code_, _, g_ = analytic(np.asarray(x if xe is None else xe, float))
            return np.asarray(g_, float).ravel(), bool(code_), 1
        if grad is not None:                       # analytic gradient (Dynare's grad flag): no function evaluations
            g_, badg_ = grad(np.asarray(x, float))
            return np.asarray(g_, float).ravel(), bool(badg_), 0
        return _csm_numgrad(pfun, f, x, method, epsilon, replicate_dynare_bugs)

    out = {"f": None, "x": None, "g": None, "H": None, "iterations": 0, "fcount": 0, "retcode": None, "message": ""}
    if analytic is not None:
        f0, code0, pen0, g0 = analytic(x0)
    else:
        f0, code0, pen0 = fcn(x0)
    fcount = 1
    if code0 and not failure_exit_flag:
        out.update(retcode=-1, message=_CSMINWEL_MESSAGES[-1], fcount=fcount)
        return out
    if code0:                                       # penalty_objective_function.m: fval = base_penalty + info(4)
        f0 = state["penalty"] + pen0
    if analytic is not None:
        g, badg, fc = np.asarray(g0, float).ravel(), False, 0       # the gradient comes with the first evaluation
    else:
        g, badg, fc = numgrad(f0, x0)
    fcount += fc
    x, f = x0, f0
    gh = None
    itct = 0
    done = False
    while not done:
        state["penalty"] = f
        g1 = g2 = g3 = None
        log("-----------------")
        log(f"f at the beginning of new iteration, {f:20.10f}")
        itct += 1
        f1, x1, fc, retcode1 = _csminit(pfun, x, f, g, badg, H, log)
        fcount += fc
        badg1 = badg2 = badg3 = None
        x2 = x3 = None
        if retcode1 != 1:
            if retcode1 in (2, 4):
                wall1, badg1 = True, True
            else:
                g1, badg1, fc = numgrad(f1, x1)
                fcount += fc
                wall1 = badg1
            if wall1:
                Hcliff = H + np.diag(np.diag(H) * np.asarray(rand(nx), float))
                log("Cliff.  Perturbing search direction.")
                f2, x2, fc, retcode2 = _csminit(pfun, x, f, g, badg, Hcliff, log)
                fcount += fc
                if f2 < f:
                    if retcode2 in (2, 4):
                        wall2, badg2 = True, True
                    else:
                        g2, badg2, fc = numgrad(f2, x2, stale(x2, x1))
                        fcount += fc
                        wall2 = badg2
                    if wall2:
                        log("Cliff again.  Try traversing")
                        if _rb.norm2(x2 - x1) < 1e-13:
                            f3, x3, badg3, retcode3 = f, x, True, 101
                        else:
                            gcliff = ((f2 - f1) / (_rb.norm2(x2 - x1) ** 2)) * (x2 - x1)
                            f3, x3, fc, retcode3 = _csminit(pfun, x, f, gcliff, False, np.eye(nx), log)
                            fcount += fc
                            if retcode3 in (2, 4):
                                badg3 = True
                            else:
                                g3, badg3, fc = numgrad(f3, x3, stale(x3, x1))
                                fcount += fc
                    else:
                        f3, x3, badg3, retcode3 = f, x, True, 101
                else:
                    f3, x3, badg3, retcode3 = f, x, True, 101
            else:
                f2, f3, badg2, badg3, retcode2, retcode3 = f, f, True, True, 101, 101
        else:
            f2, f3, f1, retcode2, retcode3 = f, f, f, retcode1, retcode1
        # how to pick gh and xh
        if f3 < f - crit and badg3 is False and f3 < f2 and f3 < f1:
            fh, xh, gh, badgh, retcodeh = f3, x3, g3, badg3, retcode3
        elif f2 < f - crit and badg2 is False and f2 < f1:
            fh, xh, gh, badgh, retcodeh = f2, x2, g2, badg2, retcode2
        elif f1 < f - crit and badg1 is False:
            fh, xh, gh, badgh, retcodeh = f1, x1, g1, badg1, retcode1
        else:                                     # stuck or bad gradient
            ih = int(np.argmin([f1, f2, f3]))
            fh = (f1, f2, f3)[ih]
            xh = (x1, x2, x3)[ih]
            retcodeh = (retcode1, retcode2, retcode3)[ih]
            badgh = True
            if gh is None:                        # recompute the gradient (only if none was ever accepted)
                gh, badgh, fc = numgrad(fh, xh, stale(xh, x1))
                fcount += fc
        stuck = abs(fh - f) < crit
        if (not badg) and (not badgh) and (not stuck):
            H = _bfgsi(H, gh - g, xh - x, log)
        log("----")
        log(f"Improvement on iteration {itct} = {f - fh:18.9f}")
        if itct > nit:
            log("iteration count termination")
            done = True
            retcodeh = 8
        elif stuck:
            log("improvement < crit termination")
            done = True
        if retcodeh not in _CSMINWEL_MESSAGES or retcodeh == -1:
            raise EstimationError("csminwel: unaccounted case (Dynare stops with the same error)")
        message = _CSMINWEL_MESSAGES[retcodeh]
        if verbose or done:
            log(message)
        f, x, g, badg = fh, xh, gh, badgh
    out.update(f=float(fh), x=np.array(xh), g=np.array(gh), H=H, iterations=itct, fcount=fcount, retcode=int(retcodeh),
               message=message)
    return out


# ====================================================================== results
@dataclass
class ModeResult:
    """Posterior mode (or maximum-likelihood estimate)."""
    x: np.ndarray                     # mode, ordered as Estimation.names
    names: list
    log_posterior: float              # log posterior kernel (log likelihood for ML) at the mode
    hessian: np.ndarray = None        # Hessian of minus the log posterior
    inv_hessian: np.ndarray = None    # posterior covariance approximation
    laplace: float = np.nan           # Laplace approximation of the log marginal data density
    success: bool = True
    message: str = ""
    nfev: int = 0
    scale: float = None               # mode_compute=6: the scale of the jumping distribution it tuned (Scale of gmhmaxlik.m)

    @property
    def std(self):
        """Standard deviations from the inverse Hessian (NaN if it could not be computed, for
        instance when the optimum lies on a bound)."""
        if self.inv_hessian is None:
            return np.full(len(self.x), np.nan)
        return np.sqrt(np.diag(self.inv_hessian))

    def as_dict(self):
        return dict(zip(self.names, self.x.tolist()))


@dataclass
class MCMCResult:
    draws: np.ndarray                 # (chains, replic, n_parameters)
    log_posterior: np.ndarray         # (chains, replic)
    acceptance_rate: np.ndarray       # (chains,)
    names: list
    x0: np.ndarray                    # initial point of each chain
    drop: float = 0.5
    accepted: np.ndarray = field(default=None, repr=False)   # (chains, replic) booleans
    jscale: float = None              # scale of the jumping distribution (after tuning, if any)
    jscale_vector: np.ndarray = field(default=None, repr=False)    # scale per parameter (bayestopt_.jscale)
    proposal_chol: np.ndarray = field(default=None, repr=False)    # upper Cholesky factor of the jumping covariance

    def kept(self, drop=None):
        """Draws after discarding the first ``drop`` share of every chain, pooled."""
        drop = self.drop if drop is None else drop
        first = int(np.floor(drop * self.draws.shape[1]))
        return self.draws[:, first:, :].reshape(-1, self.draws.shape[2])

    def mean(self, drop=None):
        return self.kept(drop).mean(axis=0)

    def std(self, drop=None):
        return self.kept(drop).std(axis=0, ddof=1)

    def hpd_interval(self, prob=0.9, drop=None):
        """Shortest interval containing ``prob`` of the kept draws; shape (n_parameters, 2)."""
        d = np.sort(self.kept(drop), axis=0)
        n = d.shape[0]
        m = int(np.floor(prob * n))
        width = d[m:, :] - d[:n - m, :]
        j = np.argmin(width, axis=0)
        cols = np.arange(d.shape[1])
        return np.column_stack([d[j, cols], d[j + m, cols]])

    def _table(self, drop):
        """(column names, chain and draw numbers from 1, values) with one row per draw, chain after chain."""
        chains, T, n = self.draws.shape
        first = int(np.floor(drop * T))
        ids = [(j + 1, t + 1) for j in range(chains) for t in range(first, T)]
        values = np.column_stack([self.log_posterior[:, first:].reshape(-1), self.draws[:, first:, :].reshape(-1, n)])
        return ["chain", "draw", "log_posterior", *self.names], ids, values

    def to_csv(self, path, drop=0.0) -> None:
        """Write the draws to ``path``: one row per draw with the chain and draw numbers (from 1), the log posterior and
        the parameters under their names. ``drop``: share of every chain left out at the start (default: none)."""
        names, ids, values = self._table(drop)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(names)
            for (j, t), row in zip(ids, values):
                w.writerow([j, t, *(format(v, ".17g") for v in row)])

    def to_dataframe(self, drop=0.0):
        """The table of :meth:`to_csv` as a pandas ``DataFrame`` (needs pandas)."""
        try:
            import pandas
        except ImportError:
            raise ImportError("to_dataframe needs pandas (pip install pandas); to_csv does not") from None
        names, ids, values = self._table(drop)
        out = pandas.DataFrame(values, columns=names[2:])
        out.insert(0, "draw", [t for _, t in ids])
        out.insert(0, "chain", [j for j, _ in ids])
        return out


def metropolis_hastings(log_post, x0, logpost0, chol_upper, lb, ub, innovations, uniforms, uniform_stream=False,
                        progress=None, record=None, before=None):
    """One random-walk Metropolis-Hastings chain driven by given random numbers.

    ``chol_upper`` is the upper Cholesky factor of the proposal covariance (already scaled);
    the proposal is ``last + innovations[i] @ chol_upper``. As in Dynare a proposal is evaluated
    only if it lies strictly inside the bounds, and accepted if its log posterior is finite and
    ``log(u) < log_post(proposal) - log_post(last)``.

    ``uniforms[i]`` is used for draw ``i``. With ``uniform_stream=True`` the uniforms are instead
    consumed in order, one for every proposal with a finite log posterior: that is how Dynare's
    ``posterior_sampler_iteration.m`` uses its random-number stream (``log(rand)`` is only evaluated
    then), so a chain can be reproduced from Dynare's seeds.
    ``record``: a :class:`pydyn.stopped_chains.Record` that keeps what is done; ``before``: such a record's content, the
    draws of a stopped run of this chain, from which it goes on.
    Returns (draws, log posteriors, accepted flags).
    """
    n_draws, n = innovations.shape
    draws = np.empty((n_draws, n))
    logpo = np.empty(n_draws)
    acc = np.zeros(n_draws, bool)
    last, last_lp = np.array(x0, float), float(logpost0)
    used = first = 0
    if before is not None and len(before["log_posterior"]):
        from .stopped_chains import unpack
        first = len(before["log_posterior"])
        draws[:first], logpo[:first], acc[:first] = before["draws"], before["log_posterior"], before["accepted"] != 0
        last, last_lp, used = draws[first - 1].copy(), float(logpo[first - 1]), unpack(before["state"])
        if record is not None:
            record.save(first, draws, logpo, acc, None, used)
    for i in range(first, n_draws):
        par = last + innovations[i] @ chol_upper
        if np.all(par > lb) and np.all(par < ub):
            try:
                lp = float(log_post(par))
            except Exception:                     # noqa: BLE001 - as Dynare: any failure rejects
                lp = -np.inf
        else:
            lp = -np.inf
        if lp > -np.inf:
            u = uniforms[used] if uniform_stream else uniforms[i]
            used += 1
            if np.log(u) < lp - last_lp:
                last, last_lp = par, lp
                acc[i] = True
        draws[i] = last
        logpo[i] = last_lp
        if progress is not None and ((i + 1) % progress[0] == 0 or i + 1 == n_draws):
            progress_line(progress[1], i + 1, n_draws, acc[:i + 1], last_lp)
        if record is not None and (record.due() or i + 1 == n_draws):
            record.save(i + 1, draws, logpo, acc, None, used)
    return draws, logpo, acc


# ====================================================================== reuse of the steady state and solution
_SOLVE_CACHE_SIZE = 32
#: MATLAB names that make a steady-state .m file (or the helpers beside it) depend on more than the parameters
_SS_IMPURE = re.compile(r"\b(rand|randn|randi|randperm|randg|rng|set_dynare_seed|persistent|evalin|assignin|tic|toc|"
                        r"clock|now|cputime|datestr|fopen|fread|fgetl|fscanf|textscan|load|save|input|keyboard|"
                        r"exist|isfile|dir)\b")


def _steady_state_reuse_plan(model):
    """What the exact reuse in ``Estimation.solve`` may rely on: None (no reuse), or ``(deps, written)``.

    The steady state is a deterministic function of the parameters (pydyn solves from the fixed initval guess; its
    random restarts use a freshly seeded generator), so the whole solution can be reused when the model parameters are
    unchanged (``deps`` None), except when the steady state comes from code pydyn cannot vouch for (a Python
    ``steady_state_fn`` or model functions, or a .m file using random numbers, persistent variables or files). The
    steady state alone can be reused when only parameters it does not read changed: ``deps`` are those read by the
    static model (residuals, Jacobian, auxiliary variables, the residual check) and by a ``steady_state_model`` block
    calling only built-in functions; ``written`` the parameters the block assigns. With a .m file, external functions
    or Ramsey models ``deps`` is None."""
    from . import steady as _st, optimal_policy
    if _st.WARM_START or model.steady_state_fn is not None or getattr(model, "functions", None):
        return None
    pure_file = True
    ss_file = None
    if model.steady_state_model is None:
        ss_file = getattr(model, "steady_state_file", None)
    if ss_file is not None:
        try:
            texts = [ss_file.read_text(errors="replace")] + [f.read_text(errors="replace") for f in
                                                             ss_file.parent.glob("*.m") if f != ss_file]
        except OSError:
            return None
        pure_file = not any(_SS_IMPURE.search(re.sub(r"%[^\n]*", "", t)) for t in texts)
        if not pure_file:
            return None
    deps = None
    written = np.zeros(0, int)
    if ss_file is None and not optimal_policy.is_ramsey(model) and not getattr(model, "_ext_names", None):
        src = model.source
        read = set()
        for mt in re.finditer(r"^def (static_\w+)\(.*?(?=^def |\Z)", src, re.M | re.S):
            read |= {int(k) for k in re.findall(r"params\[(\d+)\]", mt.group(0))}
        ok = True
        wr = set()
        if model.steady_state_model is not None:
            known = set(_st.NAMESPACE) | set(model.endo_names) | set(model.exo_names) | set(model.param_names)
            for lhs, rhs in model.steady_state_model:
                names = [lhs] if isinstance(lhs, str) else list(lhs)
                for name in re.findall(r"[A-Za-z_]\w*", str(rhs)):
                    if name in model._ip:
                        read.add(model._ip[name])
                    elif name not in known:
                        ok = False                       # a helper function: it may read any parameter
                for name in names:
                    known.add(name)
                    if name in model._ip:
                        wr.add(model._ip[name])
        if ok:
            deps = np.array(sorted(read), int)
            written = np.array(sorted(wr), int)
    return deps, written


def _mh_chain(job, record=None):
    log_post, x0, lp0, chol_prop, lb, ub, eps, u, uniform_stream, progress, before = job
    return metropolis_hastings(log_post, x0, lp0, chol_prop, lb, ub, eps, u, uniform_stream=uniform_stream,
                               progress=progress, record=record, before=before)


def _sample_extras(sample):
    """``parallel_workers`` and ``progress`` of :meth:`Estimation.sample`, set for the one call."""
    @functools.wraps(sample)
    def wrapper(self, *args, parallel_workers=None, progress=False, **kw):
        workers, before = self.parallel_workers, getattr(self, "_progress", None)
        if parallel_workers is not None:
            self.parallel_workers = parallel_workers
        self._progress = (1000 if progress is True else int(progress)) if progress else None
        try:
            return sample(self, *args, **kw)
        finally:
            self.parallel_workers, self._progress = workers, before
    sig = inspect.signature(sample)
    old = list(sig.parameters.values())
    new = [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=d) for n, d in (("parallel_workers", None), ("progress", False))]
    wrapper.__signature__ = sig.replace(parameters=old[:-1] + new + old[-1:])
    return wrapper


def progress_line(chain: int, done: int, total: int, accepted, log_post) -> None:
    print(f"chain {chain + 1}: {done}/{total} draws, acceptance {np.mean(accepted):.3f}, log posterior {log_post:.4f}", flush=True)


class _persistent_state_kept:
    """An evaluation of the objective that Dynare does not make must leave the persistent state of Dynare's functions as it
    was: the previous solution discretionary_policy_1.m starts from (``Hold``) and the fixed point lyapunov_symm.m starts
    from (``X``, ``method1``)."""
    _KEYS = ("_dp_Hold", "_lyap_fp")

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        import copy
        d = self.model.__dict__
        self.saved = {k: copy.deepcopy(d[k]) for k in self._KEYS if k in d}
        return self

    def __exit__(self, *exc):
        d = self.model.__dict__
        for k in self._KEYS:
            d.pop(k, None)
        d.update(self.saved)
        return False


class _ParallelGradient:
    """``optim=('UseParallel', true)`` for the finite-difference gradients of fmincon and fminunc (``estimation`` with
    ``mode_compute`` 1 or 3, ``osr`` with ``opt_algo`` 1 or 3): the ``batch(points)`` function it calls for the points of one gradient, which evaluates the objective
    at all of them in forked worker processes and returns the values in the order of ``points``.

    ``owner`` is the object that owns the objective (the :class:`Estimation`, or the OSR problem's adapter): it provides
    ``parallel_workers``, ``_pg_size`` (the number of parameters), ``_parallel_blocker()``, ``_pg_eval(theta)`` (``(value,
    state)``, run in a worker) and ``_pg_absorb(states)`` (what the evaluations left behind, for the parent).

    Only the scheduling changes.  The workers are forks of this process, so they hold the model, the data and the objective as
    they are now (nothing is pickled per evaluation); each evaluation is a pure function of its parameter vector, so it gives
    the same bits in a worker as in this process, and the optimiser then forms the gradient from the values with the same
    arithmetic in the same order as in the serial run.  What an evaluation leaves behind in the estimation object (the reason
    of a failure, the counts of the solution cache) is copied back from the last point / added up, and the number of
    evaluations is counted here.  Objectives whose value depends on the evaluations before it (``Estimation._parallel_blocker``)
    are evaluated serially, with a note (once per run), and so are all evaluations when no worker process can be started or one
    of them dies (the batch is then recomputed here, the numbers being the same).  ``est.last_parallel`` records what happened."""

    def __init__(self, est, enabled, nfev, command="estimation"):
        self.command = command
        self.est, self.enabled, self.nfev = est, bool(enabled), nfev
        self.batch = None
        self.pool = None
        self.info = {"requested": self.enabled, "workers": 1, "batches": 0, "evaluations": 0, "serial_reason": None}

    def _note(self, reason):
        self.info["serial_reason"] = reason
        noted = self.est.__dict__.setdefault("_parallel_noted", set())
        if reason not in noted:
            noted.add(reason)
            from .dynare_bugs import warn_outer       # not swallowed by the results layer's silencing; once per run
            warn_outer(f"{self.command}: optim 'UseParallel': {reason}; the objective is evaluated serially (the results are the "
                       "same, only the speed differs)", _parallel.ParallelFallbackWarning, stacklevel=4)

    def __enter__(self):
        est = self.est
        est.last_parallel = self.info
        if not self.enabled:
            return self
        w = est.parallel_workers
        w = _parallel.cpu_count() if w is None else int(w)
        w = max(1, min(w, _parallel.cpu_count(), 2 * max(est._pg_size, 1)))
        self.info["workers"] = w
        if w <= 1:
            self.info["serial_reason"] = "one worker"
            return self
        if not _parallel.available():
            self._note("worker processes are not available here (fork needs Linux; PYDYN_PARALLEL=0 switches them off)")
            return self
        why = est._parallel_blocker()
        if why:
            self._note(why)
            return self
        self.batch = self._run
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        return False

    def _work_fn(self):
        return self.est._pg_eval

    def _run(self, points):
        est = self.est
        res = None
        if self.pool is None and not self.info.get("_failed"):
            self.pool = _parallel.EvalPool(self._work_fn(), self.info["workers"])
        if self.pool is not None:
            res = self.pool.map(points)
            if res is None:
                self.info["_failed"] = True
                self._note(f"the worker processes failed ({self.pool.broken})")
                self.pool = None
        if res is None:
            self.nfev[0] += len(points)
            return [float(est._pg_eval(q)[0]) for q in points]
        self.nfev[0] += len(points)
        self.info["batches"] += 1
        self.info["evaluations"] += len(points)
        est._pg_absorb([r[1] for r in res])
        return [float(r[0]) for r in res]


def _as_flag(v):
    """A flag as the preprocessor's JSON or options_ holds it (``'true'``, 1, ``[1]``)."""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else False
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1")
    return bool(v)


# ====================================================================== the estimation object
_DEFAULTS = dict(
    datafile=None, first_obs=1, nobs=None, loglinear=False, logdata=False, prefilter=0, presample=0,
    lik_init=1, diffuse_filter=False, kalman_algo=0, fast_kalman_filter=False, conditional_likelihood=False, kalman_tol=1e-10, diffuse_kalman_tol=1e-6,
    riccati_tol=1e-6, qz_criterium=None, qz_zero_threshold=None, prior_trunc=0.0, Harvey_scale_factor=10.0,
    lyapunov_complex_threshold=1e-15, rescale_prediction_error_covariance=False, lyapunov_fp=False,
    lyapunov_fixed_point_tol=1e-10, lyapunov_db=False, lyapunov_doubling_tol=1e-16, lyapunov_srs=False,
    skewed_kalman=None, gstep=(1e-2, 1.0), order=1, use_univariate_filters_if_singularity_is_detected=True,
    # posterior mode (Estimation.mode); mode_compute=None means "not given in the .mod file"
    mode_compute=None, mode_file=None, optim=None, additional_optimizer_steps=(), cova_compute=True,
    use_penalized_objective_for_hessian=False, gradient_method=2, gradient_epsilon=1e-6,
    # Metropolis-Hastings (Estimation.sample)
    mh_replic=20000, mh_nblck=2, mh_jscale=None, mh_drop=0.5, mh_init_scale_factor=2.0, mh_init_scale=None,
    mcmc_jumping_covariance="hessian", mh_tune_jscale=None, mh_tune_guess=None,
    posterior_sampling_method="random_walk_metropolis_hastings", posterior_sampler_options=None,
    # posterior analysis (pydyn.posterior, pydyn.posterior_plots)
    mh_conf_sig=0.9, sub_draws=None, posterior_max_subsample_draws=1200,
    taper_steps=(4, 8, 15), geweke_interval=(0.2, 0.5), raftery_lewis_diagnostics=False,
    raftery_lewis_qrs=(0.025, 0.005, 0.95), brooks_gelman_plotrows=3,
    bayesian_irf=False, irf=40, relative_irf=False, irf_shocks=None,
    mode_check=False, mode_check_neighbourhood_size=0.5, mode_check_symmetric_plots=True,
    mode_check_number_of_points=20, huge_number=1e7,
    # posterior distributions of endogenous statistics (pydyn.posterior_moments)
    moments_varendo=False, ar=5, nodecomposition=False, conditional_variance_decomposition=(),
    contemporaneous_correlation=False, endo_vars_for_moment_computations_in_estimation=None,
    smoother=False, filtered_vars=False, filter_step_ahead=(),
    # time-varying shock variances (pydyn.heteroskedastic); endogenous prior (pydyn.endogenous_prior)
    heteroskedastic_filter=False, endogenous_prior=False,
    # ... its settings, pydyn's own (None: the default)
    endogenous_prior_observations=None, endogenous_prior_finite_sample=None, endogenous_prior_lags=None,
    # estimated initial states (dynare_estimation_init.m lines 95-120): the initial states are parameters 'init <name>'
    estimate_initial_states_endogenous_prior=False,
    # DSGE-VAR (pydyn.dsge_var): dsge_var is the calibrated weight, "NaN"/True when it is estimated
    dsge_var=None, dsge_varlag=4,
)
#: names used in the preprocessor's JSON (or old names) -> option names of the manual used here
def _check_keywords(est, model, options) -> None:
    """A keyword of an estimation class that is no option at all is an error (the options of the .mod file were checked by
    the preprocessor; an option of Dynare that pydyn does not act on is reported further down)."""
    from .options import check_names, COSMETIC
    from .option_policy import SPECS
    spec = SPECS["estimation"]
    known = set(_DEFAULTS) | set(_ALIASES) | set(_ALIASES.values()) | set(spec["honoured"]) | set(spec["harmless"]) \
        | set(spec["refused"]) | COSMETIC | {"analytic_derivation", "mh_tune_jscale.status", "steady_state_reuse",
                                             "heteroskedastic_steady_state_gain", "parallel_workers", "order"}
    own = {n for c in type(est).__mro__ if "__init__" in vars(c) for n, p in inspect.signature(c.__init__).parameters.items()
           if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) and n not in ("self", "model", "data", "method", "mom")}
    given = [k for k in options if k not in known and k not in model.options.get("estimation", {})
             and k not in getattr(est, "_mod_option_names", ())
             and not k.startswith(("posterior_sampler_options.", "skewed_kalman.", "particle.", "irf_opt."))]
    check_names(given, sorted(known | own), type(est).__name__)


_ALIASES = {"conditional_likelihood.status": "conditional_likelihood", "mh_nblocks": "mh_nblck", "harvey_scale_factor": "Harvey_scale_factor",
            "MCMC_jumping_covariance": "mcmc_jumping_covariance", "optim_opt": "optim",
            "hessian.use_penalized_objective": "use_penalized_objective_for_hessian",
            "convergence.geweke.geweke_interval": "geweke_interval", "convergence.geweke.taper_steps": "taper_steps",
            "convergence.rafterylewis.indicator": "raftery_lewis_diagnostics",
            "convergence.rafterylewis.qrs": "raftery_lewis_qrs",
            "convergence.brooksgelman.plotrows": "brooks_gelman_plotrows",
            "mode_check.status": "mode_check", "mode_check.neighbourhood_size": "mode_check_neighbourhood_size",
            "mode_check.symmetric_plots": "mode_check_symmetric_plots",
            "mode_check.number_of_points": "mode_check_number_of_points",
            "posterior_sampler_options.posterior_sampling_method": "posterior_sampling_method",
            "posterior_sampler_options.sampling_opt": "posterior_sampler_options",
            "mh_tune_jscale.target": "mh_tune_jscale", "mh_tune_jscale.guess": "mh_tune_guess"}
#: options that must keep their list form
_VECTOR_OPTIONS = {"gstep", "additional_optimizer_steps", "taper_steps", "geweke_interval", "raftery_lewis_qrs", "irf_shocks",
                   "conditional_variance_decomposition", "filter_step_ahead"}
#: who acts on an option when it is not Estimation itself (documentation and option_report())
_HONOURED_BY = {
    "mode()": ["mode_compute", "mode_file", "optim", "additional_optimizer_steps", "cova_compute",
               "use_penalized_objective_for_hessian", "gradient_method", "gradient_epsilon", "gstep"],
    "sample()": ["mh_replic", "mh_nblck", "mh_jscale", "mh_drop", "mh_init_scale_factor", "mh_init_scale",
                 "mcmc_jumping_covariance", "mh_tune_jscale", "mh_tune_guess", "posterior_sampling_method",
                 "posterior_sampler_options"],
    "pydyn.posterior": ["mh_conf_sig", "sub_draws", "posterior_max_subsample_draws", "taper_steps", "geweke_interval",
                        "raftery_lewis_diagnostics", "raftery_lewis_qrs", "bayesian_irf", "irf", "relative_irf",
                        "irf_shocks", "mode_check", "mode_check_neighbourhood_size", "mode_check_symmetric_plots",
                        "mode_check_number_of_points", "huge_number"],
    "pydyn.posterior_plots": ["brooks_gelman_plotrows"],
    "pydyn.posterior_moments": ["moments_varendo", "ar", "nodecomposition", "conditional_variance_decomposition",
                                "contemporaneous_correlation", "endo_vars_for_moment_computations_in_estimation",
                                "smoother", "filtered_vars", "filter_step_ahead"],
}
#: mode_compute values: ported algorithm, scipy stand-in, or not available
_MODE_COMPUTE_EQUIVALENTS = {}


class _QuotedStr(str):
    """A value that was written in quotes in the ``optim`` string (a MATLAB char array, not a logical or a number)."""


def _use_parallel_flag(val) -> bool:
    """The value of ``optim=('UseParallel', value)`` as MATLAB's ``optimoptions`` takes it: a logical scalar (``true``,
    ``false``) or the number 1 or 0.  Anything else (a quoted string, a vector, another number) is an error, as in
    ``optimoptions('fmincon', 'UseParallel', ...)``; Dynare itself does not look at the value."""
    v = val
    if isinstance(v, str) and not isinstance(v, _QuotedStr):
        t = v.strip().lower()
        v = {"true": True, "false": False}.get(t, v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, str) and v in (0, 1):
        return bool(v)
    if not isinstance(v, (str, int, float, np.integer, np.floating)) and np.size(v) == 1:
        try:
            return _use_parallel_flag(np.asarray(v).ravel()[0].item())
        except (TypeError, ValueError, AttributeError):
            pass
    shown = f"'{val}'" if isinstance(val, str) else repr(val)
    raise EstimationError(f"optim: invalid value {shown} for the option 'UseParallel': it must be a logical scalar (true or false, "
                          "or 1 or 0)")


def refuse_use_parallel(opt, command, error=None):
    """``optim=('UseParallel', true)`` is honoured by fmincon and fminunc in the posterior-mode search of ``estimation``
    (``mode_compute`` 1 and 3) and in ``osr`` (``opt_algo`` 1 and 3).  Every other place where Dynare 7.2 forwards ``optim`` to an optimiser and pydyn has the
    command (the prior-mode maximisation, the block optimiser of the tailored random-block sampler, ``pac.estimate.nls``)
    refuses a true value with this message instead of ignoring it; false (what they do anyway) is accepted.  ``opt`` is the dict of option names and values (or its string)."""
    d = _parse_optim(opt) if not isinstance(opt, dict) else opt
    for k in d:
        if str(k).lower() == "useparallel":
            if _use_parallel_flag(d[k]):
                raise (error or EstimationError)(
                    f"{command}: optim 'UseParallel' is not supported here: pydyn honours it only for fmincon and fminunc in "
                    "estimation (mode_compute=1, 3) and osr (opt_algo=1, 3), and does not ignore an option it does not honour; remove it or set "
                    "it to false")


#: options_.<structure> of the optimisers and the ``optim`` names of their fields (dynare_minimize_objective.m)
_OPTIMIZER_STRUCTS = {
    2: ("saopt", {k: k for k in ("neps", "rt", "MaxIter", "TolFun", "verbosity", "initial_temperature", "ns", "nt", "step_length_c",
                                 "initial_step_length")}),
    4: ("csminwel", {"tolerance.f": "TolFun", "maxiter": "MaxIter", "verbosity": "verbosity", "Save_files": "SaveFiles"}),
    5: ("newrat", {"tolerance.f": "TolFun", "tolerance.gstep": "TolGstep", "tolerance.gstep_rel": "TolGstepRel", "hess": "Hessian",
                   "maxiter": "MaxIter", "robust": "robust", "verbosity": "verbosity", "Save_files": "SaveFiles"}),
    6: ("gmhmaxlik", {"iterations": "NumberOfMh", "number": "ncov-mh", "nscale": "nscale-mh", "nclimb": "nclimb-mh",
                      "target": "AcceptanceRateTarget"}),
    8: ("simplex", {"tolerance.f": "TolFun", "tolerance.x": "TolX", "maxiter": "MaxIter", "maxfcall": "MaxFunEvals",
                    "maxfcallfactor": "MaxFunEvalFactor", "delta_factor": "InitialSimplexSize", "verbosity": "verbosity"}),
    9: ("cmaes", {"TolFun": "TolFun", "TolX": "TolX", "MaxIter": "MaxIter", "MaxFunEvals": "MaxFunEvals"}),
    10: ("simpsa", {"TOLFUN": "TolFun", "TOLX": "TolX", "TEMP_END": "EndTemperature", "MAX_ITER_TOTAL": "MaxIter",
                    "MAX_FUN_EVALS": "MaxFunEvals",
                    **{k: "@" + k for k in ("COOL_RATE", "INITIAL_ACCEPTANCE_RATIO", "MIN_COOLING_FACTOR", "MAX_ITER_TEMP",
                                            "MAX_ITER_TEMP_FIRST", "MAX_ITER_TEMP_LAST", "MAX_TIME")}}),
    101: ("solveopt", {k: k for k in ("TolX", "TolFun", "MaxIter", "verbosity", "TolXConstraint", "SpaceDilation", "LBGradientStep")}),
}


@functools.lru_cache(maxsize=None)
def _struct_defaults(name):
    """``((field, default), ...)`` of ``options_.<name>`` (default_option_values.m); nested fields with a dot."""
    from .results import default_options
    out = []

    def walk(o, prefix):
        for k, v in o.items():
            if hasattr(v, "items"):
                walk(v, prefix + k + ".")
            else:
                out.append((prefix + k, v))
    walk(default_options()[name], "")
    return tuple(out)


def _parse_optim(spec) -> dict:
    """The ``optim`` option: Dynare's ``('NAME', VALUE, ...)`` string from the JSON, a dict, or a
    sequence of names and values."""
    if not spec:
        return {}
    if isinstance(spec, dict):
        return dict(spec)
    if isinstance(spec, str):
        items = [t.strip() for t in re.split(r",(?![^\[\(]*[\]\)])", spec.replace("''", "'")) if t.strip()]
    else:
        items = list(spec)
    if len(items) % 2:
        raise EstimationError(f"optim: expected pairs of names and values, got {spec!r}")
    out = {}
    for name, val in zip(items[::2], items[1::2]):
        name = str(name).strip().strip("'\"")
        if isinstance(val, str):
            quoted = val.strip()[:1] in ("'", '"')
            v = val.strip().strip("'\"")
            try:
                if not quoted:                      # 1D-6: MATLAB's other exponent letter
                    v = re.sub(r"(?<=[\d.])[dD](?=[+-]?\d)", "e", v)
                val = float(v)
                val = int(val) if np.isfinite(val) and val == int(val) and "." not in v and "e" not in v.lower() else val
            except ValueError:
                val = v
            if quoted and name.lower() == "useparallel":
                val = _QuotedStr(v)                 # 'true' is a char array, which optimoptions rejects (true is a logical)
        out[name] = val
    return out


def eval_matrix_expression(text, what="eval"):
    """The small subset of MATLAB that ``eval(options_list{i,2})`` needs for ``optim=('InitialInverseHessian','eye(9)*.0001')``:
    numbers, ``eye/zeros/ones/diag``, matrix literals, ``+ - * / .* ./ .^ ^`` and the transpose ``'``. Other names (workspace
    variables, functions) are refused: pydyn does not evaluate arbitrary text of an option string."""
    toks = re.findall(r"\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\.[*/^]|[A-Za-z_]\w*|[-+*/^()\[\],;']|\S", text)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take(t=None):
        v = peek()
        if v is None or (t is not None and v != t):
            raise EstimationError(f"optim: cannot evaluate {text!r} ({what})")
        pos[0] += 1
        return v

    def expr():
        a = term()
        while peek() in ("+", "-"):
            op = take()
            b = term()
            a = a + b if op == "+" else a - b
        return a

    def term():
        a = unary()
        while peek() in ("*", "/", ".*", "./"):
            op = take()
            b = unary()
            if op == "*":
                a = a * b if np.ndim(a) == 0 or np.ndim(b) == 0 else a @ b
            elif op == "/":
                a = a / b if np.ndim(b) == 0 else np.linalg.solve(np.atleast_2d(b).T, np.atleast_2d(a).T).T
            elif op == ".*":
                a = a * b
            else:
                a = a / b
        return a

    def unary():
        if peek() in ("+", "-"):
            op = take()
            v = unary()
            return v if op == "+" else -v
        return power()

    def power():
        a = atom()
        while peek() in ("^", ".^", "'"):
            op = take()
            if op == "'":
                a = np.atleast_2d(a).T
                continue
            b = unary()
            a = np.linalg.matrix_power(a, int(b)) if op == "^" and np.ndim(a) == 2 else np.power(a, b)
        return a

    def args():
        out = []
        take("(")
        if peek() != ")":
            out.append(expr())
            while peek() == ",":
                take()
                out.append(expr())
        take(")")
        return out

    def atom():
        t = peek()
        if t is None:
            raise EstimationError(f"optim: cannot evaluate {text!r} ({what})")
        if t == "(":
            take()
            v = expr()
            take(")")
            return v
        if t == "[":
            take()
            rows, row = [], []
            while peek() != "]":
                if peek() == ";":
                    take(); rows.append(row); row = []
                elif peek() == ",":
                    take()
                else:
                    row.append(np.atleast_2d(expr()))
            take("]")
            if row:
                rows.append(row)
            return np.block([r for r in rows if r]) if rows else np.zeros((0, 0))
        if re.fullmatch(r"\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?", t):
            take()
            return float(t)
        if t in ("eye", "zeros", "ones", "diag"):
            take()
            a = args()
            if t == "diag":
                v = np.asarray(a[0], float)
                return np.diag(v.ravel()) if min(v.shape or (1,)) == 1 else np.diag(np.diag(v))
            shape = (int(a[0]), int(a[0]) if len(a) == 1 else int(a[1]))
            return np.eye(*shape) if t == "eye" else (np.zeros(shape) if t == "zeros" else np.ones(shape))
        raise EstimationError(f"optim: {text!r}: pydyn evaluates only numbers, eye, zeros, ones, diag and matrix literals ({t!r} is not one)")
    v = expr()
    if peek() is not None:
        raise EstimationError(f"optim: cannot evaluate {text!r} ({what})")
    return np.asarray(v, float)


#: dsge_likelihood.m: the error codes whose info(2) is the penalty (when finite); every other code is penalised by 0.1
_INFO2_PENALTY_CODES = frozenset({3, 4, 5, 6, 19, 20, 21, 23, 26, 81, 84, 85, 86, 401, 402, 403, 411, 412, 413})


def _info_penalty(code, info2):
    """``info(4)`` of dsge_likelihood.m after ``dynare_resolve`` returned ``info(1:2) = [code, info2]``."""
    try:
        v = float(info2)
    except (TypeError, ValueError):
        return 0.1
    return v if code in _INFO2_PENALTY_CODES and np.isfinite(v) else 0.1


class _Rejected(Exception):
    """Raised inside an evaluation when the parameter vector cannot be used. ``code`` and ``penalty``
    are Dynare's ``info(1)`` and ``info(4)`` of ``dsge_likelihood.m`` (the penalty is what csminwel
    adds to the last function value outside the domain)."""

    def __init__(self, message, code=0, penalty=0.1, info=None):
        super().__init__(message)
        self.code, self.penalty = int(code), float(penalty)
        # Dynare's info vector where more than info(1) is known (get_error_message shows info(2), info(3) for some codes)
        self.info = tuple(info) if info is not None else (int(code),)


def nanmean0(a):
    """``nanmean(a)`` down the columns as Octave computes it: the sum of the non-NaN values taken in sequence (a running sum,
    not numpy's pairwise blocks), divided by their count."""
    a = np.asarray(a, float)
    ok = ~np.isnan(a)
    # (cumsum adds one row after the other; + 0.0: the running sum starts at 0, so that it is never -0)
    acc = np.cumsum(np.where(ok, a, 0.0), axis=0)[-1] + 0.0 if a.shape[0] else np.zeros(a.shape[1:])
    cnt = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def _pd_penalty(A):
    """``ispd.m``: minus the sum of the negative eigenvalues."""
    if not np.isfinite(A).all():
        return 1.0
    ev = np.linalg.eigvalsh(A)
    return float(np.sum(-ev[ev < 0]))


def steady_state_introduced_nan(model, p_in, p_out) -> bool:
    """``evaluate_steady_state_file.m`` (lines 61-70, info 24): the steady-state computation rejects a parameter vector only
    when it changed the parameters and made NaN a parameter that was not NaN before (``isnan(params(~isnan(params)) -
    params1(~isnan(params)))``). Parameters that were NaN from the start and that the model does not use (Smets-Wouters 2007's
    ``ccs``, ``cinvs``) are not an error. ``dsge_prior_weight`` is left out: ``dsge_var=Inf`` makes it infinite on purpose."""
    p = np.array(p_in, float).ravel()
    p1 = np.array(p_out, float).ravel()
    if p.shape != p1.shape:
        return True
    if p.tobytes() == p1.tobytes() or np.isfinite(p1).all() and np.isfinite(p).all():      # no change, or no NaN
        return False
    ip = getattr(model, "_ip", {}) or {}
    if "dsge_prior_weight" in ip:
        k = ip["dsge_prior_weight"]
        p, p1 = np.delete(p, k), np.delete(p1, k)
    d = np.abs(p1 - p)
    d = d[~np.isnan(d)]
    updated = (d.size > 0 and float(d.max()) > 1e-12) or not np.array_equal(np.isnan(p1), np.isnan(p))
    if not updated:
        return False
    keep = ~np.isnan(p)
    return bool(np.any(np.isnan(p[keep] - p1[keep])))


def note_unused_lik_init(options, where, instead):
    """Say that ``lik_init``/``diffuse_filter`` do nothing with a likelihood that does not start from the Kalman filter's initial covariance
    matrix (Dynare 7.2 says nothing)."""
    if int(options["lik_init"]) != 1 and not options["estimate_initial_states_endogenous_prior"]:
        given = "diffuse_filter" if options.get("diffuse_filter") else f"lik_init = {int(options['lik_init'])}"
        warn_outer(f"{given} has no effect on the likelihood with {where}, as in Dynare: {instead}.", UserWarning)


class Estimation:
    """Estimation problem for a first-order approximated model.

    Parameters
    ----------
    model : pydyn.Model
        Must contain ``varobs`` and an ``estimated_params`` block.
    data : optional
        Dict ``{name: series}``, array (periods x observed variables, columns in ``varobs`` order)
        or a file name. Default: the ``datafile`` option of the ``estimation`` command, looked up
        next to the ``.mod`` file. NaN marks a missing observation.
    options : keyword arguments overriding those of the ``estimation`` command, with Dynare's
        names: ``first_obs``, ``nobs``, ``loglinear``, ``logdata``, ``prefilter``, ``presample``,
        ``lik_init``, ``diffuse_filter``, ``kalman_tol``, ``riccati_tol``, ``qz_criterium``,
        ``prior_trunc``, ``mh_replic``, ``mh_nblocks``, ``mh_jscale``, ``mh_drop``, ...

    Subclassing
    -----------
    Two methods are documented extension points; subclasses (e.g. ``pydyn.occbin_estimation``) may
    override them, and their names and signatures are kept stable:

    ``_minus_loglik(theta, return_lik=False)``
        minus the log likelihood at ``theta`` (with ``return_lik=True``: ``(minus log likelihood,
        log density of each observation after the presample)``); raise ``_Rejected(message, code,
        penalty)`` where the likelihood is not defined. ``log_likelihood``, ``log_posterior``,
        ``objective``, ``mode`` and ``sample`` all go through it.
    ``smoother(theta)``
        smoothed variables, shocks and measurement errors at ``theta`` (see its docstring).

    A model with ``occbin_constraints`` is refused unless the subclass sets the class attribute
    ``handles_occbin = True``.
    """

    #: dynare_estimation_init.m's checks of skewed shocks against kalman_algo (method_of_moments does not make them)
    checks_skewness = True

    def __init__(self, model, data=None, **options):
        from . import options as _opt
        if not getattr(type(self), "handles_occbin", False):
            _opt.refuse_occbin(model, "Estimation")
        _check_keywords(self, model, options)
        self.model = model
        #: options_.aim_solver: the first-order solutions come from AIM (stochastic_solvers.m tries it first)
        self._aim = aim_solver_set(model)
        #: pydyn extension (no Dynare counterpart): reuse the steady state and first-order solution when the parameters
        #: they depend on have not changed (exact: same result as recomputing). False recomputes at every evaluation,
        #: as Dynare does. Default from pydyn.dynare(..., steady_state_reuse=...), else True.
        self.steady_state_reuse = bool(options.pop("steady_state_reuse", getattr(model, "_steady_state_reuse", True)))
        self.solve_cache_stats = {"solution": 0, "steady_state": 0, "computed": 0}
        #: pydyn extension (default False, as Dynare): with heteroskedastic_filter, allow the Kalman filter's switch to the
        #: steady-state gain once the shock variances stay constant to the end of the sample (approximate, like the switch
        #: with constant variances: the likelihood moves by the riccati_tol approximation).
        self.heteroskedastic_steady_state_gain = bool(options.pop("heteroskedastic_steady_state_gain",
                                                                  getattr(model, "_heteroskedastic_steady_state_gain", False)))
        #: pydyn extension: processes for independent MCMC chains (None: automatic, on Linux; 1: one after the other).
        #: The draws are the same either way.
        self.parallel_workers = options.pop("parallel_workers", getattr(model, "_parallel_workers", None))
        self._solve_cache, self._ss_cache, self._reuse_plan_ = OrderedDict(), OrderedDict(), False
        opts = dict(_DEFAULTS)
        raw = dict(model.options.get("estimation", {}))
        raw.update(options)
        # MATLAB lines that were said to be honoured when the file was loaded, because other functions read them
        if raw.get("qz_criterium") is None:
            v = _opt.matlab_option(model, "qz_criterium")
            if v is not None and np.size(v):
                raw["qz_criterium"] = float(np.ravel(v)[0])
        if (_opt.matlab_option(model, "solve_algo") is not None and model.steady_state_model is None and model.steady_state_fn is None
                and not (model.steady_state_file and Path(model.steady_state_file).exists())):
            _opt.warn_once(model, "options_.solve_algo is set by a MATLAB line of the .mod file: the estimation classes do not act on it when they "
                           "solve for the steady state (pydyn.dynare() does)", stacklevel=3)
        self.ignored_options = []
        #: the ``analytic_derivation`` option (pydyn.analytic_derivation: the analytic score of the likelihood, used by
        #: ``mode_compute`` 1, 3, 4, 5 and 101 as Dynare does)
        av = raw.get("analytic_derivation", False)
        self.analytic_derivation = bool(av[0] if isinstance(av, (list, tuple)) and len(av) == 1 else av)
        tune_status = bool(raw.pop("mh_tune_jscale.status", False))
        # MATLAB lines: options_.posterior_sampler_options.<sampler>.<field> (pydyn.samplers.matlab_fields)
        written = {}
        for k in [k for k in raw if k.startswith("posterior_sampler_options.")]:
            struct, _, field = k.partition(".")[2].partition(".")
            if field:
                written[struct, field] = raw.pop(k)
        for k, v in raw.items():
            k = _ALIASES.get(k, k)
            if isinstance(v, dict) and "symbol_list" in v:
                v = list(v["symbol_list"])
            if isinstance(v, (list, tuple)) and len(v) == 1 and k not in _VECTOR_OPTIONS:
                v = v[0]
            if k in ("nobs", "first_obs") and isinstance(v, (list, tuple)):
                raise NotImplementedError(f"recursive estimation ({k} given as a vector) is not supported")
            if k.startswith("skewed_kalman."):
                opts["skewed_kalman"] = {**(opts["skewed_kalman"] or {}), k[len("skewed_kalman."):]: v}
            elif k in opts:
                opts[k] = v
            elif k != "analytic_derivation":                  # honoured through self.analytic_derivation
                self.ignored_options.append(k)
        if opts["mh_tune_jscale"] is True or (tune_status and opts["mh_tune_jscale"] is None):
            opts["mh_tune_jscale"] = 0.33                     # Dynare's default target acceptance rate
        elif opts["mh_tune_jscale"] is False:
            opts["mh_tune_jscale"] = None
        if opts["mh_tune_jscale"] is not None and opts["mh_jscale"] is not None:
            raise EstimationError("the mh_tune_jscale and mh_jscale options are incompatible")
        opts["lyapunov_fp"] = _as_flag(opts["lyapunov_fp"])
        opts["lyapunov_fixed_point_tol"] = float(opts["lyapunov_fixed_point_tol"])
        opts["lyapunov_db"] = _as_flag(opts["lyapunov_db"])
        opts["lyapunov_srs"] = _as_flag(opts["lyapunov_srs"])
        opts["lyapunov_doubling_tol"] = float(opts["lyapunov_doubling_tol"])
        self.options = opts
        from .endogenous_prior import EndogenousPriorNote, read_settings
        from .dynare_bugs import warn_outer as _note
        opts["endogenous_prior"] = _as_flag(opts["endogenous_prior"])
        opts.update(read_settings(opts, model, set(options) - getattr(self, "_mod_option_names", set()), opts["endogenous_prior"], bool(getattr(model, "_replicate_dynare_bugs", False)),
                                  lambda text: _note(text, EndogenousPriorNote, stacklevel=4)))
        #: variables listed after the estimation command (used for posterior IRFs)
        self.var_list = next((list(st.get("symbol_list", [])) for st in model.statements
                              if st.get("statementName") == "estimation"), [])
        self.unsupported_options = sorted(set(self.ignored_options) - _opt.COSMETIC)
        notes = []
        from . import samplers as _samplers      # samplers other than RWMH, posterior_sampler_options (pydyn.samplers)
        if opts["posterior_sampling_method"] not in _samplers.IMPLEMENTED:
            self.unsupported_options.append("posterior_sampling_method")
            notes.append(f"posterior_sampling_method={opts['posterior_sampling_method']}: not implemented, sample() "
                         "will refuse to run")
        else:
            # (est: only its options are read, estimate_initial_states_endogenous_prior among them)
            from types import SimpleNamespace
            current = [f for s, f in written if s == "current_options"]
            for f in current:
                del written["current_options", f]
            method = opts["posterior_sampling_method"]
            use_mh = _as_flag(raw.get("use_mh_covariance_matrix", False))
            fields, said = _samplers.matlab_fields(written, method, use_mh)
            if use_mh and _as_flag(raw.get("load_mh_file", False)) and not fields.get("use_mh_covariance_matrix") \
                    and not _samplers._has_key(opts["posterior_sampler_options"], "use_mh_covariance_matrix"):
                said.append("options_.use_mh_covariance_matrix set by a MATLAB line has no effect in pydyn: load_mh_file takes the proposal "
                            "of the earlier chain (Dynare 7.2 would take the one of this run's mode); set the sampler's "
                            "use_mh_covariance_matrix as well")
            if current:
                said.append("options_.posterior_sampler_options.current_options has no effect: each estimation command fills it anew")
            for text in said:
                warn_outer(text, UserWarning)
            opts["posterior_sampler_fields"] = dict(fields, method=method) if fields else None
            _samplers.sampler_options(opts["posterior_sampling_method"], opts["posterior_sampler_options"],
                                      SimpleNamespace(options=dict(opts, estimate_initial_states_endogenous_prior=_as_flag(
                                          opts["estimate_initial_states_endogenous_prior"]))))
            if opts["posterior_sampling_method"] == "slice" and not opts["prior_trunc"]:
                opts["prior_trunc"] = 1e-10       # dynare_estimation_init.m: slice requires bounded support
        if self.unsupported_options and not in_dynare_run():       # pydyn.dynare() refuses or names each option itself
            _opt.warn_once(model, "Estimation does not act on these estimation options: "
                           + ", ".join(self.unsupported_options)
                           + " (smoothing and forecasts are separate calls or not available"
                           + ("; " + "; ".join(notes) if notes else "") + ")")
        if int(opts["order"]) != 1:
            raise NotImplementedError("estimation is implemented for order=1 only")
        order_cl = _opt.matlab_option(model, "conditional_likelihood.order", default=1)
        if opts["conditional_likelihood"] and float(np.asarray(order_cl).ravel()[0]) != 1:
            # dynare_estimation_1.m takes dsge_conditional_likelihood_1 for order 1 only; any other value gives dsge_likelihood
            warnings.warn("options_.conditional_likelihood.order is not 1: as Dynare 7.2, the estimation uses the ordinary "
                          "(unconditional) likelihood", _opt.UnsupportedOptionWarning, stacklevel=2)
            opts["conditional_likelihood"] = False
        opts["estimate_initial_states_endogenous_prior"] = _as_flag(opts["estimate_initial_states_endogenous_prior"])
        if opts["estimate_initial_states_endogenous_prior"]:
            # dynare_estimation_init.m lines 95-107
            if self.analytic_derivation:
                raise EstimationError("estimation option conflict: estimate_initial_states_endogenous_prior isn't available "
                                      "for analytic_derivation")
            if opts["posterior_sampling_method"] != "slice":
                raise EstimationError("Init state estimation with endogenous prior is only compatible with slice sampler")
            replaced = []
            written = [st.get("options") or {} for st in getattr(model, "statements", ()) or () if st.get("statementName") == "estimation"]
            if int(opts["lik_init"]) not in (1, 2, 3) or any(str(w.get("lik_init")) == "1" for w in written):
                replaced.append(f"lik_init = {int(opts['lik_init'])}")
            if opts["Harvey_scale_factor"] not in (0, _DEFAULTS["Harvey_scale_factor"]):
                replaced.append(f"Harvey_scale_factor = {opts['Harvey_scale_factor']:g}")
            if replaced:
                from .dynare_bugs import warn_outer as warn_replaced
                warn_replaced(" and ".join(replaced) + ": not used with estimate_initial_states_endogenous_prior, which sets lik_init = 2 "
                              "and Harvey_scale_factor = 0, in Dynare 7.2 and in pydyn", UserWarning)
            opts["Harvey_scale_factor"] = 0.0
            opts["lik_init"] = 2
            # Combinations that Dynare 7.2 stops on (Octave probes of 16 Dec, tests/test_initial_states_eis.py): its message.  The
            # diffuse filter (diffuse_filter, kalman_algo 3, 4) reaches the "contradictory settings" check below once lik_init is 2;
            # the objective functions other than dsge_likelihood (conditional_likelihood, dsge_var, order 2 and 3, the OccBin
            # inversion filter) stop at the first slice iteration (pydyn.samplers.sample).
        if opts["diffuse_filter"] or opts["kalman_algo"] in (3, 4):
            if opts["lik_init"] == 2:
                raise EstimationError("options diffuse_filter, lik_init and/or kalman_algo have contradictory settings")
            opts["lik_init"] = 3
        if opts["conditional_likelihood"]:
            note_unused_lik_init(opts, "conditional_likelihood", "it is conditional on the state before the sample")
        if opts["estimate_initial_states_endogenous_prior"]:
            # (initial_estimation_checks.m's evaluation of the likelihood, lik_init = 2) dsge_likelihood.m checks endogenous_prior before the
            # initial states
            if opts["endogenous_prior"]:
                raise EstimationError("Endogenous prior not supported with non-stationary models")
            if opts["conditional_likelihood"]:
                from .dynare_bugs import warn_outer as warn_initial       # pydyn.dynare() builds this object with warnings off
                warn_initial("estimate_initial_states_endogenous_prior: the estimated initial states do not enter this likelihood "
                           "(conditional_likelihood), and they keep their flat prior; Dynare 7.2 does the same without saying so, and "
                           "no chain can be run", UserWarning)
            # dsge_likelihood.m (line 845) passes the heteroskedastic Qvec (n_exo x n_exo x nobs+1) to init_state_endogenous_prior.m, whose
            # lyapunov_solver stops on R*Q*R'
            if opts["heteroskedastic_filter"]:
                raise EstimationError("operator *: nonconformant arguments (lyapunov_solver.m: Dynare 7.2's init_state_endogenous_prior.m "
                                      "receives the 3-D Qvec of the heteroskedastic_filter)")
        if opts["fast_kalman_filter"] and opts["kalman_algo"] not in (0, 1, 3):
            raise EstimationError("estimation option conflict: fast_kalman_filter is only available with kalman_algo = 0, 1 or 3")
        if opts["kalman_algo"] not in (0, 1, 2, 3, 4, 5):
            raise NotImplementedError(f"kalman_algo={opts['kalman_algo']} is not implemented")
        if type(self).checks_skewness:                    # dynare_estimation_init.m
            from .skewed_kalman import check_options, filter_options, SkewedFilterError
            try:
                if opts["kalman_algo"] == 5:
                    filter_options(opts["skewed_kalman"])
                check_options(lambda k, d=None: opts.get(k, raw.get(k, d)), len(getattr(model, "Skew_e", ())) > 0,
                              any(is_skew(e) for e in model.estimated_entries()))
            except SkewedFilterError as exc:
                raise EstimationError(str(exc)) from None
        if opts["kalman_algo"] == 5:
            opts["use_univariate_filters_if_singularity_is_detected"] = False
            if self.analytic_derivation:
                raise EstimationError("analytic derivation is incompatible with pruned skewed Kalman filter")
            if opts["lik_init"] == 3:
                raise EstimationError("The model requires Diffuse filter, but you specified a different Kalman filter. You must set "
                                      "options_.kalman_algo to 0 (default), 3 or 4")
        if opts["kalman_algo"] in (1, 2) and opts["lik_init"] == 3:
            raise EstimationError("the diffuse filter needs kalman_algo 0, 3 or 4")
        if opts["lik_init"] not in (1, 2, 3, 4, 5):
            raise EstimationError("dsge_likelihood:: Unknown initialization approach for the Kalman filter!")
        if opts["qz_criterium"] is None:           # select_qz_criterium_value.m
            opts["qz_criterium"] = 1 - 1e-6 if opts["lik_init"] == 1 else 1 + 1e-6
        elif opts["lik_init"] == 1 and opts["qz_criterium"] > 1 - np.finfo(float).eps:
            raise EstimationError("qz_criterium is too large for a stationary model; use diffuse_filter")
        elif opts["lik_init"] != 1 and opts["qz_criterium"] <= 1:
            opts["qz_criterium"] = 1 + 1e-6

        self.varobs = list(model.varobs)
        if not self.varobs:
            raise EstimationError("the model has no varobs statement")
        if len(set(self.varobs)) != len(self.varobs):
            raise EstimationError("a variable is declared twice in varobs")
        self._obs_decl = np.array([model._ie[v] for v in self.varobs])
        self._setup_parameters()
        self._setup_state_space()
        self._setup_trends()
        self._setup_data(data)
        self._setup_restrictions()
        self.last_info, self.last_code, self.last_penalty = "", 0, 0.0
        self.last_filter = ""
        self.stopped_chains = None           # the draws of a sample() whose processes died (pydyn.stopped_chains)
        self._warn_ignored_skewness()
        if self.analytic_derivation:
            from . import analytic_derivation as _ad
            if type(self).__name__ != "Estimation" and not isinstance(self, _ad.SUPPORTED_CLASSES):
                raise NotImplementedError(f"analytic_derivation with {type(self).__name__}: only the linear Gaussian "
                                          "state-space likelihood has an analytic score")
            _ad.check_options(self)
        if opts["prefilter"]:
            try:
                centred = self.check_prefilter()
            except (SteadyStateError, BlanchardKahnError):
                centred = True                    # cannot be checked at the initial values
            if not centred:
                raise EstimationError('the option "prefilter" is inconsistent with the non-zero mean '
                                      "measurement equations in the model")

    #: the likelihood of a subclass that takes no account of the skewness of the shocks (Dynare says nothing)
    ignores_skewness = None

    def _warn_ignored_skewness(self):
        from .skewed_kalman import warn_ignored
        o = self.options
        what = self.ignores_skewness
        if what is None and type(self).checks_skewness:
            what = "dsge_var" if o["dsge_var"] not in (None, False) else "conditional_likelihood" if o["conditional_likelihood"] else None
        if what:
            warn_ignored(self.model, what, bool(self._groups["sx"]))

    # ------------------------------------------------------------------ irf_calibration, moment_calibration
    #: :class:`pydyn.endogenous_restrictions.EndogenousRestrictions` of the model's calibration blocks (None without them)
    endogenous_restrictions = None

    def _setup_restrictions(self):
        spec = getattr(self.model, "endogenous_restrictions", None) or {}
        if not (spec.get("irf") or spec.get("moment")):
            return
        name = type(self).__name__
        if name == "OccbinEstimation":
            raise NotImplementedError("irf_calibration / moment_calibration in an estimation with OccBin constraints are not supported")
        if name != "Estimation" or self.options.get("dsge_var"):
            from .dynare_bugs import warn_outer
            warn_outer("the irf_calibration and moment_calibration blocks have no effect in this estimation: Dynare 7.2 applies "
                       "them only in the likelihoods of the linear model (dsge_likelihood.m, dsge_conditional_likelihood_1.m)", UserWarning)
            return
        from .endogenous_restrictions import EndogenousRestrictions
        self.endogenous_restrictions = EndogenousRestrictions(self.model, **spec)

    def restrictions_info(self, ys, G, H, Sigma_e, data=False, restrict=True):
        """``endogenous_prior_restrictions.m`` at a solution of this estimation problem (see
        :meth:`pydyn.endogenous_restrictions.EndogenousRestrictions.evaluate`)."""
        er = self.endogenous_restrictions
        dr = o = None
        if er.moment:
            from .posterior_moments import _moment_options
            order_var, state_var, _ = dr_ordering(self.model.lead_lag_incidence)
            dr = {"ys": ys, "ghx": G[np.ix_(order_var, state_var)], "ghu": H[order_var], "order_var": order_var, "state_var": state_var}
            o = self.__dict__.get("_restrictions_options")
            if o is None:
                o = self._restrictions_options = _moment_options(self, 1)
        return er.evaluate(G, H, Sigma_e, dr=dr, options=o, restrict=self._restrict if restrict else None, data=data)

    # ------------------------------------------------------------------ parameters and priors
    def _num(self, s):
        if isinstance(s, (int, float)):
            return float(s)
        return float(self.model.eval_expr(s))

    def _setup_parameters(self):
        m = self.model
        for st in m.statements:
            if st.get("statementName") in ("prior", "std_prior", "corr_prior"):
                raise NotImplementedError(f"{st['statementName']} blocks are not supported")
        # estim_params_ as the estimated_params* statements executed so far leave it, numbers evaluated (pydyn.declared)
        entries = m.estimated_entries()
        if not entries and not m.declared.has_estimated:
            raise EstimationError("the model has no estimated_params block")
        if not entries:
            raise EstimationError("the estimated_params block is empty")
        groups = {"vx": [], "vn": [], "cx": [], "cn": [], "sx": [], "i": [], "p": []}
        for e in entries:
            if "param" in e:
                if e["param"] not in m._ip:
                    raise EstimationError(f"estimated_params: unknown parameter {e['param']}")
                groups["p"].append((e, m._ip[e["param"]], e["param"]))
            elif is_skew(e):                              # estim_params_.skew_exo
                groups["sx"].append((e, m._ix[e["var"]], f"skew {e['var']}"))
            elif "var" in e:
                v = e["var"]
                if v in m._ix:
                    groups["vx"].append((e, m._ix[v], f"stderr {v}"))
                elif v in self.varobs:
                    groups["vn"].append((e, self.varobs.index(v), f"stderr {v}"))
                else:
                    raise EstimationError(f"the variable {v} has to be declared as observable since "
                                          "you assume a measurement error on it")
            elif "var1" in e:
                a, b = e["var1"], e["var2"]
                if a in m._ix and b in m._ix:
                    groups["cx"].append((e, (m._ix[a], m._ix[b]), f"corr {a}, {b}"))
                elif a in self.varobs and b in self.varobs:
                    groups["cn"].append((e, (self.varobs.index(a), self.varobs.index(b)), f"corr {a}, {b}"))
                else:
                    raise EstimationError(f"corr {a}, {b}: both must be shocks or both observed variables")
            else:
                raise NotImplementedError(f"estimated_params entry not supported: {e}")
        if self.options["estimate_initial_states_endogenous_prior"]:
            # dynare_estimation_init.m lines 107-122: one 'init <state>' parameter per state variable, in the decision rule's
            # order (oo_.dr.state_var), initialised at the steady state, flat (uniform) prior on [-1e8, 1e8]
            ys0, _ = steady_state(m, np.array(m.params, float))
            for k in dr_ordering(m.lead_lag_incidence)[1]:
                groups["i"].append(({"init_val": float(ys0[k]), "lower_bound": -np.inf, "upper_bound": np.inf,
                                     "prior_distribution": 5, "mean": np.nan, "std": np.nan, "p3": -1e8, "p4": 1e8,
                                     "jscale": np.nan}, int(k), f"init {m.endo_names[k]}"))
        self._groups = groups
        self._i_offset = len(groups["vx"]) + len(groups["vn"]) + len(groups["cx"]) + len(groups["cn"]) + len(groups["sx"])
        ordered = groups["vx"] + groups["vn"] + groups["cx"] + groups["cn"] + groups["sx"] + groups["i"] + groups["p"]
        self.names = [name for _, _, name in ordered]
        get = lambda key: np.array([self._num(e[key]) for e, _, _ in ordered])  # noqa: E731
        init, lb, ub = get("init_val"), get("lower_bound"), get("upper_bound")
        ncorr0 = len(groups["vx"]) + len(groups["vn"])
        ncorr1 = ncorr0 + len(groups["cx"]) + len(groups["cn"])
        ub[ncorr0:ncorr1] = np.clip(ub[ncorr0:ncorr1], -1, 1)
        lb[ncorr0:ncorr1] = np.clip(lb[ncorr0:ncorr1], -1, 1)
        if groups["sx"]:                                  # set_prior.m: the bound of a skew normal variable (min and max drop a NaN)
            k = slice(ncorr1, ncorr1 + len(groups["sx"]))
            ub[k] = np.fmax(np.fmin(ub[k], SKEW_BOUND), -SKEW_BOUND)
            lb[k] = np.fmin(np.fmax(lb[k], -SKEW_BOUND), SKEW_BOUND)
        shape = np.array([int(e["prior_distribution"]) for e, _, _ in ordered])
        if np.any(shape == 0) and np.any(shape != 0):
            raise EstimationError("estimation must be either fully ML or fully Bayesian")
        self.prior = Prior(shape, get("mean"), get("std"), get("p3"), get("p4"), names=self.names,
                           replicate_dynare_bugs=getattr(m, "_replicate_dynare_bugs", False))
        self.jscale_individual = get("jscale")
        if np.any(np.asarray(_opt.matlab_option(m, "initialize_estimated_parameters_with_the_prior_mode", default=False)).ravel()):
            # set_prior.m: every starting value is replaced by the prior mode (the prior mean for a uniform, which has none)
            from .samplers import prior_mode
            init = np.array(prior_mode(self.prior), float)
            init = np.where(np.isnan(init), self.prior.p1, init)
        self._apply_calibration(init)
        k = np.isnan(init)
        if np.any(k) and not self.prior.is_bayesian:
            raise EstimationError("ML estimation requires all estimated parameters to be initialized")
        init[k] = self.prior.p1[k]
        self.x0 = init
        self.user_lb, self.user_ub = lb, ub
        if self.prior.is_bayesian:
            plb, pub = self.prior.bounds(self.options["prior_trunc"])
            # empty bounds in estimated_params are NaN: fmax/fmin keep the prior's bound there (np.maximum would
            # propagate the NaN and make every comparison with the bounds false, so the sampler rejected everything)
            self.lb, self.ub = np.fmax(plb, lb), np.fmin(pub, ub)
            self.support = (np.asarray(plb, float), np.asarray(pub, float))          # without the estimated_params bounds
        else:
            self.lb, self.ub = np.where(np.isnan(lb), -np.inf, lb), np.where(np.isnan(ub), np.inf, ub)
        self.n = len(self.names)
        self._read_calibration()

    def _calibration_key(self):
        """What :meth:`_read_calibration` reads of the model, to see that it changed."""
        m = self.model
        return (np.asarray(m.Sigma_e, float).tobytes(),
                *(None if getattr(m, a, None) is None else np.asarray(getattr(m, a), float).tobytes()
                  for a in ("Correlation_matrix", "Skew_e")),
                *(tuple(getattr(m, a, {}).items()) for a in ("measurement_errors", "me_cov", "me_corr")))

    def _follow_model(self):
        """``model.set_shock_stderr``, a change of ``model.Sigma_e`` and the like after this object was made."""
        if self._calibration_key() != self._calibration_read:
            self._read_calibration()

    def _read_calibration(self):
        """The covariance matrices of the model, as far as they are not estimated."""
        m, groups = self.model, self._groups
        self._calibration_read = self._calibration_key()
        # calibrated covariance structure, as Dynare's set_all_parameters uses it: Sigma_e is rebuilt
        # from the standard deviations and M_.Correlation_matrix (set by 'corr' statements only); when
        # correlations are estimated, the other non-zero calibrated covariances keep their value
        # (check_for_calibrated_covariances, which Dynare 7.2 only applies when ncx > 0)
        S = np.array(m.Sigma_e, float)
        C = getattr(m, "Correlation_matrix", None)
        if C is None or np.shape(C) != S.shape:                 # a model object without it
            sd = np.sqrt(np.diag(S))
            with np.errstate(divide="ignore", invalid="ignore"):
                C = S / np.outer(sd, sd)
            C[~np.isfinite(C)] = 0.0
            np.fill_diagonal(C, 1.0)
        C = np.array(C, float)
        self._Sigma_e0, self._corr0 = S, C
        self._Skew_e0 = np.array(getattr(m, "Skew_e", np.zeros((0, 4))), float)
        estimated_corr = {frozenset(k) for _, k, _ in groups["cx"]}
        calibrated = [(i, j) for i in range(len(S)) for j in range(i)
                      if S[i, j] != 0 and frozenset((i, j)) not in estimated_corr]
        self._calibrated_cov = calibrated if groups["cx"] else []
        if groups["vx"] and not groups["cx"]:
            sd = np.sqrt(np.diag(S))
            lost = [(i, j) for i, j in calibrated if not np.isclose(S[i, j], C[i, j] * sd[i] * sd[j], rtol=1e-12, atol=0)]
            # check_for_calibrated_covariances.m looks for the calibrated covariances inside ``if estim_params_.ncx`` (its measurement-error
            # twin is outside the matching ``if ncn``), so with only standard deviations estimated set_all_parameters rebuilds Sigma_e from
            # M_.Correlation_matrix (set by 'corr' statements only) and drops the covariances that were not set by one (e.g. 'var e, u =
            # ...'). pydyn keeps their value; replicate_dynare_bugs drops them.
            if lost and not dynare_bug("check-calibrated-covariances-no-correlation",
                                       getattr(m, "_replicate_dynare_bugs", False), m):
                self._calibrated_cov = lost
        pp = len(self.varobs)
        try:
            H = m.me_H(self.varobs)
        except ModelError as exc:
            raise EstimationError(str(exc)) from None
        self._H0, self._corrME0 = H, m.me_corr_matrix(self.varobs)
        # check_for_calibrated_covariances.m: the calibrated off-diagonal entries of M_.H that are not estimated are kept at
        # their value (whenever any exists, unlike those of Sigma_e, which are only looked for when a shock correlation is
        # estimated)
        estimated_corrn = {frozenset(k) for _, k, _ in groups["cn"]}
        self._calibrated_cov_ME = [(i, j) for i in range(pp) for j in range(i)
                                   if H[i, j] != 0 and frozenset((i, j)) not in estimated_corrn]
        nz = ~np.all(S == 0, axis=0)
        nz[[k for _, k, _ in groups["vx"]]] = True
        self._Q_check = np.flatnonzero(nz)
        nz = ~np.all(H == 0, axis=0)
        nz[[k for _, k, _ in groups["vn"]]] = True
        self._H_check = np.flatnonzero(nz)

    def _apply_calibration(self, init):
        """``options_.use_calibration_initialization`` (``estimated_params_init(use_calibration)``): the estimated parameters
        without an initial value start at their calibrated values (``do_parameter_initialization.m``: the calibrated standard
        deviation of a shock or measurement error that is 0 with an inverse gamma prior (IG1) is not used)."""
        use_cal = self.model.options.get("estimation", {}).get("use_calibration_initialization", self.model.declared.use_calibration)
        if use_cal:
            m, g = self.model, self._groups
            Q, H = np.array(m.Sigma_e, float), np.array(m.me_H(self.varobs), float)
            C = getattr(m, "Correlation_matrix", None)
            CH = np.array(m.me_corr_matrix(self.varobs), float)
            calib = []
            for _, k, _ in g["vx"]:
                calib.append(np.sqrt(Q[k, k]))
            for _, k, _ in g["vn"]:
                calib.append(np.sqrt(H[k, k]))
            for _, (k1, k2), _ in g["cx"]:
                calib.append(C[k1, k2] if C is not None and np.shape(C) == Q.shape else np.nan)
            for _, (k1, k2), _ in g["cn"]:
                calib.append(CH[k1, k2])
            for _, k, _ in g["sx"]:                                    # get_all_parameters.m: NaN without a calibrated value
                hit = self._skewness_row(m.Skew_e, k)
                calib.append(m.Skew_e[hit, 3][0] if hit.any() else np.nan)
            for _, k, _ in g["p"]:
                calib.append(m.params[k])
            calib = np.array(calib, float)
            shape = np.asarray(self.prior.shape)
            nstd = len(g["vx"]) + len(g["vn"])
            calib[:nstd][(calib[:nstd] == 0) & (shape[:nstd] == 4)] = np.nan   # violates the inverse gamma prior
            if not self.prior.is_bayesian and np.any(np.isnan(init) & np.isnan(calib)):
                raise EstimationError("When using the use_calibration option with ML, the parameters must be properly "
                                      "initialized.")
            fill = np.isnan(init) & ~np.isnan(calib)
            init[fill] = calib[fill]

    def covariances(self, theta):
        """Structural-shock covariance matrix and measurement-error covariance matrix implied by
        ``theta`` (``set_all_parameters.m``)."""
        return self._covariances(theta)[:2]

    def _covariances(self, theta):
        """``(Sigma_e, H, Correlation_matrix_ME)`` implied by ``theta`` (the last as ``set_all_parameters`` stores it)."""
        self._follow_model()
        g = self._groups
        QH = self._diagonal_QH(theta)
        if QH is not None:
            return *QH, self._corrME0.copy()
        Q, C = self._Sigma_e0.copy(), self._corr0.copy()
        H, CH = self._H0.copy(), self._corrME0.copy()
        o = 0
        for i, (_, k, _) in enumerate(g["vx"]):
            Q[k, k] = math.pow(float(theta[o + i]), 2.0)           # xparam1(i)^2: the C library's pow, as Octave
        o += len(g["vx"])
        for i, (_, k, _) in enumerate(g["vn"]):
            H[k, k] = math.pow(float(theta[o + i]), 2.0)
        o += len(g["vn"])
        for i, (_, (k1, k2), _) in enumerate(g["cx"]):
            C[k1, k2] = C[k2, k1] = theta[o + i]
        o += len(g["cx"])
        for i, (_, (k1, k2), _) in enumerate(g["cn"]):
            CH[k1, k2] = CH[k2, k1] = theta[o + i]
        if g["vx"] or g["cx"]:
            sd = np.sqrt(np.diag(Q))
            Q = (sd[:, None] * C) * sd[None, :]                    # diag(sd) * Correlation_matrix * diag(sd)
            for k1, k2 in self._calibrated_cov:                # estim_params_.calibrated_covariances
                Q[k1, k2] = Q[k2, k1] = self._Sigma_e0[k1, k2]
        if g["vn"] or g["cn"]:
            sd = np.sqrt(np.diag(H))
            H = (sd[:, None] * CH) * sd[None, :]
            for k1, k2 in self._calibrated_cov_ME:             # estim_params_.calibrated_covariances_ME
                H[k1, k2] = H[k2, k1] = self._H0[k1, k2]
        return Q, H, CH

    @staticmethod
    def _skewness_row(table, k):
        """The row of ``M_.Skew_e`` with the skewness of shock ``k`` (0-based), as a mask."""
        return np.all(table[:, :3] == k + 1, axis=1)

    def skewness(self, theta):
        """``M_.Skew_e`` implied by ``theta`` (``set_all_parameters.m``): the rows of the estimated coefficients go to the end."""
        self._follow_model()
        table = self._Skew_e0
        o = self._i_offset - len(self._groups["sx"])
        for i, (_, k, _) in enumerate(self._groups["sx"]):
            table = with_skewness(table, (k + 1, k + 1, k + 1), float(theta[o + i]))
        return table

    def _diagonal_QH(self, theta):
        """``(Sigma_e, H)`` at ``theta`` when only standard deviations of uncorrelated shocks and measurement errors are estimated: the same
        operations as in :meth:`_covariances` without those on zeros; else None."""
        g = self._groups
        marks = (self._Sigma_e0, self._corr0, self._H0, self._corrME0, g)
        kept = self.__dict__.get("_diag_kept")
        if kept is None or not all(map(_is, kept[0], marks)):
            out = []
            plain = (g["vx"] or g["vn"]) and not (g["cx"] or g["cn"])
            for S, C, est, calibrated in ((self._Sigma_e0, self._corr0, g["vx"], self._calibrated_cov),
                                          (self._H0, self._corrME0, g["vn"], self._calibrated_cov_ME)):
                plain = plain and not (est and calibrated)
                if plain and est:
                    with np.errstate(invalid="ignore"):
                        sd = np.sqrt(np.diag(S))
                    plain = np.array_equal(C, np.eye(len(sd))) and np.isfinite(sd).all()
                    S = np.diag(sd * sd)
                out.append((S, [k for _, k, _ in est]))
            kept = self._diag_kept = (marks, out if plain else None)
        if kept[1] is None:
            return None
        res, o = [], 0
        for S, idx in kept[1]:
            S = S.copy()
            for k, v in zip(idx, theta[o:o + len(idx)].tolist()):
                sd = math.sqrt(math.pow(v, 2.0))
                if not math.isfinite(sd):
                    return None
                S[k, k] = sd * sd
            o += len(idx)
            res.append(S)
        return res

    def model_params(self, theta):
        """Copy of the model's parameter vector with the estimated structural parameters set."""
        p = np.array(self.model.params, float)
        g = self._groups
        o = self.n - len(g["p"])
        p[[k for _, k, _ in g["p"]]] = theta[o:o + len(g["p"])]
        return p

    def calibration(self, theta, correlation_me=False) -> dict:
        """Calibration implied by ``theta`` as plain arrays, without touching the model:
        ``params`` (the model's parameter vector with the estimated parameters replaced; parameters
        that the steady state computes are as stored in the model: see ``state_space(theta)["params"]``
        for the values after the steady state), ``Sigma_e`` (covariance matrix of the structural
        shocks) and ``H`` (covariance matrix of the measurement errors, in ``varobs`` order); with
        ``correlation_me`` also ``Correlation_matrix_ME`` (Dynare's M_.Correlation_matrix_ME)."""
        theta = np.asarray(theta, float)
        if theta.shape != (self.n,):
            raise EstimationError(f"theta must have {self.n} elements (ordered as Estimation.names)")
        Q, H, CH = self._covariances(theta)
        out = {"params": self.model_params(theta), "Sigma_e": Q, "H": H}
        if len(self._Skew_e0) or self._groups["sx"]:
            out["Skew_e"] = self.skewness(theta)
        if correlation_me:
            out["Correlation_matrix_ME"] = CH
        return out

    def _bk_penalty(self, theta):
        """Dynare's info code and penalty when the Blanchard-Kahn conditions fail
        (``dyn_first_order_solver.m``): 3 (no stable solution) or 4 (indeterminacy), with the squared
        distances ``|lambda| - 1 - qz_criterium`` of the eigenvalues on the wrong side."""
        try:
            m = self.model
            ys, params = steady_state(m, self.model_params(theta))
            n = m.n_endo
            J = m.dynamic_jac(np.tile(ys, 3), m.exo_steady(), np.array(params, float), ys)
            fm, f0, fp = J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n]
            I, Z0 = np.eye(n), np.zeros((n, n))
            alpha, beta = linalg.eigvals(np.block([[Z0, I], [-fm, Z0]]), np.block([[I, Z0], [f0, fp]]),
                                         homogeneous_eigvals=True)
            qz = self.options["qz_criterium"]
            with np.errstate(divide="ignore", invalid="ignore"):
                mod = np.sort(np.abs(alpha / beta))
            stable = np.abs(alpha) < qz * np.abs(beta)
            ns = int(stable.sum())
            if ns < n:                            # too many unstable roots
                code, temp = 3, mod[ns:ns + (n - ns)] - 1 - qz
            elif ns > n:
                code, temp = 4, mod[n:ns] - 1 - qz
            else:
                return 5, 0.1
            pen = float(temp @ temp)
            return code, (pen if np.isfinite(pen) else 0.1)
        except Exception:                         # noqa: BLE001
            return 3, 0.1

    # ------------------------------------------------------------------ state space
    def _setup_state_space(self):
        m = self.model
        order_var, state_var, counts = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_dr = inv[self._obs_decl]
        state_dr = np.arange(counts["nstatic"], counts["nstatic"] + counts["npred"] + counts["nboth"])
        k2 = np.union1d(obs_dr, state_dr)                       # dr.restrict_var_list
        self._restrict = order_var[k2]                          # declaration indices of the filter states
        self._mf = np.searchsorted(k2, obs_dr)                  # bayestopt_.mf1
        self._restrict_columns = np.searchsorted(k2, state_dr)  # dr.restrict_columns
        self._state_var = state_var
        # variables that are not logged under loglinear: auxiliaries for lagged/leaded exogenous
        skip = [d["endo_index"] - 1 for d in m.raw.get("aux_vars", []) if d.get("type") in (2, 3)]
        self._loggable = np.ones(m.n_endo, bool)
        self._loggable[skip] = False

    def _plain_likelihood(self):
        """The compiled steps after the solution (:class:`pydyn._ckernel.PlainLikelihood`) when the options ask for nothing but the
        multivariate filter from the stationary distribution (or lik_init = 2) with Dynare's default Lyapunov solver; else None."""
        o = self.options
        if (o["lik_init"] not in (1, 2, 3) or o["kalman_algo"] not in ((0, 3) if o["lik_init"] == 3 else (0, 1)) or o["conditional_likelihood"] or o["heteroskedastic_filter"]
                or o["fast_kalman_filter"] or o["rescale_prediction_error_covariance"] or o.get("lyapunov_fp") or o.get("lyapunov_db")
                or o.get("lyapunov_srs") or (o["lik_init"] == 2 and not o["Harvey_scale_factor"] > 0) or self._groups["i"]
                or self._trend_expr is not None or getattr(self, "analytic_derivation", False)):
            return None
        key = (self._restrict, self._mf, self._obs_decl, self.data, self._data_index, self._no_more_missing,
               self._restrict_columns)
        kept = self.__dict__.get("_plain")
        if kept is None or not all(map(_is, kept.key, key)):
            kept = self._plain = _ckernel.PlainLikelihood(key, *key)
        return kept if kept.ok else None

    def solve(self, theta):
        """Steady state and first-order solution at ``theta``.

        Returns ``(ys, G, H, params)`` with ``y_t - ys = G (y_{t-1} - ys) + H u_t`` in declaration
        order (in logs when ``loglinear`` is set) and the parameter vector actually used. Raises
        ``SteadyStateError`` or ``BlanchardKahnError``."""
        return tuple(a.copy(order="K") for a in self._solve_kept(theta))       # same memory layout

    def _solve_kept(self, theta, sink=None):
        """:meth:`solve` without the copies: the arrays are the kept ones and must not be changed.  ``sink`` (a dict): see
        :meth:`solution_and_rules`."""
        m = self.model
        p_in = self.model_params(theta)
        plan = self._reuse_plan()
        if plan is not None:
            ctx = self._ss_context_key()
            k1 = (ctx, p_in.tobytes())
            hit = None if sink is not None else self._solve_cache.get(k1)   # a sink wants the parts, which are not kept
            if hit is not None:                          # only shock / measurement-error parameters moved
                self._solve_cache.move_to_end(k1)
                self.solve_cache_stats["solution"] += 1
                return hit
            deps, written = plan
            k2 = None if deps is None else (ctx, p_in[deps].tobytes())
            hit2 = None if k2 is None else self._ss_cache.get(k2)
            if hit2 is not None:                         # the steady state cannot have changed
                self._ss_cache.move_to_end(k2)
                self.solve_cache_stats["steady_state"] += 1
                ys = hit2[0].copy(order="K")
                params = p_in.copy(order="K")
                params[written] = hit2[1][written]
            else:
                self.solve_cache_stats["computed"] += 1
                q = _quick(self) if steady_state is _STEADY_STATE and _rl.regroup() else None       # the plain case without the layers of the general functions
                sy = None if q is None else q.steady(m, p_in)
                if sink is not None and sy is not None:      # the general solver, which reports the eigenvalues and gx too (same bits)
                    ys, params = np.array(sy[0]), np.array(sy[1])
                    sink["jacobian"] = q.jacobian(*sy)
                    if k2 is not None:
                        self._ss_cache[k2] = (ys.copy(), params.copy())
                        if len(self._ss_cache) > _SOLVE_CACHE_SIZE:
                            self._ss_cache.popitem(last=False)
                    out = self._solve_from_steady_state(ys, params, p_in, sink)
                else:
                    out = None if sy is None else q.solution(*sy)
                if out is not None:
                    if k2 is not None and sink is None:
                        self._ss_cache[k2] = (out[0], out[3])
                        if len(self._ss_cache) > _SOLVE_CACHE_SIZE:
                            self._ss_cache.popitem(last=False)
                    self._solve_cache[k1] = out
                    if len(self._solve_cache) > _SOLVE_CACHE_SIZE:
                        self._solve_cache.popitem(last=False)
                    return out
                ys, params = steady_state(m, p_in)
                if k2 is not None:
                    self._ss_cache[k2] = (np.array(ys, float, order="K"), np.array(params, float, order="K"))
                    if len(self._ss_cache) > _SOLVE_CACHE_SIZE:
                        self._ss_cache.popitem(last=False)
            out = self._solve_from_steady_state(ys, params, p_in, sink)
            self._solve_cache[k1] = out
            if len(self._solve_cache) > _SOLVE_CACHE_SIZE:
                self._solve_cache.popitem(last=False)
            return out
        ys, params = steady_state(m, p_in)
        return self._solve_from_steady_state(ys, params, p_in, sink)

    def solution_and_rules(self, theta):
        """:meth:`solve` for its errors, and the :class:`~pydyn.perturbation.FirstOrderSolution` that ``perturbation.first_order``
        gives at these parameters with the solver options of this estimation, from the same decomposition; None in its place where the
        two are not the same computation (the caller then calls ``first_order``): AIM, ``dr=cycle_reduction`` or
        ``logarithmic_reduction``, discretionary policy, or a Jacobian that has a zero column for a variable with a lag or a lead.
        The result's ``jacobian`` is the dynamic Jacobian at the steady state.  Bit for bit: tests/test_prior_shared_rules.py."""
        sink = {}
        self._solve_kept(theta, sink)
        if "G" not in sink:
            return None
        m = self.model
        order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
        return _pt_solution(m, *(sink[k] for k in ("ys", "params", "jacobian", "G", "H", "eig", "gx")), bool(self.options["loglinear"]),
                            order_var, state_var)

    def _solve_from_steady_state(self, ys, params, p_in=None, sink=None):
        m = self.model
        ys = np.asarray(ys, float)
        params = np.array(params, float)
        if p_in is not None and steady_state_introduced_nan(m, p_in, params):
            raise SteadyStateError("the steady-state computation made a parameter NaN (Dynare's info 24)")
        n = m.n_endo
        from . import optimal_policy
        if optimal_policy.is_discretionary(m):            # compute_decision_rules.m: discretionary_policy_1
            sol = first_order(m, params=params)
            return sol.steady_state, sol.G, sol.H, sol.params
        if self.options["loglinear"] and np.any(ys[self._loggable] < 1e-16):
            # resol.m, before stochastic_solvers: info(1) = 26, info(2) = sum(dr.ys(dr.ys<threshold).^2) (over every variable)
            low = ys[ys < 1e-16].tolist()
            s2 = 0.0
            if len(low) == 1:                    # a 1x1 index result is an Octave scalar: x.^2 is then pow(x, 2)
                s2 = low[0] ** 2
            else:                                # an array: x.^2 is x.*x
                for v_ in low:
                    s2 += v_ * v_
            raise SteadyStateError("loglinear: the steady state of some variables is not strictly positive (info 26)", 26, s2)
        J = None if sink is None else sink.pop("jacobian", None)
        if J is None:
            J = m.dynamic_jac(np.concatenate((ys, ys, ys)), m.exo_steady(), params, ys)
        extras = None
        if not np.isfinite(J).all():
            J = self._dynare_jacobian_checks(ys, params)
        elif sink is not None:
            lli = m.lead_lag_incidence > 0
            # first_order hands the solver the lead/lag structure of the model; without it (below) it is read off the non-zero columns
            if (_rl.exact() or np.array_equal(np.any(J[:, :n] != 0, axis=0), lli[:, 0])
                    and np.array_equal(np.any(J[:, 2 * n:3 * n] != 0, axis=0), lli[:, 2])) and (
                    not self.options["loglinear"] or np.all(ys[self._loggable] > 0)):
                extras = {}
        red = getattr(m, "_reduction_default", None)
        try:
            if getattr(self, "_aim", False):              # options_.aim_solver: stochastic_solvers.m solves with AIM first
                G, H, _ = aim_solve(m, J, self.options["qz_criterium"])
            elif red is not None:                         # dr=cycle_reduction / logarithmic_reduction (dyn_first_order_solver.m)
                G, H, _ = solve_linear_re(J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:],
                                          qz_criterium=self.options["qz_criterium"],
                                          qz_zero_threshold=self.options["qz_zero_threshold"],
                                          lead_lag_incidence=m.lead_lag_incidence, reduction=red)
            elif _rl.exact():                             # dyn_first_order_solver.m with Octave's operators, bit for bit
                G, H, eig = solve_first_order_octave(J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:],
                                                     m.lead_lag_incidence, qz_criterium=self.options["qz_criterium"],
                                                     qz_zero_threshold=self.options["qz_zero_threshold"], extras=extras)
            else:
                G, H, eig = solve_linear_re(J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:],
                                          qz_criterium=self.options["qz_criterium"],
                                          qz_zero_threshold=self.options["qz_zero_threshold"], jac=J, extras=extras)
        except SolverOptionError:                          # an error() of Dynare's solver (AIM's): the estimation stops
            raise
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise BlanchardKahnError(f"first-order solution failed: {exc}") from None
        kept = self.__dict__.get("_not_states")              # the columns of G that are no states
        if kept is None or kept[0] is not self._state_var:
            mask = np.ones(n, bool)
            mask[self._state_var] = False
            kept = self._not_states = (self._state_var, np.flatnonzero(mask))
        G[:, kept[1]] = 0.0
        if extras is not None and red is None and not getattr(self, "_aim", False):
            sink.update(ys=ys, params=params, jacobian=J, G=G, H=H, eig=eig, gx=extras.get("gx"))
        if self.options["loglinear"]:
            # stochastic_solvers.m: ghx = (1./ys(i)) .* ghx .* ys(j)', ghu = (1./ys(i)) .* ghu (in this order; the lagged/led
            # exogenous auxiliaries keep their level, scale 1)
            scale = np.where(self._loggable, ys, 1.0)
            inv = 1.0 / scale
            G = (inv[:, None] * G) * scale[None, :]
            H = inv[:, None] * H
        return ys, G, H, params

    def _dynare_jacobian_checks(self, ys, params):
        """stochastic_solvers.m on a dynamic Jacobian that is not finite in real arithmetic: the Jacobian as Octave computes
        it (complex values included, :mod:`pydyn.octave_complex`), then Dynare's tests in its order: Inf (info 10), complex
        with an imaginary part of at least 1e-15 (info 6, ``info(2) = sum(sum(imag(g1).^2))`` over the sparse matrix, column
        by column), NaN (info 8).  A complex Jacobian with smaller imaginary parts is replaced by its real part, as Dynare
        does, and returned (dense, pydyn's layout).  Without the Octave evaluation: Dynare's tests on the real values."""
        m = self.model
        x = m.exo_steady()
        try:
            re, im = m.octave_values("dynamic_jac", np.tile(ys, 3), x, params, ys)
            if m._det_view is not None:
                k = m._det_view["keep"]["dynamic_jac"]
                re, im = re[k], im[k]
        except NotImplementedError:
            re = m.dynamic_jac_values(np.tile(ys, 3), x, params, ys)
            im = np.zeros_like(re)
        rows, cols = m.jac_rows, m.jac_cols
        if np.any(np.isinf(re) | np.isinf(im)):
            err = BlanchardKahnError("the Jacobian of the dynamic model contains Inf (info 10)")
            err.info = (10, np.nan)
            raise err
        if np.any(im != 0):
            if not np.max(np.abs(im)) < 1e-15:
                from . import octave_complex as _oc
                order = np.lexsort((rows, cols))           # Octave's sparse storage: column by column, rows ascending
                L = _oc._lib()
                total, j0, colsum = 0.0, None, 0.0
                for k_ in order.tolist():
                    c_ = int(cols[k_])
                    if c_ != j0:
                        if j0 is not None:
                            total += colsum
                        j0, colsum = c_, 0.0
                    v_ = float(im[k_])
                    colsum += float(L.pydyn_oc_pow_rr(_oc._D(v_), _oc._D(2.0))) if L else v_ * v_
                if j0 is not None:
                    total += colsum
                err = BlanchardKahnError("the Jacobian of the dynamic model is complex (info 6)")
                err.info = (6, total)
                raise err
        if np.isnan(re).any():
            err = BlanchardKahnError("the Jacobian of the dynamic model contains NaN (info 8)")
            err.info = (8, np.nan)
            raise err
        J = np.zeros(m.jac_dims)
        J[rows, cols] = re
        return J

    def _note_fast_filter(self, unused):
        """fast_kalman_filter, once per model: ``unused``, why it has no effect here (as in Dynare), or that it brings no speed."""
        if self.model.__dict__.get("_fast_filter_said"):
            return
        self.model._fast_filter_said = True
        from .dynare_bugs import warn_outer
        warn_outer(f"fast_kalman_filter has no effect: {unused}, so the ordinary Kalman filter runs, as in Dynare." if unused else
                   "fast_kalman_filter: pydyn's ordinary Kalman filter is about as fast or faster (measured on models with 39 and 119 variables, 3 and 10 series) "
                   "(docs/PERFORMANCE.md). The result is the same; the option can be left out.", UserWarning)

    def _parallel_workers(self, nchains, replic):
        """Processes for independent chains: ``parallel_workers`` (pydyn extension; None = automatic: as many as chains
        and cores when the run is long enough to repay starting them, 1 = everything in this process)."""
        w = self.parallel_workers
        if w is None:
            w = nchains if nchains * replic >= 2000 else 1
        return max(1, min(int(w), nchains, _parallel.cpu_count()))

    _pg_size = property(lambda self: self.n)

    def _pg_eval(self, theta):
        """One evaluation of the objective for :class:`_ParallelGradient` (in a worker): the value and what it leaves behind."""
        st = self.solve_cache_stats
        before = dict(st)
        fval = self.objective(theta)[0]
        return float(fval), (self.last_info, self.last_code, self.last_penalty, {k: st[k] - before[k] for k in st})

    def _pg_absorb(self, states):
        for _, _, _, d in states:
            for k, v in d.items():
                self.solve_cache_stats[k] += v
        self.last_info, self.last_code, self.last_penalty = states[-1][:3]

    def _parallel_blocker(self):
        """None when the objective is a pure function of the parameter vector, so that evaluating it in several processes
        gives the numbers a serial run gives; else the reason it is not (state that one evaluation leaves for the next:
        Dynare's persistent variables, or code pydyn cannot vouch for)."""
        from . import optimal_policy
        m = self.model
        if optimal_policy.is_discretionary(m):
            return "the objective depends on the evaluations before it (discretionary_policy_1.m starts each solution from the previous one)"
        if optimal_policy.is_ramsey(m) or self.options.get("lyapunov_fp"):
            return "the objective depends on the evaluations before it (lyapunov_symm.m's fixed point starts from the previous solution)"
        if self.prior_restrictions is not None:
            return "the prior restrictions file is user code whose state pydyn cannot see"
        if getattr(m, "_ext_names", None):
            return "the model calls external functions whose state pydyn cannot see"
        if _steady_state_reuse_plan(m) is None:
            return "the steady state comes from code whose state pydyn cannot see (a Python steady_state_fn, model functions, a .m file with persistent variables, random numbers or files, or PYDYN_SS_WARMSTART)"
        return None

    def _ss_context(self):
        """Everything besides the parameters that the steady state reads during an estimation (constant in practice;
        part of the cache key so that a change can never be missed)."""
        m = self.model
        return (tuple(sorted((k, float(v) if type(v) in _SCALAR_TYPES else
                              float(np.asarray(v, float).ravel()[0]) if np.size(v) == 1 else repr(v))
                             for k, v in m.initval.items())),
                m.exo_steady().tobytes(), getattr(m, "_dynare_solve_algo", None))

    def _ss_context_key(self):
        """:meth:`_ss_context` as a string (its hash is kept with it), worked out again when an initval value changes."""
        iv = self.model.initval
        marks = [self.model.exo_names, *iv, *iv.values()]
        kept = self.__dict__.get("_ss_context_kept")
        if kept is None or len(kept[0]) != len(marks) or not all(map(_is, kept[0], marks)):
            kept = (marks, repr(self._ss_context()[:2]))
            if all(type(v) in _SCALAR_TYPES for v in iv.values()):
                self._ss_context_kept = kept
        return kept[1], getattr(self.model, "_dynare_solve_algo", None)

    def _reuse_plan(self):
        """None when nothing may be reused; else ``(deps, written)``: the indices of the parameters the steady state
        depends on (None: all, so only the whole solution can be reused) and those it writes."""
        if self._reuse_plan_ is not False:
            return self._reuse_plan_
        from . import optimal_policy
        # discretionary_policy_1.m keeps the previous solution (persistent Hold) as the starting point of the next one, so
        # the solution at given parameters depends on the calls before: every evaluation solves again, as in Dynare
        reuse = self.steady_state_reuse and not optimal_policy.is_discretionary(self.model)
        self._reuse_plan_ = plan = _steady_state_reuse_plan(self.model) if reuse else None
        return plan

    def state_space(self, theta):
        """Matrices of the filter at ``theta``: dict with ``T``, ``R``, ``Q``, ``H``, the index
        vector ``z`` of the observed variables in the state vector, the ``constant`` of the
        measurement equation, the steady state ``ys`` and the model parameters ``params``."""
        theta = np.asarray(theta, float)
        Q, Hm = self.covariances(theta)
        ys, G, Hs, params = self.solve(theta)
        r = self._restrict
        const = ys[self._obs_decl]
        if self.options["loglinear"]:
            const = _rl.log(const)
        return {"T": G[np.ix_(r, r)], "R": Hs[r, :], "Q": Q, "H": Hm, "z": self._mf, "constant": const,
                "ys": ys, "params": params, "G": G, "Hfull": Hs,
                "state_names": [self.model.endo_names[i] for i in r]}

    # ------------------------------------------------------------------ data
    def _setup_trends(self):
        """Linear trends of an ``observation_trends`` block: coefficient expressions per observable."""
        self._trend_expr = None
        table = self.model.declared.trends
        if table is not None:
            unknown = [v for v in table if v not in self.varobs]
            if unknown:
                raise EstimationError(f"observation_trends on non-observed variables: {unknown}")
            self._trend_expr = [table.get(v) for v in self.varobs]

    def _trend(self, params, nobs):
        if self._trend_expr is None:
            return None
        libm = _rl.exact()                 # compute_trend_coefficients.m: eval(t{i}) with Octave's scalar log/exp
        coeff = np.array([0.0 if e is None else float(self.model.eval_expr(e, {"params": params}, libm=libm))
                          for e in self._trend_expr])
        first = int(self.options_first_obs)
        add = np.outer(coeff, np.arange(first, first + nobs))
        if self.options["prefilter"]:                 # bsxfun(@minus, trend_addition, mean(trend_addition, 2))
            add = add - (np.cumsum(add, axis=1)[:, -1:] / nobs if nobs else 0.0)
        return add

    def _observed(self, const, params):
        """``Y = transpose(dataset_.data) - trend`` of ``dsge_likelihood.m`` with ``trend = repmat(constant, 1, nobs) +
        trend_addition`` (the constant and the trend added first, then subtracted from the data, as Dynare rounds)."""
        trend = self._trend(params, self.nobs)
        if trend is None:
            return self.data.T - np.asarray(const, float)[:, None]
        return self.data.T - (np.asarray(const, float)[:, None] + trend)

    def _setup_data(self, data):
        o = self.options
        if data is None:
            data = o["datafile"] or self.model.declared.data_options().get("file")
            if not data:
                raise EstimationError("no data: pass data=... or set the datafile option")
        base = self.model.json_dir.parents[2] if hasattr(self.model, "json_dir") else None
        #: options_.first_obs: the data command leaves it alone (its own first_obs is options_.dataset.first_obs); the integer periods of
        #: heteroskedastic_shocks and the observation trends count from it
        self.options_first_obs = o["first_obs"]
        if not isinstance(data, (dict, np.ndarray)):                   # data command, dates (pydyn.dates)
            from .dates import apply_data_command
            if isinstance(data, (str, Path)) and data != o["datafile"]:
                o = dict(o, datafile=data)
            self.first_date = apply_data_command(self.model, o, base)
            self.options.update({k: o[k] for k in ("datafile", "first_obs", "nobs")})
            o, data = self.options, o["datafile"]
        else:
            self.first_date = None
        xo = {**self.model.options.get("estimation", {}), **{k: v for k, v in o.items() if k.startswith("xls_")}}
        if isinstance(data, (str, Path)):
            from .dates import data_xls_options
            xo = data_xls_options(self.model, data, xo, base)
        raw = load_data(data, self.varobs, base, xls_sheet=xo.get("xls_sheet"), xls_range=xo.get("xls_range"))
        if o["loglinear"] and not o["logdata"]:
            with np.errstate(all="ignore"):
                raw = _rl.log(raw)                     # elementwise C-library log, as Octave
        first = int(o["first_obs"])
        nobs = raw.shape[0] - first + 1 if o["nobs"] is None else int(o["nobs"])
        if first < 1 or nobs < 1 or first - 1 + nobs > raw.shape[0]:
            raise EstimationError(f"first_obs={first} and nobs={nobs} are not consistent with the "
                                  f"{raw.shape[0]} observations in the data")
        self._alldata = raw                              # with the observations before first_obs (DSGE-VAR)
        raw = raw[first - 1:first - 1 + nobs]
        self.rawdata = raw.copy()
        if o["prefilter"]:
            raw = raw - nanmean0(raw)
        self.data = raw
        self.nobs = nobs
        nan = np.isnan(raw)
        self.missing = bool(nan.any())
        if self.missing:
            self._data_index = [np.flatnonzero(~nan[t]) for t in range(nobs)]
            rows = np.flatnonzero(nan.any(axis=1))
            self._no_more_missing = int(rows[-1]) + 1          # 0-based first period without gaps after
        else:
            self._data_index, self._no_more_missing = None, 0
        self._endo_prior = None
        if o["endogenous_prior"]:
            self._endo_prior = self._make_endogenous_prior(raw)

    def check_prefilter(self, theta=None):
        """True if the observed variables have a zero steady state (zero log steady state under
        ``loglinear``); Dynare refuses ``prefilter`` otherwise."""
        ss = self.state_space(self.x0 if theta is None else theta)
        return bool(np.all(np.abs(ss["constant"]) < 1e-9))

    def _filter_initial_state(self, ys, params):
        """The deviation (declaration order, zero elsewhere) of the period-0 state set by a ``filter_initial_state`` block
        (set_Kalman_starting_values.m), or None without a block."""
        if not hasattr(self, "_fis_blocks"):
            self._fis_blocks = self.model.declared.initial_state is not None
        if not self._fis_blocks:
            return None
        from .smoother import _initial_state
        from .perturbation import dr_ordering
        _, state_var, _ = dr_ordering(self.model.lead_lag_incidence)
        return _initial_state(self.model, list(self.model.endo_names), state_var, ys, params, bool(self.options["loglinear"]))

    # ------------------------------------------------------------------ likelihood
    def _check_covariances(self, Q, Hm):
        """check_bounds_and_definiteness_estimation.m, the covariance matrices: _Rejected with info 43, 44 or 72.  Every likelihood
        calls it, those of the OccBin filters too."""
        if self._groups["cx"] and not _ispd(Q[np.ix_(self._Q_check, self._Q_check)]):
            raise _Rejected("covariance matrix of the structural shocks is not positive definite (info 43)",
                            43, _pd_penalty(Q[np.ix_(self._Q_check, self._Q_check)]))
        if (self._groups["cn"] or self._calibrated_cov_ME) and not _ispd(Hm[np.ix_(self._H_check, self._H_check)]):
            raise _Rejected("covariance matrix of the measurement errors is not positive definite (info 44)",
                            44, _pd_penalty(Hm[np.ix_(self._H_check, self._H_check)]))
        if self._calibrated_cov_ME and not _consistent_covariances(Hm):
            pos = [(i, j) for i, j in self._calibrated_cov_ME]
            raise _Rejected("the calibrated covariances of the measurement errors are inconsistent with their variances "
                            "(info 72)", 72, float(sum(Hm[i, j] ** 2 for i, j in pos) * 2))

    def _minus_loglik(self, theta, return_lik=False, per_observation=False):
        """Minus the log likelihood; raises _Rejected with Dynare's reason when it is not defined."""
        o = self.options
        theta = np.asarray(theta, float)
        if o["dsge_var"] is not None and o["dsge_var"] is not False:
            return self._dsge_var_minus_loglik(theta, return_lik)
        Q, Hm = self.covariances(theta)
        self._check_covariances(Q, Hm)
        if (np.count_nonzero(Q.diagonal()) + np.count_nonzero(Hm.diagonal()) < len(self._mf) and self._can_repeat()):
            return self._minus_loglik_ungrouped(theta, return_lik, per_observation)       # stochastically singular: see there
        try:
            ys, G, Hs, params = self._solve_kept(theta)
        except SteadyStateError as exc:
            code_ = getattr(exc, "code", 20)
            raise _Rejected(f"steady state: {exc}", code_, _info_penalty(code_, getattr(exc, "info2", np.nan)),
                            info=(code_, getattr(exc, "info2", np.nan))) from None
        except BlanchardKahnError as exc:
            info = getattr(exc, "info", None)
            if info is not None:                 # the solver's own info(1:2) (dyn_first_order_solver.m, stochastic_solvers.m)
                code, pen = int(info[0]), _info_penalty(int(info[0]), info[1])
            else:
                code, pen = self._bk_penalty(theta)
            raise _Rejected(f"solution: {exc}", code, pen, info=tuple(info) if info is not None else (code, pen)) from None
        if self.endogenous_restrictions is not None:            # dsge_likelihood.m: irf_calibration, moment_calibration
            info = self.restrictions_info(ys, G, Hs, Q)
            if info[0]:
                from .endogenous_restrictions import penalty
                raise _Rejected("the endogenous prior restrictions are violated (info 49)", 49, penalty(info), info=tuple(info))
        plain = self._plain_likelihood() if _rl.regroup() else None
        if plain is not None:                    # the steps below in one compiled call; None: they decide
            res = plain(ys, G, Hs, Q, Hm, bool(o["loglinear"]), o["kalman_tol"], o["riccati_tol"], 2 - o["qz_criterium"],
                        o["lyapunov_complex_threshold"], float(o["Harvey_scale_factor"]) if o["lik_init"] == 2 else 0.0, int(o["presample"]),
                        kalman.LOG2PI, None if self.model.declared.initial_state is None else self._filter_initial_state(ys, params),
                        o["diffuse_kalman_tol"] if o["lik_init"] == 3 else None)
            if res == 2:
                if self._can_repeat():
                    return self._minus_loglik_ungrouped(theta, return_lik, per_observation)
            elif res is not None:
                self.last_filter = "multivariate" if o["lik_init"] != 3 else "multivariate (diffuse)"
                return (res[0], res[1][int(o["presample"]):]) if return_lik else res[0]
        r = self._restrict
        kept = self.__dict__.get("_restrict_ix")
        if kept is None or kept[0] is not r:
            kept = self._restrict_ix = (r, np.ix_(r, r))
        T, R, z = G[kept[1]], Hs[r, :], self._mf
        if not (np.isfinite(T).all() and np.isfinite(R).all()):
            raise _Rejected("the decision rule contains NaN or Inf", 6)
        const = ys[self._obs_decl]
        if o["loglinear"]:
            const = _rl.log(const)
        Y = self._observed(const, params)
        if o["kalman_algo"] == 5 and not o["conditional_likelihood"]:
            return self._skewed_minus_loglik(theta, G, Hs, Q, Hm, Y, ys, params, return_lik)
        if o["conditional_likelihood"]:
            Y = self._after_initial_state(ys, params, T, z, Y)
            return self._conditional_minus_loglik(T, R, Q, Hm, z, Y, pre=int(o["presample"]), return_lik=return_lik)
        exact = _rl.exact()
        QQ = _rl.mtimes(_rl.mtimes(R, Q), R.T) if exact else R @ Q @ R.T      # kalman_filter.m: R*Q*transpose(R)
        QQf = self._heteroskedastic_QQ(R, Q, QQ)          # QQ, or its (mm, mm, nobs + 1) path
        first, replicate = None, bool(getattr(self.model, "_replicate_dynare_bugs", False))
        if QQf.ndim == 3:                                 # the variances of period 1 in the first prediction
            first = heteroskedastic.first_period_change(R, Q, heteroskedastic.qvec(Q, *(x[:, :1] for x in self._het_arrays))[:, :, 0])
        mm = T.shape[0]
        a = np.zeros(mm)
        a0 = self._filter_initial_state(ys, params)
        a_tm0 = None
        if self._groups["i"]:
            if return_lik:
                raise NotImplementedError("the per-observation likelihood (return_lik: newrat's outer product of gradients, "
                                          "the univariate filter's lik matrix) with estimated initial states is not supported")
            a0 = self._init_state_deviation(theta, ys)           # set_Kalman_starting_values.m: M_.endo_initial_state.values
            a_tm0 = np.zeros(mm)
            a_tm0[self._restrict_columns] = a0[self._state_var]
        if a0 is not None:
            a = _rl.mtimes(T, a0[r]).ravel() if exact else T @ a0[r]      # dsge_likelihood.m: a = set_Kalman_starting_values(a, ...); a_0_given_tm1 = T*a
        pre = int(o["presample"])
        kw = dict(kalman_tol=o["kalman_tol"], riccati_tol=o["riccati_tol"], presample=pre)
        dkw = dict(kalman_tol=o["kalman_tol"], diffuse_kalman_tol=o["diffuse_kalman_tol"], presample=pre,
                   data_index=self._data_index)
        algo = o["kalman_algo"]
        dLIK, dp, dlik = 0.0, 0, np.zeros(0)
        double_h = None

        pp_ = len(z)
        def is_correlated():
            """Correlated measurement errors: only the univariate filters ask."""
            return bool(np.any(np.abs(Hm - np.diag(np.diag(Hm))) >= 1e-14))

        def Zmat():
            """Selection matrix and measurement-error variances of the univariate filters.  With correlated measurement
            errors Dynare augments the state vector by the errors (Durbin-Koopman 2012, section 6.4.3): see ``aug_sys``."""
            Zm = np.zeros((pp_, mm))
            Zm[np.arange(pp_), z] = 1.0
            if is_correlated():
                return np.hstack([Zm, np.eye(pp_)]), np.zeros(pp_)
            return Zm, np.diag(Hm).copy()

        def aug_sys(T_, QQ_):
            """T and QQ = R Q R' of the augmented system (identity when the measurement errors are uncorrelated)."""
            if not is_correlated():
                return T_, QQ_
            Ta = np.zeros((mm + pp_, mm + pp_))
            Ta[:mm, :mm] = T_
            if QQ_.ndim == 3:
                Qa = np.zeros((mm + pp_, mm + pp_, QQ_.shape[2]))
                Qa[:mm, :mm, :] = QQ_
                Qa[mm:, mm:, :] = Hm[:, :, None]
            else:
                Qa = np.zeros((mm + pp_, mm + pp_))
                Qa[:mm, :mm] = QQ_
                Qa[mm:, mm:] = Hm
            return Ta, Qa

        def aug_P(P_, H_block):
            if not is_correlated():
                return P_
            Pa = np.zeros((mm + pp_, mm + pp_))
            Pa[:mm, :mm] = P_
            Pa[mm:, mm:] = H_block
            return Pa

        def aug_a(a_):
            return np.concatenate([a_, np.zeros(pp_)]) if is_correlated() else a_

        if o["lik_init"] == 1:
            algo = 2 if algo == 2 else 1
            try:
                P = kalman.lyapunov_solver(self.model, T, R, Q, o, QQ=QQ)     # lyapunov_solver.m
            except kalman.LyapunovError as exc:
                raise EstimationError(str(exc)) from None
            if getattr(self, "analytic_derivation", False):
                # dsge_likelihood.m differentiates the Pstar of this evaluation (lyapunov_fp keeps state between calls)
                self.__dict__["_ad_lik_P"] = (theta.tobytes(), P)
        elif o["lik_init"] == 2:
            algo = 2 if algo == 2 else 1
            P = o["Harvey_scale_factor"] * np.eye(mm)
            if o["Harvey_scale_factor"] == 0:
                P = T @ P @ T.T + QQ
        elif o["lik_init"] == 4:
            # dsge_likelihood.m case 4: the solution of the Riccati equation (the kalman_steady_state MEX file); where it stops,
            # the message is displayed and this evaluation continues with lik_init=1
            algo = 2 if algo == 2 else 1
            try:
                P = kalman.kalman_steady_state(T, QQ, z, Hm)      # no measurement error: the three-argument call, H = 0
            except kalman.KalmanSteadyStateError as exc:
                print(exc)
                print("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
                try:
                    P = kalman.lyapunov_solver(self.model, T, R, Q, o, QQ=QQ)
                except kalman.LyapunovError as exc2:
                    raise EstimationError(str(exc2)) from None
        elif o["lik_init"] == 5:
            # dsge_likelihood.m case 5: the old diffuse filter for the unit-root states only
            algo = 2 if algo == 2 else 1
            try:
                def _uric(smoother):
                    return kalman.unit_root_initial_covariance(
                        T, R, Q, o["Harvey_scale_factor"],
                        lambda Tt, Rt, Qt: kalman.lyapunov_solver(self.model, Tt, Rt, Qt, o), smoother=smoother)
                P = _uric(False)
                if P.shape != (mm, mm) or not np.array_equal(P, _uric(True)):      # the two sizes of the identity part differ
                    # corrected: DsgeSmoother.m's Harvey_scale_factor*eye(np) (always mm x mm), not eye(nunit)
                    if not dynare_bug("lik-init-5-pstar-nunit", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                        P = _uric(True)
            except kalman.LyapunovError as exc:
                raise EstimationError(str(exc)) from None
            if P.shape != (mm, mm):
                raise EstimationError(f"lik_init=5: the initial covariance is {P.shape[0]} x {P.shape[1]} where the state vector has "
                                      f"{mm} elements (dsge_likelihood.m's indexed assignment leaves it too small: Dynare stops "
                                      "with a nonconformant-arguments error)")
        else:
            algo = 3 if algo == 0 else algo
            Pstar, Pinf = kalman.compute_Pinf_Pstar(z, T, R, Q, o["qz_criterium"], self._restrict_columns)
            Pstar = heteroskedastic.first_prediction(Pstar, first, replicate, self.model, Pinf)
            singular = False

            def dp_left(dlik_):
                return len(dlik_) < Y.shape[1]
            if algo == 3:
                dLIK, dlik, a1, P = kalman.kalman_filter_d(Y, a, Pinf, Pstar, T, QQf, Hm, z, **dkw)
                if np.isinf(dLIK):
                    singular = True               # as Dynare: redo the diffuse stage observation by observation
                else:
                    a = a1
            if singular or algo == 4:
                Zm, Hd = Zmat()
                Tu, QQu = aug_sys(T, QQf)
                # dsge_likelihood.m: the density of each observation of the diffuse stage goes to DLIK (llik, one column per
                # variable) when the univariate filter follows; when a multivariate filter follows (a singular diffuse stage
                # with kalman_algo 3) only sum(dlik, 2) is used
                dLIK, dlik, a, P = kalman.univariate_kalman_filter_d(
                    Y, aug_a(a), aug_P(Pinf, np.zeros((pp_, pp_))), aug_P(Pstar, Hm),
                    Tu, QQu, Hd, Zm, lik_matrix=per_observation, **dkw)
                if singular and is_correlated() and dp_left(dlik):
                    # the multivariate filter follows, on a state vector that holds the measurement errors already (their
                    # covariance is in P): Dynare passes H again.  Without the errors the filter starts from the same
                    # distribution and H enters once
                    if dynare_bug("diffuse-corr-me-double-h", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                        double_h = (Tu, QQu, Zm)
                    else:
                        a, P = a[:mm], P[:mm, :mm]
            if np.isnan(dLIK):
                raise _Rejected("the diffuse filter did not leave the diffuse stage, or a variance is negative (info 45)", 45)
            dp = len(dlik)
        if not np.isfinite(P).all():
            raise _Rejected("initial state covariance is not finite", 45)
        if first is not None and o["lik_init"] != 3:
            seen = (T != 0).any(axis=0)
            seen[z] = True
            P = heteroskedastic.first_prediction(P, first, replicate, self.model, rest=seen)
        di = None if self._data_index is None else self._data_index[dp:]
        nmm = max(self._no_more_missing - dp, 0)
        lik = None
        if QQf.ndim == 3:
            QQ = QQf[:, :, dp:]
            if double_h is not None:
                double_h = (double_h[0], double_h[1][:, :, dp:], double_h[2])
        fast = bool(o["fast_kalman_filter"]) and algo in (1, 3) and di is None and QQf.ndim == 2
        if o["fast_kalman_filter"]:
            self._note_fast_filter("" if fast else "the data have gaps" if di is not None else "the variances of the shocks change (heteroskedastic_filter)"
                                   if QQf.ndim == 3 else "the univariate filter runs")
        if fast:
            # dsge_likelihood.m: Chandrasekhar recursions (kalman_filter_fast.m); not with missing data, and diffuse periods
            # are penalised (info 55)
            if dp > 0:
                raise _Rejected("fast_kalman_filter with diffuse periods (info 55)", 55, 0.1)
            LIK, lik = kalman.kalman_filter_fast(Y, a, P, T, Hm, z, kalman_tol=o["kalman_tol"], presample=pre)
            if np.isinf(LIK):
                if not o["use_univariate_filters_if_singularity_is_detected"]:
                    raise _Rejected("the forecast-error covariance is singular (info 50)", 50)
                algo = 2 if algo == 1 else 4
        elif double_h is not None:                      # Dynare's filter after the augmented diffuse stage
            LIK, lik = kalman.kalman_filter_general_z(Y[:, dp:], a, P, *double_h[:2], Hm, double_h[2], diffuse_periods=dp,
                                                      data_index=di, no_more_missing=nmm,
                                                      rescale=bool(o["rescale_prediction_error_covariance"]), **kw)
            if np.isinf(LIK):
                if not o["use_univariate_filters_if_singularity_is_detected"]:
                    raise _Rejected("the forecast-error covariance is singular (info 50)", 50)
                algo = 4
        elif algo in (1, 3):
            out = kalman.kalman_filter(Y[:, dp:], a, P, T, QQ, Hm, z, diffuse_periods=dp, data_index=di,
                                       no_more_missing=nmm, return_lik=True,
                                       steady_tail=self.heteroskedastic_steady_state_gain,
                                       rescale=bool(o["rescale_prediction_error_covariance"]),
                                       zflag=o["lik_init"] == 3, **kw)
            LIK, lik = out
            if np.isinf(LIK) and self._can_repeat():
                return self._minus_loglik_ungrouped(theta, return_lik, per_observation)
            if np.isinf(LIK):
                if not o["use_univariate_filters_if_singularity_is_detected"]:
                    raise _Rejected("the forecast-error covariance is singular (info 50)", 50)
                algo = 2 if algo == 1 else 4
        if algo in (2, 4):
            Zm, Hd = Zmat()
            Tu, QQu = aug_sys(T, QQ)
            if P.shape[0] == mm and is_correlated():      # augment the state of the stationary (or large-variance) start
                P, a = aug_P(P, Hm), aug_a(a)
            _ckernel.singular_variance[0] = False
            LIK, lik = kalman.univariate_kalman_filter(Y[:, dp:], a, P, Tu, QQu, Hd, Zm, diffuse_periods=dp,
                                                       data_index=di, no_more_missing=nmm, return_lik=True,
                                                       lik_matrix=per_observation, **kw)
            if _ckernel.singular_variance[0] and self._can_repeat():
                return self._minus_loglik_ungrouped(theta, return_lik, per_observation)
        self.last_filter = {1: "multivariate", 2: "univariate", 3: "multivariate (diffuse)",
                            4: "univariate (diffuse)"}[algo]
        if np.isinf(LIK):
            raise _Rejected("the forecast-error covariance is singular (info 50)", 50)
        LIK = LIK + dLIK
        if np.isnan(LIK):
            raise _Rejected("the likelihood is NaN (info 45)", 45)
        if np.iscomplexobj(LIK) and np.imag(LIK) != 0:
            # log(det(F)) of a negative determinant (kalman.kalman_filter returns the complex sum, as Octave)
            raise _Rejected("the likelihood is complex (info 46)", 46)
        LIK = float(np.real(LIK))
        if a_tm0 is not None:
            self._lnprior_endo_init = self._init_state_endogenous_prior(a_tm0, T, R, Q)       # dsge_likelihood.m line 845
        if return_lik:
            if np.ndim(lik) == 2:
                # dsge_likelihood.m: the univariate filter's lik has one column per observed variable and DLIK = lik(start:end,:)(:),
                # so that the outer product of gradients (newrat, Hessian=0/2) has a density per observation; after the diffuse
                # stage of the univariate filter lik = [dlik; lik] with dlik the s x pp matrix of univariate_kalman_filter_d
                lik = np.asarray(lik, float)
                if dp > 0:
                    dlik = np.asarray(dlik, float)
                    if dlik.ndim != 2:               # a multivariate diffuse stage, then the univariate filter: Octave's error
                        if lik.shape[1] != 1:
                            raise EstimationError(f"vertical dimensions mismatch ({dlik.shape[0]}x1 vs {lik.shape[0]}x{lik.shape[1]})")
                        dlik = dlik.reshape(-1, 1)
                    lik = np.vstack([dlik, lik])
                return LIK, lik[pre:].ravel(order="F")
            return LIK, np.concatenate([np.sum(dlik, axis=1) if np.ndim(dlik) == 2 else dlik, lik])[pre:]
        return LIK

    def _skewed_minus_loglik(self, theta, G, Hs, Q, Hm, Y, ys, params, return_lik):
        """The likelihood of the pruned skewed Kalman filter (``kalman_algo = 5``; dsge_likelihood.m, kalman_filter_pruned_skewed.m), with
        missing observations too: the state vector holds every endogenous variable, in decision-rule order."""
        from . import skewed_kalman as _sk
        from .skew_normal import CSNError, update_specification
        o = self.options
        replicate = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        ov, _, _ = dr_ordering(self.model.lead_lag_incidence)
        n = len(ov)
        T, R = G[np.ix_(ov, ov)], Hs[ov, :]
        inv = np.empty(n, int)
        inv[ov] = np.arange(n)
        z = inv[self._obs_decl]
        try:
            csn = update_specification(Q, self.skewness(theta))
        except CSNError as exc:
            raise EstimationError(str(exc)) from None
        exact, lik_init = _rl.exact(), int(o["lik_init"])
        QQ = _rl.mtimes(_rl.mtimes(R, Q), R.T) if exact else R @ Q @ R.T
        estimated = bool(self._groups["i"])
        if estimated and return_lik:
            raise NotImplementedError("the per-observation likelihood (return_lik) with estimated initial states is not supported")
        # set_Kalman_starting_values.m: the estimated initial states, else a filter_initial_state block
        a0 = self._init_state_deviation(theta, ys) if estimated else self._filter_initial_state(ys, params)
        a = np.zeros(n)
        pos = self._restrict_columns                        # set_Kalman_starting_values.m: positions in the restricted vector
        if a0 is not None:
            a0 = np.asarray(a0, float)
            a[pos] = a0[self._state_var]
            # with estimated initial states init_state_endogenous_prior.m also takes the covariance at these positions, so that
            # they matter whatever the values
            differs = (not np.array_equal(pos, inv[self._state_var])) if estimated else not np.array_equal(a, a0[ov])
            if differs and not dynare_bug("skew-filter-initial-state", replicate, self.model):
                pos = inv[self._state_var]
                a = a0[ov]
        a_tm0 = a.copy()                                    # dsge_likelihood.m: a_0_given_tm0
        try:
            if lik_init == 1:
                P = kalman.lyapunov_solver(self.model, T, R, Q, o, QQ=QQ)
            elif lik_init == 2:
                P = o["Harvey_scale_factor"] * np.eye(n)
                if o["Harvey_scale_factor"] == 0:
                    P = (_rl.mtimes(_rl.mtimes(T, P), T.T) if exact else T @ P @ T.T) + QQ
            elif lik_init == 4:
                try:
                    P = kalman.kalman_steady_state(T, QQ, z, Hm if np.any(Hm != 0) else None)
                except kalman.KalmanSteadyStateError as exc:
                    print(exc)
                    print("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
                    lik_init = 1
                    P = kalman.lyapunov_solver(self.model, T, R, Q, o, QQ=QQ)
            else:
                def uric(smoother):
                    return kalman.unit_root_initial_covariance(
                        T, R, Q, o["Harvey_scale_factor"], lambda Tt, Rt, Qt: kalman.lyapunov_solver(self.model, Tt, Rt, Qt, o), smoother=smoother)
                P = uric(False)
                if (P.shape != (n, n) or not np.array_equal(P, uric(True))) and not dynare_bug(
                        "lik-init-5-pstar-nunit", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                    P = uric(True)
                if P.shape != (n, n):
                    raise EstimationError(f"lik_init=5: the initial covariance is {P.shape[0]} x {P.shape[1]} where the state vector has {n} elements")
        except kalman.LyapunovError as exc:
            raise EstimationError(str(exc)) from None
        if not np.isfinite(P).all():
            raise _Rejected("initial state covariance is not finite", 45)
        pre = int(o["presample"])
        skewed = bool(len(self._Skew_e0) or self._groups["sx"])
        if self._data_index is not None and (not skewed or dynare_bug("skew-missing-data", replicate, self.model)):
            # dsge_likelihood.m: with missing data missing_observations_kalman_filter runs whatever kalman_algo says, i.e. the Gaussian
            # filter with the variances of the shocks
            LIK, lik = kalman.kalman_filter(
                Y, _rl.mtimes(T, a[:, None]).ravel() if exact else T @ a, P, T, QQ, Hm, z, kalman_tol=o["kalman_tol"], riccati_tol=o["riccati_tol"],
                presample=pre, rescale=bool(o["rescale_prediction_error_covariance"]), data_index=self._data_index,
                no_more_missing=self._no_more_missing, return_lik=True, zflag=True)
        else:
            P, predicted = _sk.first_prediction(lik_init, P, T, QQ, z, Hm, o["Harvey_scale_factor"], replicate, self.model)
            if predicted:
                a = _rl.mtimes(T, a[:, None]).ravel() if exact else T @ a
            LIK, lik = _sk.kalman_filter(Y, a, P, T, R, z, csn, Hm, presample=pre, kalman_tol=o["kalman_tol"], predicted=predicted,
                                         replicate=replicate, rescale=bool(o["rescale_prediction_error_covariance"]),
                                         rng=getattr(self.model, "_dynare_stream", None),
                                         **_sk.filter_options(o["skewed_kalman"]))
        self.last_filter = "pruned skewed"
        if np.isinf(LIK):
            raise _Rejected("the forecast-error covariance is singular (info 50)", 50)
        if np.isnan(LIK):
            raise _Rejected("the likelihood is NaN (info 45)", 45)
        if np.iscomplexobj(LIK) and np.imag(LIK) != 0:
            raise _Rejected("the likelihood is complex (info 46)", 46)
        LIK = float(np.real(LIK))
        if estimated:
            self._lnprior_endo_init = self._init_state_endogenous_prior(a_tm0, T, R, Q, pos)          # dsge_likelihood.m line 845
        return (LIK, np.asarray(lik)[pre:]) if return_lik else LIK

    def _init_state_deviation(self, theta, ys):
        """``set_Kalman_starting_values.m`` with ``M_.endo_initial_state.status``: the deviation of the estimated initial states
        (``theta``'s 'init' entries, set by set_parameters_locally.m into ``M_.endo_initial_state.values``) from the steady state
        ``ys``, in declaration order and zero for the variables that are not states."""
        values = np.zeros(self.model.n_endo)
        for (_, k, _), v in zip(self._groups["i"], theta[self._i_offset:self._i_offset + len(self._groups["i"])]):
            values[k] = v
        a0 = np.zeros(self.model.n_endo)
        st = self._state_var
        if self.options["loglinear"]:
            with np.errstate(all="ignore"):
                a0[st] = _rl.log(values[st]) - _rl.log(ys[st]) if _rl.exact() else np.log(values[st]) - np.log(ys[st])
        else:
            a0[st] = values[st] - ys[st]
        return a0

    def _init_state_endogenous_prior(self, a_tm0, T, R, Q, positions=None):
        """``init_state_endogenous_prior.m``: log density of the initial state under the Gaussian prior with the model's
        unconditional covariance (Lyapunov solution, restricted to the states, directions above ``kalman_tol`` only)."""
        o = self.options
        exact = _rl.exact()
        Pstar = kalman.lyapunov_solver(self.model, T, R, Q, o)
        mf0 = self._restrict_columns if positions is None else positions          # bayestopt_.mf0
        P0 = Pstar[np.ix_(mf0, mf0)]
        if exact:
            U, sv, _ = _rl.svd_full(0.5 * (P0 + P0.T))
        else:
            U, sv, _ = np.linalg.svd(0.5 * (P0 + P0.T))
        ns = len(mf0)
        isp = np.flatnonzero(sv > o["kalman_tol"])
        dd = sv[isp]
        isp = isp[:int(np.sum((dd / dd[0]) > np.finfo(float).eps))]
        UP = U[:, isp]
        S = np.diag(sv[isp])
        # log(det(S)): Octave's det of a (diagonal) full matrix is the product of the diagonal, left to right
        det = 1.0
        for v in sv[isp]:
            det = det * v
        a = np.asarray(a_tm0, float)[mf0]
        if exact:
            log_dS = float(_rl.log(det))
            vv = _rl.mtimes(UP, a, ta=True).ravel()
            t = _rl.mldivide(S.T, vv, trans=False)        # vv' / S = (S' \ vv')'
            quad = float(_rl.mtimes(t.reshape(1, -1), vv.reshape(-1, 1))[0, 0])
            return -(log_dS + quad + ns * float(_rl.log(2 * np.pi))) / 2
        log_dS = np.log(det)
        vv = UP.T @ a
        return float(-(log_dS + vv @ np.linalg.solve(S, vv) + ns * np.log(2 * np.pi)) / 2)

    def _after_initial_state(self, ys, params, T, z, Y):
        """conditional_likelihood with a ``filter_initial_state`` block: the observations less the path ``Z T^t a_0`` of the state of period 0,
        which is the likelihood conditional on that state.  dsge_conditional_likelihood_1.m starts at the steady state and ignores the block
        (Dynare bug initial-state-block-ignored)."""
        a = self._filter_initial_state(ys, params)
        if a is None or not np.any(a) or dynare_bug("initial-state-block-ignored", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            return Y
        a = a[self._restrict]
        path = np.empty_like(Y)
        for t in range(Y.shape[1]):
            a = T @ a
            path[:, t] = a[z]
        return Y - path

    def _conditional_minus_loglik(self, T, R, Q, Hm, z, Y, pre, return_lik=False):
        """``dsge_conditional_likelihood_1.m``: the likelihood of the data conditional on a zero initial state, with the shocks
        recovered from the observations (as many shocks as observed variables, no measurement error, no missing data)."""
        if np.any(Hm != 0) or self._groups["cn"] or self._groups["cx"]:
            raise EstimationError("Option conditional_likelihood does not support declaration of measurement errors. "
                                  "You can specify the measurement errors in the model block directly by adding "
                                  "measurement equations.")
        if self.missing:
            raise EstimationError("Option conditional_likelihood is not compatible with missing observations.")
        pp, rr = Y.shape[0], Q.shape[0]
        if pp != rr:
            raise EstimationError("With conditional_likelihood the number of innovations must be equal to the number of "
                                  "observed varilables!")
        A = R[z, :]
        Qv = None
        if self.options["heteroskedastic_filter"]:
            self._heteroskedastic_QQ(R, Q)                                  # (reads the blocks)
            try:
                Qv = heteroskedastic.densities_by_period(Q, heteroskedastic.qvec(Q, *self._het_arrays),
                                                         bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model,
                                                         self.model.exo_names, pre, np.ones((Y.shape[1], rr), bool))
            except ValueError as exc:
                raise EstimationError(str(exc)) from None
        if _rl.exact() and Qv is None:
            return self._conditional_minus_loglik_octave(T, R, Q, z, Y, pre, return_lik)
        sign, logabs = np.linalg.slogdet(A)
        if sign == 0 or not np.isfinite(logabs):
            raise _Rejected("R(Z,:) is singular (info 50)", 50)
        Lq = np.linalg.cholesky(np.linalg.inv(Q))
        iQc = Lq.T                                                          # chol(inv(Q)), upper
        const = -0.5 * rr * np.log(2 * np.pi) - logabs + np.sum(np.log(np.diag(iQc)))
        Ytild = np.linalg.solve(A, Y)
        Ttild = np.linalg.solve(A, T[z, :])
        S = np.zeros(T.shape[0])
        llik = np.zeros(Y.shape[1])
        from . import _ckernel
        if Qv is not None:                           # each period's shocks with their own covariance matrix
            const, made = const - np.sum(np.log(np.diag(iQc))), {}
            for t in range(Y.shape[1]):
                key = Qv[:, :, t].tobytes()
                if key not in made and t >= pre:
                    try:
                        made[key] = np.linalg.cholesky(np.linalg.inv(Qv[:, :, t])).T
                    except np.linalg.LinAlgError:
                        raise _Rejected("a period's covariance matrix of the shocks is not positive definite (info 43)", 43) from None
        elif _ckernel.lib() is not None:             # compiled loop, bit for bit with the one below
            llik = _ckernel.conditional_lik(Ytild, Ttild, T, R, Lq, const, pre)
        for t in (range(Y.shape[1]) if _ckernel.lib() is None or Qv is not None else ()):
            eps = Ytild[:, t] - Ttild @ S
            S = T @ S + R @ eps
            if t >= pre and Qv is not None:
                C = made[Qv[:, :, t].tobytes()]
                u = C @ eps
                llik[t] = const + np.sum(np.log(np.diag(C))) - 0.5 * (u @ u)
            elif t >= pre:
                u = iQc @ eps
                llik[t] = const - 0.5 * (u @ u)
        LIK = -float(np.sum(llik))
        if np.isinf(LIK):
            raise _Rejected("the likelihood is infinite (info 50)", 50)
        if np.isnan(LIK):
            raise _Rejected("the likelihood is NaN (info 45)", 45)
        return (LIK, -llik) if return_lik else LIK

    @staticmethod
    def _conditional_minus_loglik_octave(T, R, Q, z, Y, pre, return_lik):
        """dsge_conditional_likelihood_1.m statement for statement with Octave's operations: ``chol(inv(Q))``,
        ``[L, U] = lu(R(Z,:))`` (dgetrf; L the row-permuted unit lower factor), ``U\\(L\\Y)`` (``\\`` of the matrix type),
        products by the reference BLAS, ``dot``, the C library's log, sequential sum and product."""
        import math
        from .kalman import _seqsum
        mt = _rl.mtimes
        iQc, p_ = _rl.chol(_rl.inv(Q))
        if p_:
            raise EstimationError("chol: input matrix must be positive definite")
        A = np.asarray(R[z, :], float)
        n = A.shape[0]
        LU, ipiv, _ = _rl._getrf(A)
        Lu = np.tril(LU, -1) + np.eye(n)
        U = np.triu(LU)
        perm = np.arange(n)
        for i, pv in enumerate(ipiv[:n]):              # the row interchanges of dgetrf, applied in order
            j = int(pv) - 1
            perm[[i, j]] = perm[[j, i]]
        L = np.empty_like(Lu)
        L[perm, :] = Lu                                 # L = P' * Lunit
        rr = Q.shape[0]
        d = 1.0
        for v in np.diag(U):
            d = d * v
        const = -.5 * rr * math.log(2 * math.pi) - (math.log(abs(d)) if d != 0 else -math.inf) + \
            _seqsum(_rl.log(np.diag(iQc)))
        Ytild = _rl.mldivide(U, _rl.mldivide(L, Y))
        Ttild = _rl.mldivide(U, _rl.mldivide(L, T[z, :]))
        S = np.zeros((T.shape[0], 1))
        llik = np.zeros(Y.shape[1])
        from . import _ckernel
        fast = _ckernel.lib() is not None and rr == n and Y.shape[1] > 0
        if fast:                                     # the loop below, compiled
            llik = _ckernel.conditional_lik(Ytild, Ttild, T, R, np.ascontiguousarray(iQc.T), const, pre, octave=True)
        for t in (() if fast else range(Y.shape[1])):
            eps = Ytild[:, t:t + 1] - mt(Ttild, S)
            S = mt(T, S) + mt(R, eps)
            if t >= pre:
                u = mt(iQc, eps).ravel()
                llik[t] = const - .5 * _rl._ddot(u, u)
        LIK = -_seqsum(llik)
        if np.isinf(LIK):
            raise _Rejected("the likelihood is infinite (info 50)", 50)
        if np.isnan(LIK):
            raise _Rejected("the likelihood is NaN (info 45)", 45)
        return (LIK, -llik) if return_lik else LIK

    def _dsge_var_minus_loglik(self, theta, return_lik=False):
        """``dsge_var_likelihood.m`` (pydyn.dsge_var) in place of the Kalman-filter likelihood."""
        from . import dsge_var
        if return_lik:
            raise NotImplementedError("DSGE-VAR: no per-observation likelihood")
        o = self.options
        nlag = int(o["dsge_varlag"])
        if getattr(self, "_dvar_moments", None) is None:
            dsge_var.check_model(self)
            first = int(o["first_obs"])
            if first - nlag < 1:
                raise EstimationError(f"DSGE-VAR: first_obs ({first}) - {nlag} cannot be less than the first "
                                      "observation in the dataset; increase first_obs")
            window = self._alldata[first - 1 - nlag:first - 1 + self.nobs]
            if o["prefilter"]:       # makedataset.m demeans the sample together with the VAR's initial conditions
                window = window - nanmean0(window)
            self._dvar_moments = dsge_var.sample_moments(window, nlag)
        Q, _ = self.covariances(theta)
        if not _ispd(Q):
            raise _Rejected("covariance matrix of the structural shocks is not positive definite (info 43)",
                            43, _pd_penalty(Q))
        lam = dsge_var.weight_value(self.model, self.model_params(theta))
        n = len(self.varobs)
        k = n * nlag + 1
        TT = self.nobs
        # dsge_var_likelihood.m: NumberOfObservations = dataset_.nobs, which makedataset has increased by the dsge_varlag initial
        # conditions although var_sample_moments fits the VAR on the observations after them (Y has nobs rows)
        if dynare_bug("dsge-var-sample-size", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            TT = self.nobs + nlag
        if lam < (k + n) / TT:
            raise _Rejected("dsge_prior_weight is below (number of VAR parameters + observables) / T (info 51)",
                            51, abs(TT * lam - (k + n)), info=(51, lam, (k + n) / TT, abs(TT * lam - (k + n))))
        try:
            ys, G, Hs, params = self.solve(theta)
        except SteadyStateError as exc:
            code_ = getattr(exc, "code", 20)
            raise _Rejected(f"steady state: {exc}", code_, _info_penalty(code_, getattr(exc, "info2", np.nan)),
                            info=(code_, getattr(exc, "info2", np.nan))) from None
        except BlanchardKahnError as exc:
            info = getattr(exc, "info", None)
            if info is not None:                 # the solver's own info(1:2) (dyn_first_order_solver.m, stochastic_solvers.m)
                code, pen = int(info[0]), _info_penalty(int(info[0]), info[1])
            else:
                code, pen = self._bk_penalty(theta)
            raise _Rejected(f"solution: {exc}", code, pen, info=tuple(info) if info is not None else (code, pen)) from None
        r = self._restrict
        const = ys[self._obs_decl]
        if o["loglinear"]:
            const = _rl.log(const)
        extras = {}
        lik, code, pen = dsge_var.minus_loglik(G[np.ix_(r, r)], Hs[r, :], Q, self._mf, const, lam, TT, nlag,
                                               self._dvar_moments, o["qz_criterium"], o["lyapunov_complex_threshold"], extras)
        self.last_dsge_var = dict(extras, Hs=Hs, Q=Q, weight=lam, nobs=TT, nlag=nlag)       # what PosteriorIRF's DSGE-VAR draws use
        if code:
            raise _Rejected(f"DSGE-VAR likelihood not defined (info {code})", code, pen)
        self.last_filter = "DSGE-VAR"
        return lik

    def _can_repeat(self):
        """May this evaluation be made again without regrouping?  Not when it leaves something for the next one (as :meth:`_parallel_blocker`)."""
        from . import optimal_policy
        return _rl.regroup() and not self.options.get("lyapunov_fp") and not optimal_policy.is_discretionary(self.model)

    def _minus_loglik_ungrouped(self, theta, return_lik, per_observation):
        """The evaluation again without :func:`pydyn.reflapack.regroup`, from the solution on.  For a forecast-error variance that is
        singular: in a stochastically singular model variances are zero but for rounding, and their signs decide between leaving an
        observation out and an info code, so these decisions are those of the definition, whatever the order of the sums elsewhere."""
        kept = self._solve_cache, self._ss_cache
        self._solve_cache, self._ss_cache = OrderedDict(), OrderedDict()
        try:
            with _rl.ungrouped():
                return self._minus_loglik(theta, return_lik, per_observation)
        finally:
            self._solve_cache, self._ss_cache = kept

    def _heteroskedastic_QQ(self, R, Q, QQ=None):
        """``R Q R'`` (``QQ`` when given) or, with the heteroskedastic_filter option, its path over the sample
        (pydyn.heteroskedastic)."""
        if not self.options["heteroskedastic_filter"]:
            return R @ Q @ R.T if QQ is None else QQ
        key = (self.nobs, int(self.options_first_obs), getattr(self, "first_date", None))
        if getattr(self, "_het_key", None) != key:
            self._het_arrays = heteroskedastic.q_arrays(self.model, *key)
            self._het_key = key
        return heteroskedastic.rqr_path(R, Q, *self._het_arrays)

    def log_likelihood(self, theta) -> float:
        """Log likelihood of the data at ``theta``; ``-inf`` if the steady state or the solution
        fails, or the filter breaks down (the reason is kept in ``last_info``)."""
        self.last_info, self.last_code, self.last_penalty = "", 0, 0.0
        self.last_info_vector = (0,)
        try:
            with np.errstate(all="ignore"):
                return -float(self._minus_loglik(theta))
        except (_Rejected, FloatingPointError, np.linalg.LinAlgError) as exc:
            self.last_info = str(exc)
            self.last_code, self.last_penalty = getattr(exc, "code", 45), getattr(exc, "penalty", 0.1)
            self.last_info_vector = getattr(exc, "info", (self.last_code,))
            return -np.inf

    def log_likelihood_contributions(self, theta) -> np.ndarray:
        """Log density of each observation after the presample."""
        with np.errstate(all="ignore"):
            return -self._minus_loglik(theta, return_lik=True)[1]

    def log_prior(self, theta) -> float:
        """Log prior density (0 for maximum likelihood)."""
        with np.errstate(all="ignore"):
            return self.prior.logpdf(theta)

    #: ``<fname>_prior_restrictions.m`` (dynare_estimation_init.m, dsge_likelihood.m): a callable ``theta -> log prior value``
    #: that the live results layer (pydyn.dynare) sets when the file exists; added to the log prior
    prior_restrictions = None

    def log_posterior(self, theta, bounds=None) -> float:
        """Log posterior kernel, minus the value of Dynare's ``dsge_likelihood``: ``-inf`` outside
        the bounds, when the model cannot be solved, or when the prior density is zero.

        ``bounds=(lb, ub)`` replaces ``self.lb``/``self.ub`` (the bounds of the ``estimated_params``
        block intersected with the prior support). The sampler passes the prior support alone,
        because that is what Dynare's Metropolis-Hastings uses."""
        theta = np.asarray(theta, float)
        lb, ub = (self.lb, self.ub) if bounds is None else bounds
        self.last_info, self.last_code, self.last_penalty = "", 0, 0.0
        self.last_info_vector = (0,)
        if (theta < lb).any():
            k = theta < lb
            self.last_info, self.last_code = "below the lower bound (info 41)", 41
            self.last_penalty = _rb.sum_sq_indexed(lb[k] - theta[k])      # check_bounds_and_definiteness_estimation.m
            return -np.inf
        if (theta > ub).any():
            k = theta > ub
            self.last_info, self.last_code = "above the upper bound (info 42)", 42
            self.last_penalty = _rb.sum_sq_indexed(theta[k] - ub[k])
            return -np.inf
        self._lnprior_endo_init = None                  # set by the likelihoods that use the estimated initial states
        ll = self.log_likelihood(theta)
        if not np.isfinite(ll):
            return -np.inf
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            self.last_info = "the prior density is zero, infinite or NaN (info 40/47)"
            self.last_code, self.last_penalty = 40, 0.1
            return -np.inf
        if self.options["endogenous_prior"]:
            endo = self._endogenous_prior(theta)
            if _rl.exact():                            # dsge_likelihood.m: fval = (likelihood-lnprior-lnpriormom), in this order
                value = -((-ll) - lp - endo)
                return value if self.prior_restrictions is None else value + float(self.prior_restrictions(theta))
            lp = lp + endo
        if self._groups["i"] and self._lnprior_endo_init is not None and not getattr(self, "_unconditional", False):
            # dsge_likelihood.m: fval = likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate): the declared prior of the
            # 'init' parameters is replaced by the endogenous prior
            ip = self._init_prior()
            lninit = ip.logpdf(theta[self._i_offset:self._i_offset + len(self._groups["i"])])
            value = -((-ll) - self._lnprior_endo_init - (lp - lninit))
            if self.prior_restrictions is not None:
                value = value + float(self.prior_restrictions(theta))    # dsge_likelihood.m: fval = fval - tmp
            return value
        if self.prior_restrictions is not None:
            lp = lp + float(self.prior_restrictions(theta))      # dsge_likelihood.m: fval = fval - tmp
        return ll + lp

    def rejection_log_posterior(self, theta, threshold, bounds=None, unconditional=False):
        """``-rejection_objective_function(@dsge_likelihood, theta, threshold, ...)``: the log posterior with
        ``options_.likelihood_base_value = threshold - lnprior``, which only the piecewise Kalman filter of OccBin acts on (it stops
        as soon as an upper bound of the likelihood falls below it); every other filter ignores it, so the value is the log posterior's.
        ``unconditional``: the likelihood without the estimated initial states (``lik_init = 1``), only evaluated for OccBin models."""
        if unconditional:
            raise EstimationError("the unconditional likelihood (draw_init_state_from_smoother.m) is only evaluated for OccBin models")
        return self.log_posterior(theta, bounds=bounds)

    def _init_prior(self):
        """The priors of the 'init' parameters alone (``priordens`` of ``xparam1(IB)`` in init_state_endogenous_prior.m)."""
        if getattr(self, "_init_prior_", None) is None:
            sl = slice(self._i_offset, self._i_offset + len(self._groups["i"]))
            pr = self.prior
            p1, p2 = pr.p1[sl].copy(), pr.p2[sl].copy()
            p1[pr.shape[sl] == 5] = p2[pr.shape[sl] == 5] = np.nan        # uniform: bounds only (as the declared estimated_params entry)
            self._init_prior_ = Prior(pr.shape[sl], p1, p2, pr.p3[sl], pr.p4[sl], names=self.names[sl],
                                      replicate_dynare_bugs=pr.replicate_dynare_bugs)
        return self._init_prior_

    #: :class:`pydyn.endogenous_prior.EndogenousPrior` of the data (None: the option is off, or ignored as Dynare does)
    _endo_prior = None

    def _make_endogenous_prior(self, data):
        """:class:`pydyn.endogenous_prior.EndogenousPrior` for the data, or None where Dynare ignores the option and its bugs are asked for."""
        from .dynare_bugs import warn_outer
        from .endogenous_prior import EndogenousPrior, EndogenousPriorNote
        o, replicate = self.options, bool(getattr(self.model, "_replicate_dynare_bugs", False))

        def warn(text, key=None):
            warn_outer(text, EndogenousPriorNote, stacklevel=3, key=key)
        if o["dsge_var"] not in (None, False) and self._dynare_ignores_endogenous_prior("dsge_var_likelihood.m"):
            return None
        if o["conditional_likelihood"] and replicate:
            raise EstimationError("endogenous_prior with conditional_likelihood: Dynare 7.2 stops with an error "
                                  "(dsge_conditional_likelihood_1.m calls endogenous_prior.m without the information on the data)")
        return EndogenousPrior(o, data, self.varobs, replicate, warn)

    def _dynare_ignores_endogenous_prior(self, mfile):
        """Say that Dynare's ``mfile`` ignores ``endogenous_prior``; True where pydyn does as well (replicate_dynare_bugs)."""
        from .dynare_bugs import warn_outer
        from .endogenous_prior import EndogenousPriorNote
        replicate = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        warn_outer(f"endogenous_prior: Dynare 7.2 ignores this option without a message here ({mfile}). "
                   + ("It is ignored here too (replicate_dynare_bugs)." if replicate else "pydyn adds the prior to the posterior."),
                   EndogenousPriorNote, stacklevel=4)
        return replicate

    def _endogenous_prior(self, theta):
        """``lnpriormom`` of ``endogenous_prior.m`` (pydyn.endogenous_prior), added to the log prior."""
        ep = self._endo_prior
        if ep is None:                                       # ignored, as Dynare does (replicate_dynare_bugs)
            return 0.0
        o = self.options
        if o["lik_init"] != 1 and not ep.finite_sample:
            raise EstimationError("Endogenous prior not supported with non-stationary models" + (
                "" if ep.replicate else " (endogenous_prior_finite_sample = true allows them)"))
        ss = self.state_space(theta)
        T, R, Q, z = ss["T"], ss["R"], ss["Q"], ss["z"]
        if o["lyapunov_fp"]:
            raise EstimationError("lyapunov=fixed_point with endogenous_prior is not supported: Dynare reuses the Pstar of the "
                                  "likelihood evaluation, and a second fixed-point solve would change its warm start")

        def variances():
            if _rl.exact():
                P = kalman.lyapunov_solver(self.model, T, R, Q, o)
            else:
                P = kalman.lyapunov_symm(T, R @ Q @ R.T, o["qz_criterium"], o["lyapunov_complex_threshold"])
            return P[np.ix_(z, z)]

        def model():
            from .pruned_moments import Linear
            return Linear(np.asarray(T, float), np.asarray(R, float), np.asarray(Q, float), np.eye(len(T))[z], self.varobs)
        return ep.log_density(self._observed(ss["constant"], ss["params"]), variances, model, ss["H"])

    def objective(self, theta, bounds=None):
        """Dynare's objective function: ``(fval, code, penalty)`` with ``fval`` minus the log posterior
        kernel (``inf`` where it is not defined), and Dynare's ``info(1)`` and ``info(4)``. The
        penalty is exact for bound violations and non-positive-definite covariance matrices and for
        Blanchard-Kahn failures; for a failing steady state Dynare uses the squared residuals, here
        0.1 is returned (as Dynare does for all other failures)."""
        lp = self.log_posterior(theta, bounds)
        if np.isfinite(lp):
            return -lp, 0, 0.0
        return np.inf, (self.last_code or 45), (self.last_penalty if self.last_code else 0.1)

    def objective_score(self, theta, hessian=""):
        """``dsge_likelihood`` with ``analytic_derivation`` (pydyn.analytic_derivation): ``(fval, code, penalty, gradient,
        hess)``.  ``fval``, ``code`` and ``penalty`` are those of :meth:`objective`; ``gradient`` is the analytic gradient of
        ``fval`` (a 1-d array; where the objective is not defined Dynare's placeholder: NaN after a bound or definiteness
        failure, ones after a failure of the steady state or of the solution); ``hess`` is the outer product of the
        per-period scores with ``hessian='opg'`` (``analytic_Hessian``; newrat), else None."""
        from . import analytic_derivation as _ad
        theta = np.asarray(theta, float)
        fval, code, pen = self.objective(theta)
        if code:
            solve_codes = (3, 4, 5, 6, 19, 20, 21, 23, 26, 49, 81, 84, 85, 86, 401, 402, 403, 411, 412, 413)
            g = np.ones(self.n) if code in solve_codes else np.full(self.n, np.nan)
            return fval, code, pen, g, None
        try:
            key = (theta.tobytes(), hessian == "opg")
            hit = getattr(self, "_ad_last", None)
            if hit is not None and hit[0] == key:
                g, h = hit[1]
            else:
                with np.errstate(all="ignore"):
                    g, h = _ad.score(self, theta, want_opg=(hessian == "opg"))
                self._ad_last = (key, (g, h))
        except (FloatingPointError, np.linalg.LinAlgError):
            return np.inf, 45, 0.1, np.full(self.n, np.nan), None
        return fval, 0, 0.0, np.array(g, float), (None if h is None else np.array(h, float))

    def analytic_hessian(self, theta, rel_step=1e-3, scale=0.005, order=4):
        """Hessian of minus the log posterior kernel at ``theta`` from the analytic score (the use of Dynare's
        ``analytic_Hessian='full'`` after the optimiser, for ``cova_compute``).  Dynare 7.2 differentiates its filters a second
        time; pydyn has no second derivatives of the solution, so each column is the derivative of the analytic score by
        Richardson-extrapolated central differences (error of order ``rel_step ** 4``, the step shrunk where the score
        is not defined at a displaced point), then symmetrised."""
        theta = np.asarray(theta, float)
        n = self.n
        Hm = np.full((n, n), np.nan)

        def sc(v):
            f, code, _, g, _ = self.objective_score(v)
            return g if (code == 0 and np.isfinite(g).all()) else None
        for i in range(n):
            h0 = rel_step * max(abs(theta[i]), 1e-2)
            # the objective varies on the scale of the parameter's standard error, which may be far smaller than its
            # value (a beta-distributed parameter near one): take the step from a first estimate of the curvature
            hp = 0.1 * h0
            g1, g2 = sc(theta + hp * np.eye(n)[i]), sc(theta - hp * np.eye(n)[i])
            if g1 is not None and g2 is not None:
                curv = (g1[i] - g2[i]) / (2 * hp)
                if np.isfinite(curv) and curv > 0:
                    h0 = min(h0, scale / np.sqrt(curv))
            col = None
            for _ in range(6):
                pts = []
                mult = (1, -1, 2, -2) if order == 4 else (1, -1, 2, -2, 3, -3)
                for m_ in mult:
                    v = theta.copy()
                    v[i] += m_ * h0
                    pts.append(sc(v))
                if all(q is not None for q in pts):
                    if order == 4:
                        col = (8 * (pts[0] - pts[1]) - (pts[2] - pts[3])) / (12 * h0)
                    else:
                        col = (45 * (pts[0] - pts[1]) - 9 * (pts[2] - pts[3]) + (pts[4] - pts[5])) / (60 * h0)
                    break
                h0 /= 4
            if col is None:                         # one-sided at a boundary
                g0 = sc(theta)
                h0 = rel_step * max(abs(theta[i]), 1e-2)
                for _ in range(6):
                    for sgn in (1, -1):
                        v1, v2 = theta.copy(), theta.copy()
                        v1[i] += sgn * h0
                        v2[i] += sgn * 2 * h0
                        p1, p2 = sc(v1), sc(v2)
                        if g0 is not None and p1 is not None and p2 is not None:
                            col = sgn * (-3 * g0 + 4 * p1 - p2) / (2 * h0)
                            break
                    if col is not None:
                        break
                    h0 /= 4
            if col is not None:
                Hm[:, i] = col
        return (Hm + Hm.T) / 2

    # ------------------------------------------------------------------ mode, Hessian, Laplace
    def hessian(self, theta, gstep=None):
        """Hessian of minus the log posterior at ``theta`` (Dynare's ``hessian.m``)."""
        return hessian(lambda x: -self.log_posterior(x), theta, gstep or self.options["gstep"])

    @staticmethod
    def inverse_hessian(hh):
        """Inverse computed after scaling to unit diagonal, as in ``dynare_estimation_1.m``."""
        hsd = np.sqrt(np.diag(hh))
        s = np.outer(hsd, hsd)
        if _rl.exact():                               # inv(hh./(hsd*hsd'))./(hsd*hsd') with Octave's inv
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return _rl.inv(hh / s) / s
        return np.linalg.inv(hh / s) / s

    def laplace(self, theta, inv_hessian) -> float:
        """Laplace approximation of the log marginal data density."""
        with np.errstate(invalid="ignore"):                  # a negative variance: NaN, said by _check_hessian
            stdh = np.sqrt(np.diag(inv_hessian))
        if np.any(~np.isfinite(stdh)) or not _ispd(inv_hessian):
            return np.nan
        logdet = np.log(np.linalg.det(inv_hessian / np.outer(stdh, stdh))) + 2 * np.sum(np.log(stdh))
        return 0.5 * self.n * np.log(2 * np.pi) + 0.5 * logdet + self.log_posterior(theta)

    #: ``options_`` of a session: what MATLAB lines have set in ``options_.csminwel``, ``options_.solveopt`` ... (:meth:`_struct_options`)
    optimizer_options = None

    def _struct_options(self, step):
        """The fields of the optimiser's structure in ``options_`` (``options_.csminwel.maxiter = 50;``) that differ from Dynare's defaults, under
        the names of the ``optim`` option, which overrides them (dynare_minimize_objective.m)."""
        try:
            name, names = _OPTIMIZER_STRUCTS[int(step)]
        except (KeyError, TypeError, ValueError):
            return {}
        given = None if self.optimizer_options is None else self.optimizer_options.get(name)
        if given is None:
            return {}
        unread = ()
        if name == "newrat":          # the tolerance is tolerance.f_analytic under analytic_derivation, tolerance.f otherwise
            read, unread = ("tolerance.f_analytic", "tolerance.f") if self.analytic_derivation else ("tolerance.f", "tolerance.f_analytic")
            names = {**names, read: "TolFun"}
            names.pop(unread, None)
            unread = (unread,)
        out = {}
        for field, default in _struct_defaults(name):
            if field in unread:
                continue
            v = given
            for part in field.split("."):
                v = v.get(part) if hasattr(v, "get") else None
            if v is None or isinstance(v, str) and v == default:
                continue
            if not isinstance(v, str):
                try:
                    v = np.asarray(v, float).ravel()
                except (TypeError, ValueError):
                    raise EstimationError(f"options_.{name}.{field} is not a number") from None
                d = np.asarray([] if default is None else default, float).ravel()
                if np.array_equal(v, d, equal_nan=True) or not v.size:
                    continue
                v = float(v[0]) if v.size == 1 else v
            if field in names:
                out[names[field]] = v
            elif field not in ("silent", "DisplayInterval", "Display", "DISPLAY", "DispFinal", "DispModulo", "LogModulo", "LogTime",
                               "SaveVariables", "WarnOnEqualFunctionValues"):     # these write logs and state files only
                _opt.warn_once(self.model, f"options_.{name}.{field} is not honoured by pydyn (mode_compute={int(step)})")
        return out

    def mode(self, x0=None, method=None, compute_hessian=None, tol=1e-9, maxiter=5000, polish=False,
             mode_compute=None, mode_file=None, optim=None, additional_optimizer_steps=None, rand=None,
             verbose=False, rng=None, hessian0=None):
        """Posterior mode (maximum-likelihood estimate without priors), its Hessian and the Laplace
        approximation, starting from ``x0`` (default: the initial values of the ``estimated_params``
        block, else the prior means).

        Which optimiser runs is decided by ``method``/``mode_compute`` (keyword, else the
        ``mode_compute`` option of the ``estimation`` command if the ``.mod`` file gives one):

        ``4`` (the default when nothing is specified)
            :func:`csminwel`, a port of Dynare's ``csminwel1.m``. It follows Dynare's iterates
            (see :func:`csminwel` for how closely). ``optim`` options: ``MaxIter``, ``TolFun``,
            ``NumgradAlgorithm``, ``NumgradEpsilon``, ``InitialInverseHessian`` (a matrix, or a
            string that Dynare ``eval``s: numbers, ``eye``/``zeros``/``ones``/``diag``, matrix literals, arithmetic; see
            :func:`eval_matrix_expression`), ``verbosity``; ``SaveFiles`` has no effect.
            Dynare's own default is ``mode_compute=5`` (newrat, ported, see below); csminwel stays
            pydyn's default (a one-time warning says so) because it is a Dynare algorithm validated
            evaluation by evaluation against Dynare, and because on the two reference models it
            needed 2-3 times fewer evaluations than the ``"scipy"`` routine and stopped within
            1e-4 posterior standard deviations of Dynare's csminwel optimum (``"scipy"``: 3e-3).
            Like Dynare it does not enforce bounds: outside them the objective returns Dynare's
            penalty.
        ``"scipy"``
            Two bounded quasi-Newton searches with numerical gradients, scipy's SLSQP and then
            L-BFGS-B from its solution, keeping the best point: pydyn's own routine (the default of
            earlier versions), not a Dynare algorithm; it keeps every iterate inside the bounds of
            the ``estimated_params`` block. ``polish=True`` adds restarts of a simplex search. The
            old name ``"auto"`` is accepted.
        ``2``, ``3``, ``7``, ``8``, ``9``
            Ports: ``2`` Dynare's simulated annealing (:mod:`pydyn.simulated_annealing`, uniforms from Octave's stream),
            ``3`` Octave's ``fminunc`` (:mod:`pydyn.fminunc`, its finite-difference gradient and trust-region BFGS), ``7``
            Octave's ``fminsearch`` (:mod:`pydyn.fminsearch`), ``8`` Dynare's simplex routine (:mod:`pydyn.simplex`) and
            ``9`` Dynare's CMA-ES (:mod:`pydyn.cmaes`; its populations are ``randn`` draws on the normal stream of Octave's
            generator, ``rng``, the run's, so the stream afterwards is Octave's). ``optim`` keys as Dynare reads them for
            each (``MaxIter``, ``MaxFunEvals``, ``TolFun``, ``TolX``, ... see the modules). Bounds are Dynare's: a point
            outside them has the objective ``Inf``, whatever the optimiser.
        ``10``, ``101``
            Ports of Dynare's ``simpsa.m`` (:mod:`pydyn.simpsa`; uniforms from Octave's stream in the order and shape ``simpsa``
            asks for them; ``replicate_dynare_bugs`` reproduces its stale simplex value after a multiple contraction, see the
            README) and ``solvopt.m`` with ``apprgrdn.m`` (:mod:`pydyn.solvopt`, unconstrained like Dynare's call; with
            ``analytic_derivation`` the analytic score is the gradient, as in Dynare).
        ``1``
            the optim package's ``fmincon`` as Octave runs it (:mod:`pydyn.fmincon`, a port: ``Algorithm='active-set'`` is
            Octave's ``sqp`` with its active-set QP solver and central finite differences ``__dfdp__``). ``optim`` keys:
            ``MaxIter``, ``TolFun``, ``TolX``, ``MaxFunEvals``, ``FinDiffType``, ``FinDiffRelStep``, ``TypicalX``,
            ``Algorithm`` (``'lm_feasible'`` selects the other backend), ``Display``; others are refused. With
            ``analytic_derivation`` Dynare runs ``lm_feasible`` on the analytic score of the likelihood (:mod:`pydyn.analytic_derivation`). The old scipy stand-in is gone (``mode_compute='scipy'`` is pydyn's own routine).
        ``0``
            No optimisation. With ``mode_file`` the mode (and Hessian, if stored) are read from an
            ``.npz`` file written by :meth:`save_mode` or from a Dynare ``_mode.mat`` file; the
            Hessian is recomputed only if the file has none. Without ``mode_file`` Dynare would
            take the initial values as the mode: ``mode()`` being an explicit request for a mode,
            pydyn then runs csminwel and says so in a warning.
        any other scipy ``minimize`` method name
            used as is, without bounds.

        ``5``
            newrat (Dynare's default optimiser), ported in :mod:`pydyn.newrat` (``optim``: ``TolFun``,
            ``MaxIter``, ``TolGstep``, ``TolGstepRel``, ``robust``; ``Hessian=1`` only).

        ``6``
            gmhmaxlik (:mod:`pydyn.gmhmaxlik`, ported): Metropolis-Hastings draws from ``rng`` (Octave's stream) tune the
            scale of the jumping distribution and estimate the posterior covariance, then climb to the mode; the Hessian
            is the inverse of that covariance (no numerical Hessian), ``scale`` the tuned scale.  ``optim``:
            ``NumberOfMh``, ``ncov-mh``, ``nscale-mh``, ``nclimb-mh``, ``InitialCovarianceMatrix``, ``AcceptanceRateTarget``.
            ``hessian0`` is the Hessian of a mode file (``hh`` of ``dynare_estimation_init.m``), the covariance the
            first call starts from with ``InitialCovarianceMatrix='previous'`` (the default when there is one).

        Other values of ``mode_compute`` (11-13, 102, ...) raise ``NotImplementedError``.
        ``additional_optimizer_steps``: further ``mode_compute`` values run one after the other from
        the previous optimum. ``cova_compute=0`` (or ``compute_hessian=False``) skips the Hessian:
        the result then has no standard deviations and no Laplace approximation.
        ``use_penalized_objective_for_hessian`` is honoured. ``rand`` supplies csminwel's random
        numbers (see :func:`csminwel`).
        """
        from . import options as _opt
        o = self.options
        if method == "auto":
            method = "scipy"
        first = method if method is not None else (mode_compute if mode_compute is not None else o["mode_compute"])
        if first is None:
            _opt.warn_once(self.model, "mode_compute not given: Dynare's default is 5 (newrat, available as "
                           "mode_compute=5); Estimation.mode() uses 4 (csminwel) as its default")
            first = 4
        steps = [first]
        extra = additional_optimizer_steps if additional_optimizer_steps is not None else o["additional_optimizer_steps"]
        # dynare_estimation_1.m: with mode_compute=0 the optimisation block is skipped as a whole, so additional_optimizer_steps
        # (which stay in options_ after an earlier estimation command) are not run
        first_is_zero = isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool) and first == 0
        if not first_is_zero:
            steps += list(np.atleast_1d(extra)) if extra is not None and np.size(extra) else []
        mode_file = mode_file if mode_file is not None else o["mode_file"]
        opt = _parse_optim(optim if optim is not None else o["optim"])
        use_parallel = None                  # optim=('UseParallel', ...): None = not given
        for k_ in [k for k in opt if str(k).lower() == "useparallel"]:
            use_parallel = _use_parallel_flag(opt.pop(k_))
        if compute_hessian is None:
            compute_hessian = bool(o["cova_compute"])
        x = np.array(self.x0 if x0 is None else x0, float)
        nfev = [0]
        big = 1e12

        last_raw = [None]

        def f(v):
            nfev[0] += 1
            val = -self.log_posterior(v)
            last_raw[0] = val
            return val if np.isfinite(val) else big

        msgs, ok, loaded_hessian = [], True, None
        niter = 0
        hh_cur = None if hessian0 is None or not np.size(hessian0) else np.asarray(hessian0, float)   # dynare's ``hh``
        mc6 = None                                                   # (Hessian, Scale) of the last gmhmaxlik step
        optim_given = opt
        for istep, step in enumerate(steps):
            opt = {**self._struct_options(step), **optim_given}
            if isinstance(step, (float, np.floating, np.integer)) or (isinstance(step, str) and step.lstrip("-").isdigit()):
                step = int(step)
            if step is None:
                step = 4
            if step == 0:
                if mode_file:
                    x, loaded_hessian = self.load_mode(mode_file)
                    msgs.append(f"mode read from {mode_file}")
                    continue
                if x0 is None and istep == 0:
                    _opt.warn_once(self.model, "mode_compute=0 without mode_file: Dynare would use the initial values "
                                   "as the mode; Estimation.mode() runs its default optimiser (4, csminwel) instead")
                step = 4
            if use_parallel and step not in (1, 3) and (callable(step) or step in (2, 4, 5, 6, 7, 8, 9, 10, 101, "scipy")):
                raise NotImplementedError(
                    f"optim: 'UseParallel' is not an option of mode_compute={step if not callable(step) else 'a user minimiser'}: "
                    "only mode_compute=1 (fmincon) and 3 (fminunc) honour it in pydyn (their finite-difference gradients are "
                    "evaluated by several processes); pydyn does not ignore an option it does not honour; remove it or set it to false")
            # the start point is checked by evaluating the objective, except in a pydyn.dynare run whose initial_estimation_checks
            # evaluated it without a failure: dynare_estimation_1.m evaluates it there only, and the optimisers evaluate their own
            # start (an extra evaluation would move state that one evaluation leaves for the next: lyapunov=fixed_point's warm
            # start).  scipy's stand-ins need the value.
            chk = getattr(self, "_dynare_start_check", None)
            pre = not (chk is not None and not isinstance(step, str)
                       and (istep > 0 or np.array_equal(chk["x"], x)))
            fx = None
            if pre:
                fx = f(x)
                if not np.isfinite(last_raw[0]):      # a finite objective above 1e12 (a prior density near 0) is not refused
                    raise EstimationError(f"the log posterior is not finite at the initial values: {self.last_info}")
            if step == "scipy":
                width = np.where(np.isfinite(self.ub - self.lb), self.ub - self.lb, 1.0)
                bnds = [(lo + 1e-10 * w if np.isfinite(lo) else None, hi - 1e-10 * w if np.isfinite(hi) else None)
                        for lo, hi, w in zip(self.lb, self.ub, width)]
                stages = [("SLSQP", {"ftol": 1e-12, "eps": 1e-7, "maxiter": maxiter}),
                          ("L-BFGS-B", {"ftol": 1e-13, "gtol": 1e-7, "eps": 1e-7, "maxiter": maxiter, "maxls": 40})]
                for name, sopt in stages:
                    try:
                        with quiet_numerics():
                            res = optimize.minimize(f, x, method=name, bounds=bnds, options=sopt)
                    except (ValueError, FloatingPointError) as exc:
                        msgs.append(f"{name}: failed ({exc})")
                        continue
                    fr = f(res.x)
                    if fr < fx:
                        x, fx = np.array(res.x), fr
                    msgs.append(f"{name}: {res.message}")
                if polish:
                    for _ in range(8):
                        res = optimize.minimize(f, x, method="Nelder-Mead",
                                                options={"xatol": 1e-10, "fatol": tol, "maxiter": 4 * maxiter,
                                                         "maxfev": 4 * maxiter, "adaptive": True})
                        improved = fx - res.fun
                        if res.fun < fx:
                            x, fx = np.array(res.x), res.fun
                        if improved < tol:
                            break
                    msgs.append(f"Nelder-Mead: {res.message}")
            elif step == 4:
                H0 = opt.get("InitialInverseHessian")
                if isinstance(H0, str):
                    H0 = eval_matrix_expression(H0, "H0 = eval(options_list{i,2}) of dynare_minimize_objective.m")
                if H0 is not None and np.shape(np.atleast_2d(H0)) != (self.n, self.n):
                    raise EstimationError(f"optim: InitialInverseHessian has size {np.shape(np.atleast_2d(H0))}, the problem has "
                                          f"{self.n} parameters")
                unknown = set(opt) - {"MaxIter", "InitialInverseHessian", "TolFun", "NumgradAlgorithm", "NumgradEpsilon",
                                      "verbosity", "SaveFiles"}
                if unknown:
                    warnings.warn(f"csminwel: unknown option(s) {sorted(unknown)}")      # as Dynare
                if "SaveFiles" in opt and opt["SaveFiles"]:
                    _opt.warn_once(self.model, "optim: SaveFiles has no effect (csminwel writes no files in pydyn)")

                def counted(v):
                    nfev[0] += 1
                    return self.objective(v)
                an4 = None
                if self.analytic_derivation:
                    def an4(v):                    # penalty_objective_function with five outputs: value, flag, gradient
                        nfev[0] += 1
                        fv, code, pen, gr, _ = self.objective_score(v)
                        return fv, code, pen, gr
                if rand is None and rng is not None and hasattr(rng, "u"):
                    # csminwel1.m: Hcliff = H + diag(diag(H).*rand(nx,1)), drawn from the run's Octave stream
                    rand = lambda n_: rng.rand((n_, 1)).ravel()                                        # noqa: E731
                res = csminwel(counted, x, H0=H0, crit=float(opt.get("TolFun", 1e-7)), nit=int(opt.get("MaxIter", 1000)),
                               method=int(opt.get("NumgradAlgorithm", o["gradient_method"])),
                               epsilon=float(opt.get("NumgradEpsilon", o["gradient_epsilon"])), rand=rand,
                               verbose=verbose, analytic=an4,
                               replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))
                if res["retcode"] == -1:
                    raise EstimationError(f"csminwel: bad initial parameter ({self.last_info})")
                x = res["x"]
                niter += res["iterations"]
                self.last_csminwel = res
                msgs.append(f"csminwel: {res['message']} ({res['iterations']} iterations, {res['fcount']} evaluations)")
            elif step == 5:                       # newrat, Dynare's default (pydyn.newrat)
                from . import newrat as _newrat
                res = _newrat.run_mode(self, x, opt, nfev, verbose)
                x = res["x"]
                niter += res["iterations"]
                self.last_newrat = res
                msgs.append(f"newrat: {res['message']} ({res['iterations']} iterations, {res['fcount']} evaluations)")
            elif step == 6:                       # gmhmaxlik (pydyn.gmhmaxlik, ported) on Octave's streams
                from .gmhmaxlik import gmhmaxlik as _gmhmaxlik, GmhmaxlikError
                rng_ = self._octave_stream(rng, 6)
                # dynare_estimation_1.m computes hh after every optimiser (_stage_hessian at the end of the previous stage): the
                # Initial_Hessian of this one

                def gm(v):
                    nfev[0] += 1
                    return self.objective(v)[0]
                try:
                    p2_6 = self.prior.p2
                    if getattr(self, "_block", False) and np.size(p2_6) > np.size(x):
                        # TaRB hands gmhmaxlik the prior vector of ALL the parameters for a block of some of them
                        if not dynare_bug("tarb-gmhmaxlik-full-prior-vector",
                                          bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                            p2_6 = np.asarray(p2_6, float)[self._block_index if self._block_index is not None else slice(0, np.size(x))]
                    x6, h6, sc6, fv6, fc6 = _gmhmaxlik(gm, x, hh_cur, self.jscale()[1], np.column_stack([self.lb, self.ub]),
                                                       p2_6, opt, rng_)
                except GmhmaxlikError as exc:
                    raise EstimationError(str(exc)) from None
                x = np.asarray(x6, float)
                hh_cur = h6
                mc6 = (h6, sc6)
                msgs.append(f"gmhmaxlik (Dynare's, ported): scale {sc6:g} ({fc6} evaluations)")
            elif step == 7:                       # fminsearch as Octave runs it (pydyn.fminsearch, ported)
                from .fminsearch import fminsearch as _fminsearch
                known = {"maxiter": "MaxIter", "maxfunevals": "MaxFunEvals", "tolfun": "TolFun", "tolx": "TolX"}
                nm = {"MaxIter": 6000, "MaxFunEvals": 1000000, "TolFun": 1e-8, "TolX": 1e-6}
                for k_, v_ in opt.items():
                    key = known.get(str(k_).lower())
                    if key is None:
                        if str(k_).lower() in ("display", "funvalcheck", "outputfcn"):
                            if str(k_).lower() != "display":
                                raise NotImplementedError(f"optim: {k_} with mode_compute=7 is not supported")
                            continue
                        raise NotImplementedError(f"optim: unknown option {k_!r} for mode_compute=7")
                    nm[key] = float(v_)

                def fm(v):
                    nfev[0] += 1
                    return self.objective(v)[0]
                xs, fs, flag, out_ = _fminsearch(fm, x, tol_x=nm["TolX"], tol_f=nm["TolFun"],
                                                 max_fun_evals=nm["MaxFunEvals"], max_iter=nm["MaxIter"])
                x = xs
                niter += out_["iterations"]
                ok = ok and flag >= 0
                msgs.append(f"fminsearch (Octave's Nelder-Mead, ported): {out_['message'].strip()} "
                            f"({out_['iterations']} iterations, {out_['funcCount']} evaluations)")
            elif step == 2:                       # simulated annealing (Dynare's simulated_annealing.m, ported)
                from .simulated_annealing import simulated_annealing, SAOPT
                rng_ = self._octave_stream(rng, 2)
                so_ = dict(SAOPT)
                for k_, v_ in opt.items():
                    if k_ in so_:
                        so_[k_] = float(np.asarray(v_).ravel()[0]) if not isinstance(v_, str) else float(v_)
                    else:
                        warnings.warn(f"solveopt: Unknown option ({k_})!")        # Dynare's own (misnamed) warning
                huge = float(o["huge_number"])
                lo_ = np.where(np.isinf(self.lb), -huge, self.lb)
                hi_ = np.where(np.isinf(self.ub), huge, self.ub)

                def sa_fun(v):
                    nfev[0] += 1
                    return self.objective(v)[0]
                xo, fo, flag, n_acc, n_tot, n_oob, *_, msg_ = simulated_annealing(sa_fun, x, so_, lo_, hi_, rng_)
                x = np.asarray(xo, float)
                niter += int(n_tot)
                ok = ok and flag == 0
                msgs.append(f"simulated annealing (ported): {msg_} ({n_tot} draws, {n_acc} accepted, {n_oob} out of bounds)")
            elif step == 3:                       # fminunc as Octave runs it (pydyn.fminunc, ported)
                from .fminunc import fminunc as _fminunc, dynare_fminunc_options
                an_ = bool(self.analytic_derivation)
                kw = dynare_fminunc_options(opt, an_, "mode_compute=3")
                if not an_:
                    kw.pop("grad_obj")

                def fu(v):
                    nfev[0] += 1
                    if an_:                        # analytic_gradient_wrapper: [fval, grad]
                        fv, _, _, gr, _ = self.objective_score(v)
                        return fv, gr
                    return self.objective(v)[0]
                # optim=('UseParallel', true): __fdjac__'s evaluations run in worker processes (none with analytic_derivation)
                with _ParallelGradient(self, use_parallel and not an_, nfev) as pg:
                    xs, fs, flag, out_ = _fminunc(fu, x, batch=pg.batch, **kw)
                x = xs
                niter += out_["iterations"]
                ok = ok and flag > 0
                msgs.append(f"fminunc (Octave's trust-region BFGS, ported): exit flag {flag} ({out_['iterations']} iterations, "
                            f"{out_['funcCount']} evaluations)")
            elif step == 8:                       # Dynare's simplex (pydyn.simplex, ported)
                from .simplex import simplex_optimization_routine, simplex_options

                def sx(v):
                    nfev[0] += 1
                    fval, code, _ = self.objective(v)
                    return fval, code == 0
                n0 = nfev[0] - int(pre)                    # without the evaluation that checks the start point above
                res = simplex_optimization_routine(sx, x, simplex_options(opt))
                nfev[0] = n0 + res.func_count                  # the routine's own count (funcCount of Dynare's output)
                x = res.x
                niter += res.iterations
                ok = ok and res.exitflag == 1
                msgs.append(f"simplex (Dynare's, ported): {res.message} ({res.iterations} iterations, {res.func_count} evaluations)")
            elif step == 9:                       # CMA-ES (pydyn.cmaes, ported) on Octave's normal stream
                from .cmaes import cmaes_minimize
                rng_ = self._octave_stream(rng, 9)

                def cm(v):
                    nfev[0] += 1
                    return self.objective(v)[0]
                xs, fs, flag, info_ = cmaes_minimize(cm, x, np.column_stack([self.lb, self.ub]), opt, rng_,
                                                     silent=False)
                x = xs
                niter += info_["iterations"]
                ok = ok and flag > 0
                msgs.append(f"CMA-ES (Dynare's cmaes.m, ported): {info_['message']} ({info_['iterations']} iterations, "
                            f"{info_['funcCount']} evaluations)")
            elif step == 1:                       # fmincon of the optim package as Octave runs it (pydyn.fmincon, ported)
                from .fmincon import fmincon as _fmincon, dynare_fmincon_options
                fopt = dynare_fmincon_options(opt, bool(self.analytic_derivation), "mode_compute=1")

                def fm1(v):
                    nfev[0] += 1
                    return self.objective(v)[0]

                def gm1(v):
                    return self.objective_score(v)[3]
                # optim=('UseParallel', true): the finite-difference gradient's evaluations run in worker processes (there is
                # none to distribute with analytic_derivation, whose gradient is the analytic score)
                from .fmincon import FminconError
                with _ParallelGradient(self, use_parallel and not self.analytic_derivation, nfev) as pg:
                    try:
                        xs, fs, flag, out_ = _fmincon(fm1, x, self.lb, self.ub, fopt,
                                                      grad=gm1 if self.analytic_derivation else None, batch=pg.batch)
                    except FminconError as exc:
                        raise EstimationError(f"mode_compute=1: {exc}") from None
                x = xs
                niter += out_.niter
                ok = ok and flag > 0
                msgs.append(f"fmincon (optim package, Octave's sqp, ported): exit flag {flag:g} ({out_.niter} iterations, "
                            f"{out_.nobjf} evaluations)")
            elif step == 10:                      # simpsa (Dynare's simpsa.m, ported) on Octave's uniform stream
                from .simpsa import simpsa as _simpsa, simpsa_options
                rng_ = self._octave_stream(rng, 10)
                huge = float(o["huge_number"])
                lo_ = np.where(np.isinf(self.lb), -huge, self.lb)
                hi_ = np.where(np.isinf(self.ub), huge, self.ub)

                def sp(v):
                    nfev[0] += 1
                    return self.objective(v)[0]
                xs, fs, flag, info_ = _simpsa(sp, x, lo_, hi_, simpsa_options(opt), rng_,
                                              replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))
                x = np.asarray(xs, float)
                niter += info_["nITERATIONS"]
                ok = ok and flag > 0
                msgs.append(f"simpsa (Dynare's, ported): {info_['MESSAGE']} ({info_['nITERATIONS']} iterations, "
                            f"{info_['nFUN_EVALS']} evaluations)")
            elif step == 101:                     # solvopt (Dynare's solvopt.m, ported)
                from .solvopt import solvopt as _solvopt, SOLVEOPT_DEFAULTS
                so_ = dict(SOLVEOPT_DEFAULTS)
                for k_, v_ in opt.items():
                    if k_ in ("TolX", "TolFun", "MaxIter", "verbosity", "SpaceDilation", "LBGradientStep", "TolXConstraint"):
                        so_[k_] = v_ if isinstance(v_, (int, float)) else float(np.asarray(v_).ravel()[0])
                    else:
                        warnings.warn(f"solveopt: Unknown option ({k_})!")        # Dynare's own warning
                if self.model.options.get("silent_optimizer") or o.get("silent_optimizer"):
                    so_["verbosity"] = -1

                def sv(v):
                    nfev[0] += 1
                    if self.analytic_derivation:   # analytic_gradient_wrapper: [fval, grad]
                        fv, _, _, gr, _ = self.objective_score(v)
                        return fv, gr
                    return self.objective(v)[0]
                one_ = False
                if np.size(x) <= 1:
                    # solvopt.m prints "Argument X has to be a row or column vector of dimension > 1." and returns before its
                    # output f is set: the caller's assignment fails (a TaRB block of one parameter; a one-parameter problem)
                    if dynare_bug("solvopt-one-parameter", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                        raise EstimationError("'f' undefined near line 1, column 13")
                    one_ = True
                xs, fs, flag, nf_, ng_, k_it, msg_ = _solvopt(x, sv, bool(self.analytic_derivation), so_,
                                                              allow_one_parameter=one_)
                x = np.asarray(xs, float)
                niter += k_it
                ok = ok and flag > 0
                msgs.append(f"solvopt (Dynare's, ported): {msg_} ({k_it} iterations, {nf_ + ng_} evaluations)")
            elif callable(step):
                # dynare_minimize_objective.m, the ``otherwise`` branch: [x, fval, exitflag, output] = feval(minimizer, objective,
                # start). ``step(objective, x0)`` is a Python callable (or the interpreted user function the results layer
                # wraps); ``objective(x)`` returns ``(value, code, penalty)`` as :meth:`objective`; the result is
                # ``(x, fval, exitflag, output)`` with ``output`` a dict (``iterations``, ``funcCount``, ``message``)
                def counted_user(v):
                    nfev[0] += 1
                    return self.objective(v)
                xs, fs, flag, out_ = step(counted_user, np.array(x, float))
                x = np.asarray(xs, float).ravel()
                if x.size != self.n:
                    raise EstimationError(f"the user minimiser returned {x.size} parameters, the problem has {self.n}")
                niter += int((out_ or {}).get("iterations") or 0)
                ok = ok and bool(flag is None or flag > 0 or flag == 0)
                msgs.append(f"user minimiser: {(out_ or {}).get('message') or ''} (exit flag {flag})")
            elif isinstance(step, str):
                res = optimize.minimize(f, x, method=step, tol=tol, options={"maxiter": maxiter})
                if f(res.x) < fx:
                    x = np.array(res.x)
                ok = ok and bool(res.success)
                msgs.append(str(res.message))
            else:
                raise NotImplementedError(
                    f"mode_compute={step} is not implemented: use 2, 3, 4 (csminwel), 5 (newrat), 6 (gmhmaxlik), 7, 8, 9 (all "
                    "ported from Dynare/Octave), 1 (fmincon, ported), 10 (simpsa), 101 (solvopt), 0 with mode_file, or "
                    "method='scipy'")
            if compute_hessian and istep < len(steps) - 1 and step not in (6, "scipy") and not getattr(self, "_block", False):
                hh_cur = self._stage_hessian(x, step)
        if getattr(self, "_block", False):
            lp_mode = np.nan                        # a TaRB block: dynare_minimize_objective's fval is not used (no evaluation)
        else:
            with _persistent_state_kept(self.model):    # Dynare takes fval from the optimiser: no evaluation that moves state
                lp_mode = self.log_posterior(x)
        out = ModeResult(x=np.array(x), names=list(self.names), log_posterior=lp_mode,
                         success=ok, message="; ".join(msgs), nfev=nfev[0])
        if mc6 is not None:
            out.scale = mc6[1]
        if mc6 is not None and steps[-1] == 6:
            # dynare_estimation_1.m: optimiser 6 "always already computes covariance matrix": hh = inv (PostVariance)
            out.hessian = mc6[0]
            self._finish_hessian(out)
        elif loaded_hessian is not None:
            out.hessian = loaded_hessian
            self._finish_hessian(out)
        elif compute_hessian and steps[-1] == 5 and self._newrat_keeps_hessian():
            # dynare_estimation_1.m: newrat with Hessian=0 or 2 keeps the outer product of gradients of the optimiser
            from . import newrat as _newrat
            out.hessian = _newrat.newrat_hessian(self, self.last_newrat, -out.log_posterior)
            self._finish_hessian(out)
        elif compute_hessian:
            self.add_hessian(out)
        return out

    def _octave_stream(self, rng, mode_compute):
        """The Octave random stream the stochastic optimisers (``mode_compute`` 2 and 9) draw from: the run's (``rng``), else a
        fresh one with Dynare's default seed."""
        if rng is not None and hasattr(rng, "n"):
            return rng
        from .octave_rng import OctaveRandom
        return OctaveRandom(0)

    def add_hessian(self, mode: ModeResult, penalized=None):
        """Compute the Hessian, its inverse and the Laplace approximation at ``mode.x``.
        ``penalized`` (default: the ``use_penalized_objective_for_hessian`` option): where the
        objective is not defined use its value at the mode plus Dynare's penalty instead of
        infinity."""
        self._hessian_at(mode, penalized)
        return self._finish_hessian(mode)

    def _stage_hessian(self, x, step):
        """dynare_estimation_1.m: with cova_compute, the Hessian after EACH optimiser stage (``mode_compute`` and every
        ``additional_optimizer_steps`` entry, not ``mode_compute=6``, which returns its own), at the stage's end point.  It is
        the next stage's ``hh`` (``mode_compute=6`` starts from it); its evaluations of the objective also move state that one
        evaluation leaves for the next (lyapunov=fixed_point's warm start, discretionary_policy's).  Returns the Hessian."""
        with _persistent_state_kept(self.model):     # Dynare takes fval from the optimiser
            lp = self.log_posterior(x)
        tmp = ModeResult(x=np.array(x), names=list(self.names), log_posterior=lp, success=True, message="", nfev=0)
        if step == 5 and self._newrat_keeps_hessian():
            from . import newrat as _newrat
            return _newrat.newrat_hessian(self, self.last_newrat, -lp)
        return self._hessian_at(tmp).hessian

    def _newrat_keeps_hessian(self):
        """dynare_estimation_1.m: after mode_compute=5 with Hessian=0 or 2 and dsge_likelihood (no other objective function) the
        Hessian is the outer product of gradients; else hessian.m computes it."""
        from . import newrat as _newrat
        return not self.analytic_derivation and bool(getattr(self, "last_newrat", None)) \
            and self.last_newrat.get("newratflag", 1) != 1 and _newrat.has_contributions(self)

    def _hessian_at(self, mode: ModeResult, penalized=None):
        penalized = self.options["use_penalized_objective_for_hessian"] if penalized is None else penalized
        if self._groups.get("i") and dynare_bug("mode-hessian-init-states",
                                                 getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            # dynare_estimation_1.m reshapes the Hessian with nx leaving out the estimated initial states
            n = len(mode.x)
            raise EstimationError(f"reshape: can't reshape 1x{n * n} array to {n - len(self._groups['i'])}x"
                                  f"{n - len(self._groups['i'])} array")
        with np.errstate(invalid="ignore"):
            if self.analytic_derivation:
                # dynare_estimation_1.m: dsge_likelihood with analytic_Hessian = 'full' (pydyn.analytic_hessian: the second
                # derivatives of the solution and the second-derivative filters); where those are not available (a model the
                # port does not cover) the analytic score is differentiated numerically instead
                from . import analytic_hessian as _ah
                try:
                    mode.hessian = _ah.full_hessian(self, mode.x)
                except _ah.NotPorted as exc:
                    from . import options as _opt
                    _opt.warn_once(self.model, f"analytic_derivation: the analytic Hessian is not available ({exc}); "
                                   "the Hessian at the mode is the numerical derivative of the analytic score")
                    mode.hessian = self.analytic_hessian(mode.x)
            elif penalized:
                base = -mode.log_posterior

                def fun(x):
                    fval, code, pen = self.objective(x)
                    return base + pen if code else fval
                mode.hessian = hessian(fun, mode.x, self.options["gstep"])
            else:
                mode.hessian = self.hessian(mode.x)
        return mode

    #: what to do about a Hessian at the mode that is not positive definite (the warning and the samplers' error)
    NOT_PD_REMEDY = ("Try mode_compute=5 (or another optimiser, or other starting values in estimated_params_init). To sample "
                     "anyway, give the proposal covariance with the estimation option mcmc_jumping_covariance "
                     "(prior_variance, identity_matrix or a file; cov= from Python).")

    def _check_hessian(self, mode: ModeResult):
        """check_hessian_at_the_mode.m: ``chol(hh)``.  Where it fails the search has not found a maximum: a warning, and
        ``success=False``.  As Dynare, the run goes on."""
        hh = np.asarray(mode.hessian, float)
        try:
            if not np.isfinite(hh).all():
                raise np.linalg.LinAlgError
            np.linalg.cholesky(hh)
        except np.linalg.LinAlgError:
            text = ("the mode search has not succeeded: (minus) the Hessian at the mode is not positive definite, so the "
                    "standard deviations and the Laplace approximation are not valid")
            mode.success = False
            mode.message = "; ".join(m for m in (mode.message, text) if m)
            from .dynare_bugs import warn_outer           # said even where a caller silences warnings (pydyn.dynare)
            warn_outer(f"estimation: {text}. {self.NOT_PD_REMEDY}", UserWarning, stacklevel=3)

    def _finish_hessian(self, mode: ModeResult):
        self._check_hessian(mode)
        if np.isfinite(mode.hessian).all() and np.all(np.diag(mode.hessian) > 0):
            mode.inv_hessian = self.inverse_hessian(mode.hessian)
            if self.prior.is_bayesian:
                mode.laplace = self.laplace(mode.x, mode.inv_hessian)
        elif self.analytic_derivation and np.isfinite(mode.hessian).all():
            # dynare_estimation_1.m computes the inverse in complex arithmetic when a diagonal element is negative
            # (hsd = sqrt(diag(hh)) is then imaginary): kept apart, for oo_.posterior.optimization.Variance and the standard
            # deviations (some of them imaginary); the real inverse Hessian stays None (no sampler can use it)
            hh = np.asarray(mode.hessian, float)
            hsd = np.sqrt(np.diag(hh).astype(complex))
            S = np.outer(hsd, hsd.conj())
            with np.errstate(all="ignore"):
                invc = np.linalg.inv(hh / S) / S
            mode.inv_hessian_complex = invc
        else:
            # dynare_estimation_1.m computes invhess = inv(hh./(hsd*hsd'))./(hsd*hsd') whatever hh is: with a non-finite Hessian
            # (a step of hessian.m left the domain) Octave's inv gives NaN (or Inf for a singular matrix), which becomes
            # oo_.posterior.optimization.Variance and the standard deviations at the mode; kept apart, as above
            hh = np.asarray(mode.hessian, float)
            d = np.diag(hh)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if np.all(~(d < 0)):
                    hsd = np.sqrt(d)
                    S = np.outer(hsd, hsd)
                    try:
                        invc = (_rl.inv(hh / S) if _rl.exact() else np.linalg.inv(hh / S)) / S
                    except np.linalg.LinAlgError:
                        invc = np.full(hh.shape, np.inf)
                else:
                    hsd = np.sqrt(d.astype(complex))
                    S = np.outer(hsd, hsd.conj())
                    try:
                        invc = np.linalg.inv(hh / S) / S
                    except np.linalg.LinAlgError:
                        invc = np.full(hh.shape, np.inf)
            mode.inv_hessian_complex = invc
        return mode

    def dynare_names(self):
        """The names of get_the_name.m (and of older Dynare versions' mode files; ``bayestopt_.name`` is :attr:`names`): ``SE_<shock>``, ``SE_EOBS_<variable>``, ``CC_<a>_<b>``, ``CC_EOBS_<a>_<b>``
        and the parameter names."""
        m, out = self.model, []
        for name in self.names:
            if name.startswith("stderr "):
                v = name[7:]
                out.append(f"SE_{v}" if v in m.exo_names else f"SE_EOBS_{v}")
            elif name.startswith("corr "):
                a, b = [x.strip() for x in name[5:].split(",")]
                out.append(f"CC_{a}_{b}" if a in m.exo_names else f"CC_EOBS_{a}_{b}")
            elif name.startswith("skew "):
                out.append("SKEW_" + name[5:])
            else:
                out.append(name)
        return out

    def save_mode(self, path, mode: ModeResult):
        """Write a mode to an ``.npz`` file that ``mode(mode_compute=0, mode_file=path)`` reads back:
        arrays ``xparam1``, ``hh`` (Hessian of minus the log posterior; absent if not computed),
        ``fval`` (minus the log posterior) and ``parameter_names``: the names of Dynare's mode files."""
        data = {"xparam1": np.asarray(mode.x, float), "fval": -float(mode.log_posterior),
                "parameter_names": np.array(list(mode.names))}
        if mode.hessian is not None:
            data["hh"] = np.asarray(mode.hessian, float)
        np.savez(path, **data)

    def mode_file_start(self, path):
        """``xparam1`` as check_mode_file.m leaves it: the values of the mode file; when a mode is to be computed, a file for another
        list of parameters gives those it has."""
        return self.load_mode(path, partial=self.options["mode_compute"] not in (0, "0"))[0]

    def load_mode(self, path, partial=False):
        """(x, hh) from ``<path>.npz`` or ``<path>.mat`` (``xparam1``, ``hh``, ``parameter_names``), in the order of
        ``names``.  Each parameter is looked up by its name (``check_mode_file.m``).  ``partial`` (mode_compute>0): a file
        for another list of parameters gives the values of the parameters it has, the others keep their initial values
        (Dynare's error where it has none of them), and no Hessian."""
        found, x, hh, names = self._read_mode_file(path)
        if names is None:
            if x.size != self.n:
                raise EstimationError(f"mode_file {found}: {x.size} parameters in the file, {self.n} are estimated")
            return x, hh
        ids = self._match_mode_names(names)
        # the same parameters, in any order; with mode_compute=0, check_mode_file.m also drops those of the file that are
        # no longer estimated ("Fix mode_file (remove unused parameters)")
        if None not in ids and (x.size == self.n or x.size > self.n and self.options["mode_compute"] in (0, "0")):
            return x[ids], None if hh is None else hh[np.ix_(ids, ids)]
        if not partial:
            if x.size != self.n:
                raise EstimationError(f"mode_file {found}: {x.size} parameters in the file, {self.n} are estimated")
            raise EstimationError(f"mode_file {found}: the parameter names do not match the estimated parameters")
        if all(k is None for k in ids):
            raise EstimationError("Please remove the 'mode_file' option.")
        missing = [name for name, k in zip(self.names, ids) if k is None]
        if missing:
            warnings.warn(f"mode_file {found} was written for another list of parameters: {', '.join(missing)} not in it "
                          "(initial values used)", UserWarning, stacklevel=2)
        start = np.array(self.x0, float)
        for i, k in enumerate(ids):
            if k is not None:
                start[i] = x[k]
        return start, None

    def _match_mode_names(self, names):
        """The position of each estimated parameter in the file's ``parameter_names`` (None: absent): ``names``, get_the_name.m's
        (``SE_e_a``, ``CC_e_a_e_m``), or, for a standard deviation, the bare name of older mode files."""
        out = []
        for name, other in zip(self.names, self.dynare_names()):
            tries = (name, other) + ((name[7:].strip(),) if name.startswith("stderr ") else ())
            out.append(next((names.index(v) for v in tries if v in names), None))
        return out

    def _read_mode_file(self, path):
        base = self.model.json_dir.parents[2] if hasattr(self.model, "json_dir") else Path(".")
        cands = [Path(path)] + [Path(str(path) + ext) for ext in (".npz", ".mat")]
        cands += [base / c for c in cands if not c.is_absolute()]
        found = next((c for c in cands if c.is_file()), None)
        if found is None:
            raise EstimationError(f"mode_file {path}: no such .npz or .mat file")
        if found.suffix.lower() == ".npz":
            with np.load(found, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        else:
            from .mat73 import loadmat_any as loadmat
            data = loadmat(found, squeeze_me=True)
        if "xparam1" not in data:
            raise EstimationError(f"mode_file {found}: no xparam1 in the file")
        x = np.atleast_1d(np.asarray(data["xparam1"], float)).ravel()
        hh = np.atleast_2d(np.asarray(data["hh"], float)) if "hh" in data and np.size(data["hh"]) else None
        names = [str(v).strip() for v in np.atleast_1d(data["parameter_names"])] if "parameter_names" in data else None
        return found, x, hh, names

    # ------------------------------------------------------------------ Metropolis-Hastings
    def jscale(self, mh_jscale=None):
        """Scale of the jumping distribution for every parameter (``bayestopt_.jscale``)."""
        base = mh_jscale if mh_jscale is not None else self.options["mh_jscale"]
        if base is None:
            base = 2.38 / np.sqrt(self.n)
        js = self.jscale_individual.copy()
        js[np.isnan(js)] = base
        return js, float(base)

    @_sample_extras
    def sample(self, replic=None, nblocks=None, mode=None, cov=None, jscale=None, seed=0, x0=None,
               drop=None, init_scale_factor=None, innovations=None, uniforms=None, uniform_stream=False,
               init_innovations=None, jumping_covariance=None, tune_jscale=None, tune_guess=None,
               tune_options=None, load=None, save=None, recover=None, **sampler_kw) -> MCMCResult:
        """Random-walk Metropolis-Hastings sampler (Dynare's default posterior sampler).

        The proposal is Gaussian, ``last + N(0, J V J)`` with ``J = diag(jscale)`` and ``V`` the
        jumping covariance: ``cov`` if given, else what ``jumping_covariance`` (default: the
        ``mcmc_jumping_covariance`` option) selects: ``'hessian'`` (the inverse Hessian at the mode,
        ``mode.inv_hessian``), ``'prior_variance'``, ``'identity_matrix'``, a matrix, or a file
        holding one (see :func:`pydyn.posterior.jumping_covariance`). As in Dynare the chains are
        confined to the support of the priors (``prior_trunc`` applies) and, as Dynare 7.2's code does
        (its manual says otherwise), proposals outside the bounds of the ``estimated_params`` block are
        rejected too.

        Other samplers (``posterior_sampling_method``: ``'slice'``, ``'tailored_random_block_metropolis_hastings'``,
        ``'independent_metropolis_hastings'``, ``'hssmc'``, ``'dsmh'``), ``posterior_sampler_options`` (e.g. a Student
        proposal) and Dynare's own random numbers (``rng='octave'``) are handled by :func:`pydyn.samplers.sample`;
        its extra keywords (``rng``, ``random``, ``sampler_options``, ``method``, ...) are passed through.  For the slice
        sampler the starting points, ``cov`` and ``prior_trunc=0`` have their own rules: see that function.

        Starting points, as ``posterior_sampler_initialization.m``: a single chain starts at the
        mode; with several chains each starts from the first draw
        ``N(mode, (mh_init_scale_factor * mh_jscale)^2 V)`` that lies inside the bounds and has a
        finite posterior (after 100 failures the scale is cut by 10 percent per further failure, and
        the search is abandoned after 10 cuts). ``x0`` (chains x parameters) overrides the starting
        points.

        ``tune_jscale`` (default: the ``mh_tune_jscale`` option): target acceptance rate; the scale
        is then calibrated before sampling (:func:`pydyn.posterior.tune_jscale`, ``tune_guess`` and
        ``tune_options`` are passed on) and used for all parameters. The scale used is stored in
        the result (``jscale``).

        ``drop`` (``mh_drop``) is the share of every chain treated as burn-in by the statistics; all
        draws are returned. ``save``: file name; the chains are written with
        :func:`pydyn.posterior.save_chains`. ``load``: file written that way (or an ``MCMCResult``);
        the chains are continued from their last draws with the stored proposal (Dynare's
        ``load_mh_file``) and the result holds the old and the new draws. ``replic=0`` with ``load``
        just returns the stored chains.

        ``recover``: when a process of a parallel run dies (memory, usually), the call stops with
        :class:`pydyn.stopped_chains.ChainsStopped`; the draws made by then are in ``stopped_chains`` of this object and in the
        file that the message names. The same call with ``recover=`` one of the two goes on from there; the result is
        that of a run without the stop.

        ``parallel_workers`` (this call only; default: that of the object): processes for independent chains, 1 runs
        them one after the other. ``progress`` (default off): ``True`` prints a line per chain every 1,000 draws, an
        integer every that many draws (draws done, acceptance rate so far, log posterior of the current draw).

        Random numbers: ``seed`` seeds a numpy ``Generator``; every chain gets its own stream
        (a continued run derives new streams from the seed and the number of draws already made).
        ``innovations`` (chains, replic, n), ``uniforms`` (chains, replic) and ``init_innovations``
        (rows of standard normals for the starting points) replace them; with ``uniform_stream=True``
        the uniforms are consumed as Dynare consumes its stream (see :func:`metropolis_hastings`),
        which reproduces a Dynare chain draw for draw from the same random numbers.
        """
        from . import posterior as _post
        from . import samplers as _samplers
        from . import stopped_chains as _stopped
        o = self.options
        if not self.prior.is_bayesian:
            raise EstimationError("the sampler needs priors")
        if _samplers.dispatch(self, sampler_kw):  # other samplers, Student proposal, Dynare's random numbers
            unused = [name for name, given in (("uniform_stream", uniform_stream), ("tune_guess", tune_guess is not None),
                                               ("tune_options", tune_options is not None)) if given]
            if unused:
                warnings.warn(f"sample(): {', '.join(unused)} has no effect with this sampler or these options: it belongs to the "
                              "default random-walk sampler", UserWarning, stacklevel=3)
            return _samplers.sample(self, replic=replic, nblocks=nblocks, mode=mode, cov=cov, jscale=jscale, seed=seed,
                                    x0=x0, drop=drop, init_scale_factor=init_scale_factor,
                                    jumping_covariance=jumping_covariance, load=load, save=save, innovations=innovations,
                                    uniforms=uniforms, init_innovations=init_innovations, tune_jscale=tune_jscale,
                                    recover=recover, **sampler_kw)
        replic = int(o["mh_replic"] if replic is None else replic)
        drop = o["mh_drop"] if drop is None else drop
        previous = None
        if load is not None:
            previous = load if isinstance(load, MCMCResult) else _post.load_chains(load)
            if list(previous.names) != list(self.names):
                raise EstimationError("load: the stored chains are for other parameters")
            if previous.proposal_chol is None:
                raise EstimationError("load: the stored chains carry no proposal density")
            nblocks = previous.draws.shape[0]          # as Dynare: the previous number of chains is kept
            if replic == 0:
                return previous
        nblocks = int(o["mh_nblck"] if nblocks is None else nblocks)
        lb, ub = self.prior.bounds(o["prior_trunc"])              # set_mcmc_prior_bounds.m
        method = "random_walk_metropolis_hastings"
        stopped = None if recover is None else _stopped.read(recover, self.names, method, replic, nblocks, int(seed))

        def log_post(x):                          # Dynare evaluates the posterior with these bounds
            return self.log_posterior(x, bounds=(lb, ub))
        ss = np.random.SeedSequence(seed if previous is None else [int(seed), previous.draws.shape[1]])
        children = ss.spawn(nblocks + 2)
        rngs = [np.random.default_rng(c) for c in children[:nblocks]]
        rng_init, rng_tune = np.random.default_rng(children[nblocks]), np.random.default_rng(children[nblocks + 1])
        if stopped is not None:
            d, js, base = stopped.proposal_chol, stopped.jscale_vector, stopped.jscale
            starts, lp0 = stopped.starts, stopped.start_log_posterior
        elif previous is not None:
            d, js, base = previous.proposal_chol, np.asarray(previous.jscale_vector, float), previous.jscale
            starts, lp0 = previous.draws[:, -1, :].copy(), previous.log_posterior[:, -1].copy()
        else:
            xmode = np.asarray(mode.x if isinstance(mode, ModeResult) else (self.x0 if mode is None else mode), float)
            if cov is None:
                kind = o["mcmc_jumping_covariance"] if jumping_covariance is None else jumping_covariance
                inv_h = mode.inv_hessian if isinstance(mode, ModeResult) else None
                cov = _post.jumping_covariance(self, kind, inv_h)
            try:
                d = np.linalg.cholesky(np.asarray(cov, float)).T      # upper factor, d' d = cov
            except np.linalg.LinAlgError:
                raise EstimationError("chol: input matrix must be positive definite: the proposal covariance (by default the "
                                      "inverse of the Hessian at the mode) is not positive definite. "
                                      + self.NOT_PD_REMEDY) from None
            if np.any(xmode < lb) or np.any(xmode > ub):
                raise EstimationError("the mode is outside the prior bounds")
            target = o["mh_tune_jscale"] if tune_jscale is None else tune_jscale
            if target is not None and target is not False:
                if jscale is not None:
                    raise EstimationError("the mh_tune_jscale and mh_jscale options are incompatible")
                guess = o["mh_tune_guess"] if tune_guess is None else tune_guess
                tuned = _post.tune_jscale(self, xmode, np.asarray(cov, float), target=float(0.33 if target is True else target),
                                          guess=guess, rng=rng_tune, **(tune_options or {}))
                js, base = np.full(self.n, tuned), float(tuned)   # bayestopt_.jscale(:) = options_.mh_jscale
            else:
                js, base = self.jscale(jscale)
            starts, lp0 = np.empty((nblocks, self.n)), np.empty(nblocks)
            if x0 is not None:
                for j in range(nblocks):
                    starts[j] = np.asarray(x0, float).reshape(nblocks, self.n)[j]
                    lp0[j] = log_post(starts[j])
                    if not np.isfinite(lp0[j]):
                        raise EstimationError(f"chain {j}: the log posterior is not finite at the starting point")
            elif nblocks == 1:
                starts[0], lp0[0] = xmode, log_post(xmode)
                if not np.isfinite(lp0[0]):
                    raise EstimationError("the log posterior is not finite at the mode")
            else:
                factor = o["mh_init_scale_factor"] if init_scale_factor is None else init_scale_factor
                fixed = o["mh_init_scale"] if init_scale_factor is None else None     # deprecated option
                used = 0
                for j in range(nblocks):
                    validate, init_iter, trial = False, 0, 1
                    while not validate and trial <= 10:
                        if init_innovations is not None:
                            if used >= len(init_innovations):
                                raise EstimationError("init_innovations: not enough rows")
                            z = np.asarray(init_innovations, float)[used]
                            used += 1
                        else:
                            z = rng_init.standard_normal(self.n)
                        scale = fixed if fixed is not None else factor * base
                        cand = xmode + z @ (d * scale)
                        if np.all(cand >= lb) and np.all(cand <= ub):
                            lp = log_post(cand)
                            if np.isfinite(lp):
                                starts[j], lp0[j], validate = cand, lp, True
                        init_iter += 1
                        if not validate and init_iter > 100:
                            if fixed is not None:
                                fixed *= 0.9
                            else:
                                factor *= 0.9
                            trial += 1
                    if not validate:
                        raise EstimationError(f"chain {j}: no valid starting point found (reduce mh_init_scale_factor)")
        chol_prop = d * js[None, :]                               # d * diag(jscale)
        draws = np.empty((nblocks, replic, self.n))
        logpo = np.empty((nblocks, replic))
        acc = np.empty((nblocks, replic), bool)
        # each chain has its own random numbers (its own generator, or given), so the chains are independent: with
        # several of them they run in parallel processes, with the same draws as one after the other
        eps_all = [rngs[j].standard_normal((replic, self.n)) if innovations is None else np.asarray(innovations)[j]
                   for j in range(nblocks)]
        u_all = [rngs[j].random(replic) if uniforms is None else np.asarray(uniforms)[j] for j in range(nblocks)]
        # proposals are checked against the sampler's bounds, the kernel against the prior support: posterior_sampler_iteration.m
        mh_lb, mh_ub = self.mcmc_sampler_bounds()
        every = getattr(self, "_progress", None)
        jobs = [(log_post, starts[j], lp0[j], chol_prop, mh_lb, mh_ub, eps_all[j], u_all[j], uniform_stream,
                 None if every is None else (every, j), None if stopped is None else stopped.chains[j])
                for j in range(nblocks)]

        def make_stopped(chains):
            return _stopped.StoppedChains(list(self.names), method, replic, int(seed), starts, lp0, d, js, float(base), starts[0], chains)
        for j, res in enumerate(_stopped.run(self, lambda j, record: _mh_chain(jobs[j], record), nblocks, self._parallel_workers(nblocks, replic),
                                             make_stopped, save)):
            draws[j], logpo[j], acc[j] = res
        x_init = starts
        if previous is not None:
            draws = np.concatenate([previous.draws, draws], axis=1)
            logpo = np.concatenate([previous.log_posterior, logpo], axis=1)
            if previous.accepted is not None:
                acc = np.concatenate([previous.accepted, acc], axis=1)
            x_init = previous.x0
        out = MCMCResult(draws=draws, log_posterior=logpo, acceptance_rate=acc.mean(axis=1),
                         names=list(self.names), x0=x_init, drop=drop, accepted=acc, jscale=float(base),
                         jscale_vector=np.array(js, float), proposal_chol=np.array(d))
        if save is not None:
            _post.save_chains(save, out)
        return out

    def mcmc_sampler_bounds(self):
        """The bounds the MCMC samplers test proposals against (``sampler_options.bounds``). Dynare's manual says the
        ``estimated_params`` bounds act only during mode-finding, and dynare_estimation_1.m resets the bounds to the prior's
        support before the MCMC ("lb and ub must only be operational during mode-finding"), but the sampler keeps the copy
        check_posterior_sampler_options stored at initialisation (prior support intersected with the estimated_params bounds;
        Dynare bug ``mcmc-estimated-params-bounds``, found by JDyn's review, 8 Dec). pydyn uses the prior's support;
        ``replicate_dynare_bugs`` reproduces the intersected bounds. The warning fires only when the two differ."""
        plb, pub = self.prior.bounds(self.options["prior_trunc"])
        lb, ub = np.asarray(self.lb, float), np.asarray(self.ub, float)
        if np.array_equal(lb, plb) and np.array_equal(ub, pub):
            return lb, ub
        if dynare_bug("mcmc-estimated-params-bounds", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
            return lb, ub
        return np.asarray(plb, float), np.asarray(pub, float)

    # ------------------------------------------------------------------ posterior analysis (pydyn.posterior)
    def posterior_statistics(self, mc, **kw):
        """:func:`pydyn.posterior.posterior_statistics` with this estimation's priors and ``mh_conf_sig``."""
        from . import posterior as _post
        return _post.posterior_statistics(mc, self, **kw)

    def modified_harmonic_mean(self, mc, **kw):
        """Log marginal data density from the draws (:func:`pydyn.posterior.modified_harmonic_mean`)."""
        from . import posterior as _post
        return _post.modified_harmonic_mean(mc, **kw)

    def convergence_table(self, mc, **kw):
        """:func:`pydyn.posterior.convergence_table`: R-hat, effective sample size and inefficiency per parameter."""
        from . import posterior as _post
        return _post.convergence_table(mc, self, **kw)

    def convergence_diagnostics(self, mc, **kw):
        """:func:`pydyn.posterior.convergence_diagnostics` with the options of the ``estimation`` command."""
        from . import posterior as _post
        return _post.convergence_diagnostics(mc, self, **kw)

    def posterior_irf(self, mc=None, **kw):
        """Posterior impulse responses (:func:`pydyn.posterior.posterior_irf`)."""
        from . import posterior as _post
        return _post.posterior_irf(self, mc, **kw)

    def posterior_moments(self, mc=None, **kw):
        """Posterior distributions of theoretical moments (``moments_varendo``;
        :func:`pydyn.posterior_moments.posterior_theoretical_moments`)."""
        from . import posterior_moments as _pm
        return _pm.posterior_theoretical_moments(self, mc, **kw)

    def posterior_smoother(self, mc=None, **kw):
        """Posterior distributions of smoothed, updated and filtered variables
        (:func:`pydyn.posterior_moments.posterior_smoother_statistics`)."""
        from . import posterior_moments as _pm
        return _pm.posterior_smoother_statistics(self, mc, **kw)

    def mode_check(self, mode, **kw):
        """Data of the mode-check plots (:func:`pydyn.posterior.mode_check`)."""
        from . import posterior as _post
        return _post.mode_check(self, mode, **kw)

    # ------------------------------------------------------------------ smoother
    def smoother(self, theta):
        """Kalman smoother at ``theta`` for a stationary model (``lik_init=1``).

        Returns a dict: ``variables`` {name: smoothed series, steady state included; in logs under
        ``loglinear``}, ``shocks`` {name: smoothed innovations}, ``measurement_errors`` {observed
        variable: series}, ``updated`` {name: E[y_t | data up to t]}."""
        if self.options["lik_init"] != 1:
            raise NotImplementedError("the smoother is implemented for lik_init=1 only")
        if self.options["heteroskedastic_filter"]:
            raise NotImplementedError("Estimation.smoother ignores heteroskedastic_filter; use "
                                      "pydyn.smoother.smooth(model, estimation=est, theta=theta)")
        m = self.model
        ss = self.state_space(theta)
        G, Hs, Q = ss["G"], ss["Hfull"], ss["Q"]
        Y = self._observed(ss["constant"], ss["params"])
        P = kalman.lyapunov_solver(self.model, G, Hs, Q, self.options)
        res = kalman.kalman_smoother(Y, np.zeros(m.n_endo), P, G, Hs, Q, ss["H"], self._obs_decl,
                                     data_index=self._data_index)
        level = np.where(self._loggable, np.log(np.abs(ss["ys"]) + (ss["ys"] == 0)), ss["ys"]) \
            if self.options["loglinear"] else ss["ys"]
        return {"variables": {v: res["alpha"][i] + level[i] for i, v in enumerate(m.endo_names)},
                "updated": {v: res["a_upd"][i] + level[i] for i, v in enumerate(m.endo_names)},
                "shocks": {v: res["eps"][i] for i, v in enumerate(m.exo_names)},
                "measurement_errors": {v: res["eta"][i] for i, v in enumerate(self.varobs)},
                "steady_state": ss["ys"]}


def _consistent_covariances(C):
    """check_consistency_covariances.m: no off-diagonal entry exceeds the product of the standard deviations."""
    C = np.asarray(C, float)
    if C.size == 0:
        return True
    sd = np.sqrt(np.diag(C))
    bound = np.outer(sd, sd)
    low = np.tril(C, -1)
    return not (np.any(low > bound) or np.any(low < -bound))


def _ispd(A):
    """``ispd.m``: ``[~, info] = chol(A)`` succeeds (Octave mode: Octave's chol, dpotrf on the upper triangle; a
    correlation of exactly +-1 gives a singular matrix whose factorisation succeeds or not depending on the last bit)."""
    if A.size == 0:
        return True
    if _rl.exact():
        return _rl.chol(np.asarray(A, float))[1] == 0
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


class BlockEstimation(Estimation):
    """The problem a TaRB block hands to ``dynare_minimize_objective`` (``posterior_sampler_iteration.m``): the parameters of one
    block, the others held at the current draw (``TaRB_optimizer_wrapper``), searched inside the block's sampler bounds.
    It runs :meth:`Estimation.mode`, so every ``mode_compute`` pydyn implements works there as it does for the whole problem
    (csminwel, newrat, ``gmhmaxlik``, simplex, CMA-ES ...), with the options, bounds and random streams Dynare gives the block.

    ``fun(v)`` is the block's objective as :meth:`Estimation.objective` returns it (``(fval, code, penalty)``), ``start`` the block's
    current values, ``lb``/``ub`` the sampler bounds of the block.  As in Dynare, the prior information handed to the optimiser
    is that of the whole problem (``prior`` is the parent's: ``gmhmaxlik`` and ``newrat`` read ``bayestopt_.p2`` with
    its full length), and ``options_`` is the parent's.  No evaluation other than the optimiser's own is made, and no
    Hessian is computed (the sampler takes it at the block's mode with ``hessian.m``)."""

    _block = True
    _block_index = None       # positions of the block's parameters in the full vector (set by the TaRB driver)

    def __init__(self, parent, fun, start, lb, ub):             # noqa: D401 - deliberately not Estimation.__init__
        self.parent = parent
        self.model = parent.model
        self.options = parent.options
        self.prior = parent.prior
        self.n = int(np.size(start))
        self.x0 = np.array(start, float).reshape(-1)
        self.lb = np.array(lb, float).reshape(-1)
        self.ub = np.array(ub, float).reshape(-1)
        self.names = [f"parameter {i + 1}" for i in range(self.n)]
        self.analytic_derivation = False
        self._fun = fun
        self._dynare_start_check = {"code": 0, "x": self.x0}    # the sampler has evaluated the start: no check of ours

    @property
    def last_info(self):
        return self.parent.last_info

    @property
    def last_code(self):
        return self.parent.last_code

    @property
    def last_penalty(self):
        return self.parent.last_penalty

    def objective(self, theta, bounds=None):
        return self._fun(np.asarray(theta, float))

    def log_posterior(self, theta, bounds=None):
        fval = self._fun(np.asarray(theta, float))[0]
        return -fval if np.isfinite(fval) else -np.inf

    def jscale(self, mh_jscale=None):
        return self.parent.jscale(mh_jscale)
