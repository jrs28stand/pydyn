# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The time options of ``plot_shock_decomposition`` for ``pydyn.dynare()``: ``type`` (qoq, yoy, aoa), the realtime
decompositions, ``plot_init_date`` / ``plot_end_date`` and the annual squeeze of a quarterly decomposition
(``options_.plot_shock_decomp.q2a``: ``quarterly2annual.m`` and ``annualized_shock_decomposition.m``).

The computations follow Dynare's statement by statement.  Nothing here writes to ``oo_``: Dynare's annualised fields are
local to the plot and are lost when it returns.
"""
from __future__ import annotations

import warnings

import numpy as np

from .dates import Date
from .dynare_bugs import dynare_bug
from .matlab import Struct, StructArray, arrn, farr

__all__ = ["quarterly2annual", "annualize", "plot_data", "q2a_of", "Groups", "sum_groups"]


def _stop(msg):
    from .results import ResultsError
    return ResultsError(f"plot_shock_decomposition: {msg}")


class Groups:
    """The groups of a ``shock_groups`` block for a decomposition with ``nshocks`` shocks: ``labels``, ``members`` (names) and ``rows``
    (their places among the shocks, from 0) of each; ``left``: the names of the shocks in no group."""

    def __init__(self, name, labels, members, exo_names):
        self.name, self.labels, self.members, self.nshocks = name, list(labels), [list(m) for m in members], len(exo_names)
        self.rows = [[exo_names.index(s) for s in m] for m in self.members]
        used = {k for r in self.rows for k in r}
        self.left = [s for k, s in enumerate(exo_names) if k not in used]


def sum_groups(z, groups):
    """``make_the_groups`` of ``plot_shock_decomposition.m``: ``(zz, labels)``, the decomposition with one component per group, then what
    is left (the initial values and the shocks in no group) and the total; ``labels`` holds a name for what is left only if a
    shock outside the groups matters.  A shock listed twice counts in the first group."""
    z, n = z.copy(), groups.nshocks
    zz = np.zeros((z.shape[0], len(groups.rows) + 2, z.shape[2]))
    for i, rows in enumerate(groups.rows):
        for k in rows:
            zz[:, i, :] = zz[:, i, :] + z[:, k, :]
            z[:, k, :] = 0
    others = np.any(z[:, :n, :].sum(axis=1))
    zz[:, -2, :] = z[:, :n + 1, :].sum(axis=1)
    zz[:, -1, :] = z[:, n + 1, :]
    return zz, groups.labels + (["Others + Initial Values"] if others else [])


def _lagged(y, k):
    return np.concatenate([np.full(min(k, y.size), np.nan), y[:-k]])


def quarterly2annual(y, yss, gytrend0=0.0, type=1, islog=0, aux=None, replicate=False):
    """``quarterly2annual.m``: ``(ya, yass, gya, gyass)``, the annual level (deviation from the annual steady state) and
    growth rate of a quarterly series ``y`` with steady state ``yss``.  ``aux``: a dict with ``y``, ``yss``, ``islog``,
    ``GYTREND0`` and ``type``, the second series of the types 5 to 8."""
    y = np.asarray(y, float).ravel()
    yss = float(yss)
    G = float(gytrend0)
    if aux is not None:
        yaux, yauxss = np.asarray(aux["y"], float).ravel(), float(aux["yss"])
        Ga, typeaux = float(aux["GYTREND0"]), np.atleast_1d(np.asarray(aux["type"])).astype(int)
        if aux["islog"]:
            yaux = np.exp(yaux + yauxss)
            yauxss = np.exp(yauxss)
            yaux = yaux - yauxss
    elif type > 4:
        raise _stop("TYPE>4 requires auxiliary variable!")
    with np.errstate(all="ignore"):
        if islog == 2:
            y = np.cumsum(y)
            yss, islog = 0.0, 1
        if islog == 1:
            y = np.exp(y + yss)
            yss = np.exp(yss)
            y = y - yss
        e1, e2, e3 = np.exp(-G), np.exp(-G * 2), np.exp(-G * 3)
        if type in (1, 2):
            yass = yss * (e3 + e2 + e1 + 1)
            tmp = _lagged(y, 3) * e3 + _lagged(y, 2) * e2 + _lagged(y, 1) * e1 + y
            if type == 2:
                yass, tmp = yass / 4, tmp / 4
            ya = tmp[3::4]
        elif type == 3:
            yass = yss
            ya = y[3::4]
        elif type == 4:
            yass = yss * np.exp(-G * 3 / 2)
            s = y + yss
            tmp = _lagged(s, 3) * e3 * _lagged(s, 2) * e2 * _lagged(s, 1) * e1 * s
            if np.any(tmp < 0):
                if not dynare_bug("q2a-type-4-complex", replicate):
                    raise _stop("q2a type 4 (the geometric average over a year) needs a series that keeps its sign: with its steady "
                                "state added, this one changes sign within a year, and the fourth root is not a real number "
                                "(Dynare 7.2 goes on with complex numbers)")
                tmp = tmp.astype(complex)
            ya = (tmp ** (1 / 4) - yass)[3::4]
        elif type in (5, 6, 7):
            t = int(typeaux[0])
            yn = (y + yss) * (yaux + yauxss) - yss * yauxss
            yna, ynass = quarterly2annual(yn, yss * yauxss, G + Ga, t, 0, replicate=replicate)[:2]
            if type == 5:
                yra, yrass = quarterly2annual(yaux, yauxss, Ga, t, 0, replicate=replicate)[:2]
            elif type == 6:
                yra, yrass = quarterly2annual(yaux, yauxss, Ga, 2, 0, replicate=replicate)[:2]
            if type == 7:
                ya, yass = yna, ynass
                G = G + Ga
            else:
                yass = ynass / yrass
                ya = (yna + ynass) / (yra + yrass) - yass
        elif type == 8:
            if typeaux.size < 2:
                raise _stop("q2a type 8 (ratio) needs two types in aux.type (numerator and denominator)")
            yna, ynass = quarterly2annual(y, yss, G, int(typeaux[0]), 0, replicate=replicate)[:2]
            yda, ydass = quarterly2annual(yaux, yauxss, Ga, int(typeaux[1]), 0, replicate=replicate)[:2]
            yass = ynass / ydass
            ya = (yna + ynass) / (yda + ydass) - yass
            G = G - Ga
        else:
            raise _stop("Wrong type input")
        gyass = np.exp(4 * G) - 1
        gya = (ya + yass) / (_lagged(ya, 1) + yass) * np.exp(4 * G) - 1 - gyass
        if islog:
            ya = np.log(ya + yass)
            yass = np.log(yass)
            ya = ya - yass
    return ya, yass, gya, gyass


def _rows_sum(a):
    total = a[0].copy()
    for r in a[1:]:
        total = total + r
    return total


def _spread(x, cumfix):
    """The difference between the annual total (last row) and the sum of the annual contributions is shared among them."""
    with np.errstate(all="ignore"):
        res = x[-1] - _rows_sum(x[:-1])
        if cumfix == 0:
            x[:-1] = x[:-1] + res[None, :] * (np.abs(x[:-1]) / _rows_sum(np.abs(x[:-1]))[None, :])
        else:
            x[:-1] = x[:-1] + res[None, :] / (x.shape[0] - 1)
    return x


def annualize(z, t0, q, aux, ss):
    """``annualiz`` of ``annualized_shock_decomposition.m`` for one variable: ``z`` (components, quarters) and, for the
    types 5 to 8, ``aux`` with ``y`` of the same shape.  Returns the rows that ``q['plot']`` asks for (level, growth rate or
    both) and their steady states."""
    start = (t0 - 3 - 1) % 4                                          # min((t0-3):-4:1) - 1
    za, gza = [], []
    for k in range(z.shape[0]):
        a = None if aux is None else {**aux, "y": aux["y"][k, start:]}
        ya, yass, gya, gyass = quarterly2annual(z[k, start:], ss, q["GYTREND0"], q["type"], q["islog"], a,
                                                q.get("replicate", False))
        za.append(ya)
        gza.append(gya)
    za = _spread(np.array(za), q["cumfix"])
    gza = _spread(np.array(gza), q["cumfix"])
    # type 4 of a series that changes sign, as Dynare: complex numbers, of which the figures show the real parts
    za, gza, yass, gyass = np.real(za), np.real(gza), np.real(yass), np.real(gyass)
    if q["plot"] == 1:
        return gza[None], np.array([gyass])
    if q["plot"] == 2:
        return za[None], np.array([yass])
    return np.stack([za, gza]), np.array([yass, gyass])


# --------------------------------------------------------------------------------- options_.plot_shock_decomp.q2a
def q2a_of(run):
    """``options_.plot_shock_decomp.q2a`` as a list of dicts, or None when it is not a structure."""
    pd = run.options_.get("plot_shock_decomp")
    q = pd.get("q2a") if isinstance(pd, Struct) else None
    if isinstance(q, Struct):
        return [q] if list(q.keys()) else None
    if isinstance(q, StructArray) and q.fields:
        return list(q.elems)
    return None


def _empty(v):
    return isinstance(v, np.ndarray) and v.size == 0


def _entry(entries, name):
    """The entry of one variable, with plot_shock_decomposition.m's defaults."""
    hit = [e for e in entries if str(e.get("qname", "")) == name]
    if not hit:
        raise _stop(f"q2a has no entry with qname='{name}': Dynare stops when a plotted variable is missing from "
                    "options_.plot_shock_decomp.q2a (list only variables that have one)")
    if len(hit) > 1:
        raise _stop(f"q2a has several entries with qname='{name}'")
    e = hit[0]

    def num(key, default):
        v = e.get(key)
        return default if v is None or _empty(v) else float(np.asarray(farr(v)).ravel()[0])

    q = dict(type=int(num("type", 1)), islog=int(num("islog", 0)), GYTREND0=num("GYTREND0", 0.0), cumfix=num("cumfix", 1),
             plot=int(num("plot", 1)), aux=None, entry=e)
    aux = e.get("aux")
    if isinstance(aux, Struct):
        y = aux.get("y")
        if not isinstance(y, str):
            raise _stop("q2a.aux.y must be the name of a variable")
        missing = [k for k in ("type", "islog", "GYTREND0") if k not in aux]
        if missing:
            raise _stop(f"q2a.aux has no field {missing[0]}")
        q["aux"] = dict(name=y, type=np.asarray(farr(aux["type"]), float).ravel(),
                        islog=int(np.asarray(farr(aux["islog"])).ravel()[0]),
                        GYTREND0=float(np.asarray(farr(aux["GYTREND0"])).ravel()[0]))
    return q


def _names(q, name, replicate=False):
    """The labels of the rows (annual level, growth rate): annualized_shock_decomposition.m's naming."""
    e, mytype = q["entry"], q["type"]
    mytxt = gtxt = gtex = None
    if "name" in e:
        mytxt = str(e["name"])
        mytex = str(e["tex_name"]) if "tex_name" in e else mytxt
        if mytype == 2:
            gtxt, gtex = "PHI" + mytxt, "{\\pi(" + mytex + ")}"
        elif mytype:
            gtxt, gtex = "G" + mytxt, "{g(" + mytex + ")}"
        if "gname" in e:
            gtxt = str(e["gname"])
        if "tex_gname" in e:
            gtex = str(e["tex_gname"])
        mytype = 0
    level = mytxt if not mytype else f"{name}_A"
    if level is not None and gtxt is not None and gtex is not None:
        growth = gtxt if not mytype else gtxt + level
    else:                                                       # Dynare stops whatever q2a.plot asks for
        if dynare_bug("q2a-without-name-stops", replicate):
            raise _stop(f"'{'mytxt' if level is None else 'gtxt' if gtxt is None else 'gtex'}' undefined: Dynare 7.2 needs "
                        "options_.plot_shock_decomp.q2a.name (with type 0 also gname and tex_gname) and stops without it")
        # the labels of Dynare's naming: G (PHI for type 2) before the name of the annual variable
        level = f"{name}_A" if level is None else level
        growth = str(e["gname"]) if "gname" in e else ("PHI" if q["type"] == 2 else "G") + level
    return {1: [growth], 2: [level]}.get(q["plot"], [level, growth])


# --------------------------------------------------------------------------------- the data of the figures
class _Source:
    """The stored decompositions, as plot_shock_decomposition.m reads them."""

    def __init__(self, run, rows, init_cond, forecast_type, groups=None):
        self.run, self.rows, self.init_cond, self.ft, self.groups = run, rows, init_cond, forecast_type, groups
        self.labels = None                                # of the groups of the decomposition read first: the one of the figure

    def stored(self, realtime, vintage):
        oo = self.run.oo_
        if realtime == 0:
            if self.ft:
                z = oo["forecast_shock_decomposition"][self.ft]
            else:
                key = "initval_decomposition" if self.init_cond else "shock_decomposition"
                if key not in oo:
                    raise _stop(f"oo_.{key} is missing")
                z = oo[key]
        else:
            if not vintage and realtime == 2:
                field, key = "conditional_shock_decomposition", "pool"
                info = oo.get("shock_decomposition_info")
                if not isinstance(info, Struct) or "realtime_conditional_shock_decomposition" not in info:
                    raise _stop("realtime=2 needs shock_decomp.forecast: oo_.shock_decomposition_info has no "
                                "realtime_conditional_shock_decomposition (Dynare stops)")
            else:
                field = {1: "realtime_shock_decomposition", 2: "realtime_conditional_shock_decomposition",
                         3: "realtime_forecast_shock_decomposition"}.get(realtime)
                if field is None:
                    raise _stop(f"realtime={realtime} is not 0, 1, 2 or 3")
                key = f"time_{vintage}" if vintage else "pool"
            s = oo.get(field)
            if not isinstance(s, Struct) or key not in s:
                raise _stop(f"oo_.{field}.{key} does not exist (realtime_shock_decomposition has not stored it: see forecast "
                            "and save_realtime)")
            z = s[key]
        z = np.array(arrn(z), float)
        z = z[:, :, None] if z.ndim == 2 else z
        if self.groups:
            z, labels = sum_groups(z, self.groups)
            self.labels = self.labels or labels
        return z

    def quarterly(self, realtime, vintage, names, ss, diff, flip):
        """``plot_shock_decomposition(..., get_decomp_only)`` with type qoq: the rows ``names`` and their steady states."""
        z = self.stored(realtime, vintage)
        iv = [self.rows.index(v) for v in names]
        z, s = z[iv], ss[iv].copy()
        if diff:
            z = _diff(z)
            s = s * 0
        if flip:
            z, s = -z, -s
        return z, s


def _diff(z):
    z = z.copy()
    z[:, :, 1:] = z[:, :, 1:] - z[:, :, :-1]
    z[:, :, 0] = np.nan
    return z


def _put(pool, k, value):
    """``pool(:,:,k) = value`` (k from 1), the gap filled with zeros."""
    if pool is None:
        pool = np.zeros(value.shape + (0,))
    if pool.shape[:2] != value.shape:
        raise _stop("the annual decompositions have different sizes")
    if pool.shape[2] < k:
        pool = np.concatenate([pool, np.zeros(value.shape + (k - pool.shape[2],))], axis=2)
    pool[:, :, k - 1] = value
    return pool


def _realtime_annual(src, q, name, ss, realtime, vintage, t0, nobs, forecast, diff, flip):
    """The realtime part of ``annualized_shock_decomposition.m`` for one variable: the annual decompositions of every
    year-end vintage, then the one that ``realtime`` and ``vintage`` select."""
    if forecast % 4:
        raise _stop("q2a with a realtime decomposition needs shock_decomp.forecast to be a multiple of 4")
    nfrcst = forecast // 4
    asked = vintage
    if vintage and vintage not in range(t0, nobs + 1, 4):
        later = [t for t in range(t0, nobs + 1, 4) if t > vintage]
        if not later:
            raise _stop(f"vintage {vintage} lies after the last year-end vintage")
        vintage = later[0]
    aux = q["aux"]

    def decompose(v, width=None):
        z, _ = src.quarterly(1, v, [name], ss, diff, flip)
        a = None
        if aux is not None:
            y, yss = src.quarterly(1, v, [aux["name"]], ss, diff, flip)
            a = dict(aux, y=y[0], yss=yss[0])
        if width is not None and width > z.shape[2]:
            pad = np.full(z.shape[:2] + (width - z.shape[2],), np.nan)
            z = np.concatenate([z, pad], axis=2)
            if a is not None:
                a["y"] = np.concatenate([a["y"], pad[0]], axis=1)
        out, annual_ss[0] = annualize(z[0], t0, q, a, ss[src.rows.index(name)])
        return out, z.shape[2]

    annual_ss = [None]                  # the steady states of the last annualisation: those of the figure

    shock, fcast, cond = {}, {}, {}
    pool_s = pool_f = pool_c = None
    init = 1
    for i in range(t0, nobs + 1, 4):
        yr = i // 4
        z, width = decompose(i)
        if init == 1:
            pool_s = z.copy()
        else:
            pool_s = _put(pool_s, yr, z[:, :, z.shape[2] - 1 - nfrcst])
        shock[yr] = z
        if forecast:
            if i - 4 < asked < i:
                z, _ = decompose(asked, width)
                shock[yr] = z
            fcast[yr] = z[:, :, z.shape[2] - 1 - nfrcst:]
            pool_f = _put(pool_f, yr + 1, z[:, :, z.shape[2] - nfrcst])
            if init > nfrcst:
                def conditional(back, ahead):
                    y = yr - back
                    f = fcast[y][:, :, :ahead]
                    x = pool_s[:, :, y - 1:yr]
                    if x.shape != f.shape:
                        raise _stop("the annual realtime and forecast decompositions have different lengths")
                    c = x - f
                    c[:, -2, :] = c[:, -2, :] + f[:, -1, :]
                    c[:, -1, :] = x[:, -1, :]
                    cond[y] = c
                    return c
                c = conditional(nfrcst, nfrcst + 1)
                if i == nobs:
                    for back in range(nfrcst - 1, 0, -1):
                        pool_c = _put(pool_c, yr - back + 1, conditional(back, back + 1)[:, :, 1])
                pool_c = _put(pool_c, yr - nfrcst + 1, c[:, :, 1])
        init += 1
    store, pool = {1: (shock, pool_s), 2: (cond, pool_c), 3: (fcast, pool_f)}[realtime]
    if vintage:
        if vintage // 4 not in store:
            raise _stop(f"there is no annual decomposition of year {vintage // 4}")
        return store[vintage // 4], annual_ss[0]
    if pool is None:
        raise _stop("there is no annual rolling decomposition: too few year-end vintages")
    return pool, annual_ss[0]


def option_date(run, key):
    """The date in ``options_.<key>`` (dates or text), or None when it is empty."""
    v = run.options_.get(key) if "." not in key else run.options_[key.split(".")[0]].get(key.split(".")[1])
    if v is None or _empty(v) or getattr(v, "ndat", None) == 0 or (isinstance(v, str) and not v):
        return None
    if isinstance(v, Struct) and np.size(v.get("time")) == 0:            # dates() as default_option_values.m leaves it
        return None
    if isinstance(v, str):
        return Date.parse(v)
    if getattr(v, "ndat", None) == 1:
        return Date(v.freq, int(v.time[0]))
    raise _stop(f"options_.{key} must be one date")


def first_period(run, type_, periods):
    """``(date, known)``: the date of the first period of the decompositions, and whether it is one of the calendar.  It is
    options_.initial_date; else the date of the data (bug plot-decomposition-forgets-dates: Dynare forgets it and counts from 1Y, or
    1Q1 with a ``type``, as pydyn does for data without dates, for weekly and daily data, for a ``type`` with data that are not
    quarterly, and where plot_init_date and plot_end_date are written in these numbers)."""
    date = option_date(run, "initial_date")
    if date is not None:
        return date, True
    number, sample = Date.parse("1Q1" if type_ else "1Y"), getattr(run, "_sd_sample_date", None)
    if sample is None or sample.freq not in ((4,) if type_ else (1, 2, 4, 12)) or sample == number:
        return number, False

    def holds(first, d):
        if d.freq == 1 and first.freq != 1:                                  # the years of type=aoa
            return first.year <= d.year <= (first + (periods - 1)).year
        return d.freq == first.freq and 0 <= d.time - first.time < periods
    plot = [d for d in (option_date(run, "plot_shock_decomp." + k) for k in ("plot_init_date", "plot_end_date")) if d is not None]
    if plot and all(holds(number, d) for d in plot) and not all(holds(sample, d) for d in plot):
        return number, False
    if dynare_bug("plot-decomposition-forgets-dates", getattr(run.model, "_replicate_dynare_bugs", False), run.model):
        return number, False
    return sample, True


def plot_data(run, i_var, rows, ss, init_cond=False, forecast_type=None, crop=True, added=0, groups=None, shown=True):
    """What plot_shock_decomposition.m hands to graph_decomp for the variables ``i_var`` (1-based rows of the stored
    decompositions, named ``rows``, with steady states ``ss``): a dict with ``z`` (variables, components + 1, periods),
    ``ss``, ``names``, ``first`` (the first date), ``suffix`` (added to the figure name) and ``sample_end``: the last date of the
    sample when the last ``added`` periods come from forecast_periods (for type=aoa the last year whose fourth quarter is in it).
    ``groups`` (:class:`Groups`): the components are these; ``labels`` holds their names.  ``skip``: how many of the first periods
    are not shown, for each variable (type=aoa: a growth rate starts a year after a level).  ``shown``: False where nothing is drawn or
    written, so that only the checks matter."""
    opt = run.opt
    type_ = str(opt("plot_shock_decomp.type", "") or "")
    if type_ not in ("", "qoq", "yoy", "aoa"):
        raise _stop("Wrong type")
    realtime = int(run.opt("plot_shock_decomp.realtime", 0) or 0)
    vintage = int(run.opt("plot_shock_decomp.vintage", 0) or 0)
    diff, flip = run.opt_flag("plot_shock_decomp.diff"), run.opt_flag("plot_shock_decomp.flip")

    def date_option(key):
        return option_date(run, key)

    src = _Source(run, rows, init_cond, forecast_type, groups)
    names = [rows[j - 1] for j in i_var]
    z = src.stored(realtime, vintage)[[j - 1 for j in i_var]]
    s = ss[[j - 1 for j in i_var]].copy()
    first_date, known = first_period(run, type_, z.shape[2])
    initial = first_date
    sample_end = first_date + (z.shape[2] - added - 1) if added else None
    if sample_end is not None and type_ == "aoa" and sample_end.freq == 4:
        sample_end = Date(1, sample_end.year - (sample_end.subperiod != 4))
    suffix = ""
    forecast = int(run.opt("shock_decomp.forecast", 0) or 0)
    if realtime:
        nobs = int(np.asarray(farr(run.options_["nobs"])).ravel()[0])
        ahead = min(forecast, nobs - vintage) if vintage else forecast
        date = str(initial + (vintage - 1)) if vintage else None
        if realtime == 1:
            suffix = f" realtime (vintage {date})" if vintage else " realtime (rolling)"
        else:
            kind = "conditional forecast" if realtime == 2 else "forecast"
            if vintage:
                initial = initial + (vintage - 1)
                suffix = f" {ahead}-step ahead {kind} (given {initial})"
            else:
                suffix = f" 1-step ahead {kind} (rolling)"

    entries = q2a_of(run) if type_ == "aoa" else None
    replicate = getattr(getattr(run, "model", None), "_replicate_dynare_bugs", False)
    annual = None
    if entries is not None and realtime:
        if not known:
            raise _stop("q2a with a realtime decomposition needs options_.initial_date (Dynare stops with 'Invalid input' "
                        "when it is empty)")
        save = np.asarray(farr(run.options_["shock_decomp"]["save_realtime"]), int).ravel()
        q4 = [int(t) for t in save if (first_date + (int(t) - 1)).subperiod == 4]
        if not q4:
            raise _stop("the realtime decompositions are not stored in Q4! Please check your dates and settings.")
        out, labels, sss = [], [], []
        for name in names:
            q = dict(_entry(entries, name), replicate=replicate)
            x, xss = _realtime_annual(src, q, name, ss, realtime, vintage, min(q4), nobs, forecast, diff, flip)
            out.append(x)
            labels += _names(q, name, replicate)
            sss += list(xss)
        annual = out, labels, np.array(sss)

    if diff:
        z = _diff(z)
        s = s * 0
    init_date, end_date = date_option("plot_shock_decomp.plot_init_date"), date_option("plot_shock_decomp.plot_end_date")
    default_start = False                                             # type=aoa: Dynare's own first year
    if type_ == "yoy":
        z = z[:, :, :-3] + z[:, :, 1:-2] + z[:, :, 2:-1] + z[:, :, 3:]
        initial = initial + 3
        s = 4 * s
    elif type_ == "aoa":
        if initial.freq != 4:
            raise _stop("type=aoa needs quarterly dates")
        sub, year = initial.subperiod, initial.year
        t0 = 1 if sub == 1 else 4 - sub + 2
        first = year if sub == 1 else year + 1
        if realtime == 0:
            t0 += 3
            if init_date is None:
                init_date, default_start = initial + t0, True
        if entries is not None:
            if realtime == 0:
                out, labels, sss = [], [], []
                for k, name in enumerate(names):
                    q = dict(_entry(entries, name), replicate=replicate)
                    aux = q["aux"]
                    if aux is not None:
                        if dynare_bug("q2a-aux-without-realtime-stops", replicate):
                            raise _stop("Dynare 7.2 cannot use q2a.aux without realtime: it reads the auxiliary variable's "
                                        "decomposition wrongly and stops (plot_shock_decomposition.m)")
                        if aux["name"] not in rows:
                            raise _stop(f"q2a.aux.y: '{aux['name']}' is not a variable of the decomposition")
                        # its quarterly decomposition, as the realtime branch takes it (the sign of flip comes at the end)
                        y, yss = src.quarterly(0, 0, [aux["name"]], ss, diff, False)
                        aux = dict(aux, y=y[0], yss=yss[0])
                    a, b = annualize(z[k], t0, q, aux, s[k])
                    out.append(a)
                    labels += _names(q, name, replicate)
                    sss += list(b)
                annual = out, labels, np.array(sss)
            out, names, s = annual
            z = np.concatenate(out, axis=0)
            if diff and realtime:
                s = s * 0
            initial = Date(1, first if realtime < 2 or vintage == 0 else year)
        else:
            z = z[:, :, 4 - sub::4]
            initial = Date(1, year)
        init_date = None if init_date is None else Date(1, init_date.year)
        end_date = None if end_date is None else Date(1, end_date.year)
    if flip:
        z, s = -z, -s

    if not crop:                                                      # get_decomp_only
        return dict(z=z, ss=s, names=list(names), first=initial, suffix=suffix, sample_end=sample_end, labels=src.labels)
    a, b = 0, z.shape[2]
    start = initial
    skip = np.zeros(z.shape[0], int)
    if default_start and shown:
        # initial + t0 is the quarter after the first full year (t0 counts from 1), which is right for growth rates only
        dynare = init_date.time - initial.time
        has = ~np.isnan(z[:, -1, :])
        begin = np.minimum(np.where(has.any(axis=1), has.argmax(axis=1), dynare), dynare)
        if (begin < dynare).any() and not dynare_bug("aoa-decomposition-first-year-dropped", replicate):
            init_date, skip = initial + int(begin.min()), begin - begin.min()
    for d in (init_date, end_date):
        if d is not None and d.freq != initial.freq:
            raise _stop("plot_init_date / plot_end_date do not have the frequency of the decomposition's dates")

    def outside(key, date, note, stop):
        """A plot date outside the sample: Dynare stops inside the warning meant to report it."""
        if dynare_bug("plot-dates-outside-sample-stop", replicate):
            raise _stop(stop)
        warnings.warn(f"plot_shock_decomposition: {key} {date} is outside the plotted sample ({initial} to "
                      f"{initial + (z.shape[2] - 1)}): {note}", stacklevel=2)

    sprintf = "(Dynare 7.2 stops in its own warning: sprintf of a dates object)"
    nothing = False
    if init_date is not None:
        hit = init_date.time - initial.time
        if 0 <= hit < b:
            start, a = init_date, hit
        else:
            nothing = hit >= b
            outside("plot_init_date", init_date, "there is nothing to plot" if nothing else "the figures start at the first period",
                    f"plot_init_date {init_date} is not in the sample {sprintf}")
    if end_date is not None and not nothing:
        hit = end_date.time - initial.time
        if hit >= b:
            outside("plot_end_date", end_date, "the figures end at the last period",
                    f"plot_end_date {end_date} is after the last observation {sprintf}")
        elif hit < a:
            nothing = True
            outside("plot_end_date", end_date, "there is nothing to plot", "plot_end_date lies before the first plotted period")
        else:
            b = hit + 1
    if nothing:
        return None
    for name, k in zip(names, skip):
        if a + k >= b:
            warnings.warn(f"plot_shock_decomposition: {name} has no value in the plotted years ({start} to {initial + (b - 1)}): there is "
                          "nothing to plot", stacklevel=2)
    return dict(skip=skip, z=z[:, :, a:b], ss=s, names=list(names), first=start, suffix=suffix, sample_end=sample_end, labels=src.labels)
