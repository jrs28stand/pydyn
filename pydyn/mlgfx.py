# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""MATLAB graphics calls in .mod code (``figure``, ``subplot``, ``plot``, ``bar``, ``title``, ``legend``, ``hold``, ``set``,
``get``, ``print``, ``saveas``, ``close`` ...).

What the interpreter does with them
-----------------------------------
* It *records* every call in a table of figures and graphics objects (:class:`GState`), with the semantics of Octave 8.4's
  ``plot.m``/``__plt__.m``/``newplot.m``/``bar.m``/``legend.m`` ... (their sources are the specification: line-spec decoding, which
  call makes how many lines, ``hold`` and the replacement of the children of an axes, the colour order, the legend rules).
  Handles behave like Octave's: figures are the integers 1, 2, ...; every other object has a negative fractional handle.
* It *draws nothing* while the file runs.  matplotlib is imported, and figures are built from the record
  (:mod:`pydyn.mlgfx_render`), only when something needs them: ``print``/``saveas`` (an image is written) or
  ``Results.figures()`` (the matplotlib figures are handed to Python).  A .mod file that never writes or requests a figure never
  imports matplotlib.  Graphics never change numerical results or random-number streams.
* ``plot`` of a ``dseries`` follows Dynare's ``@dseries/plot.m`` (values, ``axis tight``, integer ticks labelled with dates, two
  series against each other).

What is answered, what is refused
---------------------------------
* ``xlim``/``ylim``/``axis`` with an output and ``get`` of properties answer where the value follows from the record the way
  Octave computes it (limits set by the code, or ``axis tight`` = the extent of the data; the data, colour, line style ... of
  objects; the strings of labels); where Octave's value comes from the toolkit's auto-scaling (``xlim`` after a plain ``plot``)
  the call is refused.
* A call that pydyn cannot render faithfully (``contour``, ``surf``, ``errorbar``, an unknown property, ``histogram``, a plot into
  an axes that already has a title or labels with ``hold off``, whose fate depends on Octave's ``reset``, ...) is recorded as
  *unrenderable* with the reason: the file keeps running (nothing is drawn unless asked), but ``print``/``saveas`` of a figure that
  contains it and ``figures()`` refuse with that reason, rather than drawing something else.
* Image output is sandboxed like ``save``: only inside the .mod file's folder (or a subfolder), never over a file pydyn did
  not write.  Without matplotlib installed, ``print``/``saveas`` are refused with a message saying so.
  ``savefig``/``hgsave`` (MATLAB/Octave figure files) and ``export_fig``/``exportgraphics`` are refused."""
from __future__ import annotations

import re

import numpy as np

from .matlab import (BUILTINS, Cell, Handle, MatlabError, Struct, Tainted, Unsupported, _SCAL, bi, ret)

#: Octave's default ``ColorOrder`` (the same seven colours as MATLAB's)
COLOR_ORDER = ((0.0, 0.447, 0.741), (0.85, 0.325, 0.098), (0.929, 0.694, 0.125), (0.494, 0.184, 0.556),
               (0.466, 0.674, 0.188), (0.301, 0.745, 0.933), (0.635, 0.078, 0.184))
_SHORT = {"k": (0.0, 0.0, 0.0), "r": (1.0, 0.0, 0.0), "g": (0.0, 1.0, 0.0), "b": (0.0, 0.0, 1.0), "y": (1.0, 1.0, 0.0),
          "m": (1.0, 0.0, 1.0), "c": (0.0, 1.0, 1.0), "w": (1.0, 1.0, 1.0)}
_LONGC = {"black": "k", "red": "r", "green": "g", "blue": "b", "yellow": "y", "magenta": "m", "cyan": "c", "white": "w"}
_DIGIT = {"0": "k", "1": "r", "2": "g", "3": "b", "4": "m", "5": "c", "6": "w"}


def _unr(rec, why):
    """Mark an object as impossible to render faithfully (the first reason is kept)."""
    rec.setdefault("unrenderable", why)


class GState:
    """Figures and graphics objects of one interpreter."""

    def __init__(self):
        self.figs = {}               # figure number -> {"axes": [handles], "cur": handle or None, "grid": {key: handle}, "p": {...}}
        self.objs = {}               # object handle -> (type, parent handle or figure number)
        self.rec = {}                # object handle -> its record (a dict: kind, data, properties)
        self.cur_fig = None
        self.k = 0
        self.root_unrenderable = None

    def new_obj(self, kind, parent, **rec):
        while True:
            self.k += 1
            h = -((self.k * 0.6180339887498949) % 1.0)
            if h != 0.0 and h not in self.objs:
                break
        self.objs[h] = (kind, parent)
        self.rec[h] = dict(rec, kind=kind, p={})
        return np.float64(h)

    def new_fig(self, n=None):
        if n is None:
            n = 1
            while n in self.figs:
                n += 1
        self.figs[n] = {"axes": [], "cur": None, "grid": {}, "p": {}, "suptitle": None, "kind": "figure"}
        self.cur_fig = n
        return n

    def fig(self):
        if self.cur_fig is None or self.cur_fig not in self.figs:
            self.new_fig()
        return self.figs[self.cur_fig]

    def axes(self):
        f = self.fig()
        if f["cur"] is None:
            f["cur"] = self.new_axes(self.cur_fig, None)
            f["axes"].append(f["cur"])
        return f["cur"]

    def new_axes(self, fig_n, cells):
        h = self.new_obj("axes", fig_n)
        r = self.rec[h]
        r.update(fig=fig_n, cells=cells, kids=[], title=None, xlabel=None, ylabel=None, zlabel=None, legend=None, xlim=None,
                 ylim=None, limmethod="padded", grid=False, minorgrid=False, box=True, nextplot="replace", cidx=0, xtick=None,
                 ytick=None, xticklabel=None, yticklabel=None, xdates=None, xscale="linear", yscale="linear", xdir="normal",
                 ydir="normal", visible=True, decorated=False, colororder=None, position=None)
        return h

    def kid_handles(self, ax):
        return list(self.rec[ax]["kids"])

    def delete(self, h):
        """Remove an object and everything below it."""
        r = self.rec.get(h)
        if r is None:
            return
        for k in list(r.get("kids", [])) + list(r.get("sub", [])):
            self.delete(k)
        for key in ("title", "xlabel", "ylabel", "zlabel", "legend"):
            if r.get(key) is not None:
                self.delete(r[key])
        self.objs.pop(h, None)
        self.rec.pop(h, None)


def _gs(I):
    """The graphics state; only the interpreter of ``pydyn.dynare()`` results mode (``graphics_enabled``) draws, any other (the .mod file's load
    time, where the results the figures show do not exist yet) refuses as before."""
    if not getattr(I, "graphics_enabled", False):
        raise Unsupported("plotting", "plot")
    return _peek(I)


def _peek(I):
    g = getattr(I, "_gstate", None)
    if g is None:
        g = I._gstate = GState()
    return g


def _is_handle(g, v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return x == 0.0 or (x in g.figs) or (x in g.objs)


def _scalar(v, who=None):
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.reshape(-1)[0]
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, np.floating, np.integer)):
        return float(v)
    return None


def _check_args(a, who):
    for x in a:
        if isinstance(x, Tainted):
            raise Unsupported(f"{who}: an argument that pydyn could not compute", "plot")


def _no_output(nout, who):
    if nout > 0:
        raise Unsupported(f"{who}: with an output this returns values that depend on the graphics toolkit", "plot")


def _is_num(x):
    return isinstance(x, (np.ndarray,) + _SCAL) and not (isinstance(x, np.ndarray) and x.dtype.kind in "USO")


def _arr(x, who):
    """A numeric argument as a float 2-D array (MATLAB's matrix); complex data is refused."""
    a = np.asarray(x)
    if a.dtype.kind == "c":
        raise Unsupported(f"{who}: complex data", "plot")
    a = np.asarray(a, float)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim > 2:
        raise MatlabError(f"{who}: plot arrays must have less than 2 dimensions")
    return a


def _isvec(a):
    return a.ndim == 2 and a.size > 1 and (a.shape[0] == 1 or a.shape[1] == 1)


def _warn(I, msg):
    s = getattr(I, "session", None)
    if s is not None and hasattr(s, "warnings"):
        s.warnings.append(msg)


# ------------------------------------------------------------------------------------------------ colours and line specs
def color_value(v):
    """The RGB triple of a MATLAB colour (``'r'``, ``'red'``, ``[r g b]``), or None."""
    if isinstance(v, str):
        s = v.strip().lower()
        s = _LONGC.get(s, s)
        if s in _SHORT:
            return _SHORT[s]
        return None
    if _is_num(v):
        a = np.asarray(v, float).ravel()
        if a.size == 3 and np.all((a >= 0) & (a <= 1)):
            return tuple(float(t) for t in a)
    return None


def decode_linespec(opt):
    """Octave's ``__pltopt__.m`` ``decode_linespec``: (options, valid)."""
    o = {"key": "", "color": None, "linestyle": None, "marker": None}
    have_ls = have_mk = False
    s = opt
    while s:
        t = s[0]
        n = 1
        if s.startswith("--") or s.startswith("-."):
            o["linestyle"] = s[:2]
            have_ls = True
            n = 2
        elif t in "-:":
            have_ls = True
            o["linestyle"] = t
        elif t in "+o*.x|_sd^v><ph":
            have_mk = True
            if t in "sdhp":
                for full in ("square", "diamond", "hexagram", "pentagram"):
                    if t == full[0] and s.startswith(full):
                        n = len(full)
                        break
            o["marker"] = t
        elif t == "k" or t == "0":
            o["color"] = _SHORT["k"]
        elif t in "r1":
            n = 3 if s.startswith("red") else 1
            o["color"] = _SHORT["r"]
        elif t in "g2":
            n = 5 if s.startswith("green") else 1
            o["color"] = _SHORT["g"]
        elif t in "b3":
            if s.startswith("black"):
                o["color"], n = _SHORT["k"], 5
            elif s.startswith("blue"):
                o["color"], n = _SHORT["b"], 4
            else:
                o["color"] = _SHORT["b"]
        elif t == "y":
            n = 6 if s.startswith("yellow") else 1
            o["color"] = _SHORT["y"]
        elif t in "m4":
            n = 7 if s.startswith("magenta") else 1
            o["color"] = _SHORT["m"]
        elif t in "c5":
            n = 4 if s.startswith("cyan") else 1
            o["color"] = _SHORT["c"]
        elif t in "w6":
            n = 5 if s.startswith("white") else 1
            o["color"] = _SHORT["w"]
        elif t.isspace():
            pass
        elif t == ";":
            j = s[1:].find(";")
            if j >= 0:
                o["key"] = s[1:j + 1]
                n = j + 2
            else:
                return o, False
        else:
            return o, False
        s = s[n:]
    if not have_ls and have_mk:
        o["linestyle"] = "none"
    if have_ls and not have_mk:
        o["marker"] = "none"
    return o, True


#: per kind of object: the properties pydyn records *and* renders, and those without any visible effect (stored only); every other
#: property marks the object unrenderable
_RENDERED = {
    "line": {"color", "linestyle", "linewidth", "marker", "markersize", "markerfacecolor", "markeredgecolor", "displayname", "visible",
             "xdata", "ydata"},
    "patch": {"facecolor", "edgecolor", "linewidth", "facealpha", "displayname", "visible"},
    "text": {"string", "fontsize", "fontweight", "fontname", "fontangle", "color", "rotation", "horizontalalignment",
             "verticalalignment", "interpreter", "visible", "position"},
    "axes": {"fontsize", "fontweight", "fontname", "box", "xgrid", "ygrid", "xminorgrid", "yminorgrid", "xscale", "yscale", "xdir", "ydir",
             "nextplot", "position", "colororder", "xtick", "ytick", "xticklabel", "yticklabel", "xlim", "ylim", "xlimmode", "ylimmode",
             "tickdir", "xlimitmethod", "ylimitmethod", "xlabel", "ylabel", "title", "units"},
    "figure": {"name", "position", "units", "color"},
    "legend": {"location", "box", "visible", "orientation", "fontsize", "string"},
}
_RENDERED["hggroup"] = _RENDERED["patch"] | {"color", "linestyle", "marker", "markersize", "markerfacecolor", "markeredgecolor", "xdata", "ydata"}
_RENDERED["scatter"] = _RENDERED["hggroup"]
_HARMLESS = {"tag", "userdata", "numbertitle", "menubar", "toolbar", "windowstyle", "resize", "renderer"}
_KNOWN = {k: v | _HARMLESS for k, v in _RENDERED.items()}
_KNOWN["figure"] = _RENDERED["figure"] | _HARMLESS | {"visible"}
_KNOWN["axes"] = _RENDERED["axes"] | _HARMLESS | {"visible"}


def _onoff(v, who):
    if isinstance(v, str) and v.lower() in ("on", "off"):
        return v.lower() == "on"
    raise MatlabError(f"set: invalid value for {who} property (must be 'on' or 'off')")


def _apply_prop(g, h, rec, name, value):
    """``set(h, name, value)`` on a record; what pydyn does not model marks the object unrenderable."""
    key = name.lower() if isinstance(name, str) else None
    if key is None:
        raise MatlabError("set: invalid parameter/value pair arguments")
    kind = "legend" if rec.get("is_legend") else rec["kind"]
    known = _KNOWN.get(kind, set())
    if key not in known:
        _unr(rec, f"the property {name!r} of a {kind} object (pydyn does not model it)")
        return
    if kind == "hggroup" and rec.get("group_kind") in ("bar", "area") and key in ("color", "linestyle", "marker", "markersize",
                                                                                "markerfacecolor", "markeredgecolor", "xdata", "ydata"):
        _unr(rec, f"the property {name!r} of a {rec.get('group_kind')} object (pydyn does not model it)")
        return
    if kind in ("hggroup", "scatter") and rec.get("group_kind") == "scatter" and key not in ("displayname", "tag", "userdata", "visible", "color"):
        _unr(rec, f"the property {name!r} of a scatter object (pydyn does not model it)")
        return
    if kind == "text" and key == "position":
        a = np.asarray(value, float).ravel() if _is_num(value) else None
        if a is None or a.size < 2 or rec.get("role") != "text":
            _unr(rec, "set of the position of a title or label")
            return
        rec["pos"] = (float(a[0]), float(a[1]))
        return
    if kind == "axes" and key in ("xlimitmethod", "ylimitmethod"):
        if not isinstance(value, str) or value.lower() not in ("tight", "padded"):
            _unr(rec, f"{name} {value!r}")
        else:
            rec["limmethod"] = value.lower()
        return
    if kind == "axes" and key in ("visible",) and str(value).lower() != "on":
        _unr(rec, "an invisible axes")
        return
    if kind == "axes" and key == "units":
        rec["p"]["units"] = value
        return
    if kind == "figure" and key == "visible":
        return
    if kind == "legend" and key == "string":
        labs = [str(x) for x in value.items] if isinstance(value, Cell) else [value] if isinstance(value, str) else None
        if labs is None:
            raise MatlabError("set: invalid value for legend string")
        rec["labels"] = labs[:len(rec["peers"])]
        rec["peers"] = rec["peers"][:len(labs)]
        return
    if kind == "axes":
        if key in ("xlim", "ylim"):
            a = np.asarray(value, float).ravel() if _is_num(value) else None
            if a is None or a.size != 2:
                raise MatlabError(f"set: invalid value for {name} property")
            rec[key] = (float(a[0]), float(a[1]))
            rec["decorated"] = True
            return
        if key in ("xlimmode", "ylimmode"):
            if not isinstance(value, str) or value.lower() not in ("auto", "manual"):
                raise MatlabError("set: invalid value for mode property")
            if value.lower() == "auto":
                rec[key[:4]] = None
            elif rec[key[:4]] is None:
                rec[key[:4]] = ("unknown",)
            return
        if key == "box":
            rec["box"] = _onoff(value, "box")
            return
        if key in ("xgrid", "ygrid"):
            rec["grid"] = _onoff(value, key)
            rec["decorated"] = True
            return
        if key in ("xminorgrid", "yminorgrid"):
            rec["minorgrid"] = _onoff(value, key)
            return
        if key in ("xscale", "yscale"):
            if not isinstance(value, str) or value.lower() not in ("linear", "log"):
                raise MatlabError("set: invalid value for scale property")
            rec[key] = value.lower()
            return
        if key in ("xdir", "ydir"):
            if not isinstance(value, str) or value.lower() not in ("normal", "reverse"):
                raise MatlabError("set: invalid value for dir property")
            rec[key] = value.lower()
            return
        if key == "nextplot":
            if not isinstance(value, str) or value.lower() not in ("add", "replace", "replacechildren"):
                raise MatlabError("set: invalid value for nextplot")
            if value.lower() == "replacechildren":
                _unr(rec, "NextPlot replacechildren")
            rec["nextplot"] = "add" if value.lower() == "add" else "replace"
            return
        if key in ("xtick", "ytick"):
            if not _is_num(value):
                raise MatlabError("set: invalid value for tick property")
            rec[key] = np.asarray(value, float).ravel()
            rec["decorated"] = True
            return
        if key in ("xticklabel", "yticklabel"):
            if isinstance(value, Cell):
                labs = [str(x) for x in value.items]
            elif isinstance(value, str):
                labs = [value]
            else:
                raise Unsupported(f"set {name} with a non-text value", "plot")
            rec[key] = labs
            rec["decorated"] = True
            return
        if key == "colororder":
            a = np.asarray(value, float) if _is_num(value) else None
            if a is None or a.ndim != 2 or a.shape[1] != 3:
                raise MatlabError("set: invalid value for colororder")
            rec["colororder"] = [tuple(r) for r in a]
            return
        if key == "position":
            a = np.asarray(value, float).ravel() if _is_num(value) else None
            if a is None or a.size != 4:
                raise MatlabError("set: invalid value for position")
            if str(rec["p"].get("units", "normalized")).lower() != "normalized":
                _unr(rec, "axes Position in units other than normalized")
            rec["position"] = tuple(a)
            return
        if key in ("xlabel", "ylabel", "title"):
            _unr(rec, f"set of the {key} handle of an axes")
            return
    if kind == "figure" and key == "position":
        a = np.asarray(value, float).ravel() if _is_num(value) else None
        if a is None or a.size != 4:
            raise MatlabError("set: invalid value for position")
    if kind in ("line", "hggroup", "patch", "scatter") and key in ("xdata", "ydata"):
        a = np.asarray(value, float) if _is_num(value) else None
        if a is None:
            raise MatlabError(f"set: invalid value for {name}")
        rec["p"][key] = a
        if rec.get("kind") == "line":
            rec["x" if key == "xdata" else "y"] = a.ravel()
        else:
            _unr(rec, f"set {name} of a {kind} object")
        return
    if key in ("color", "markerfacecolor", "markeredgecolor", "facecolor", "edgecolor", "backgroundcolor", "textcolor", "xcolor", "ycolor"):
        if not (isinstance(value, str) and value.lower() in ("none", "auto", "flat", "interp")) and color_value(value) is None:
            raise MatlabError(f"set: invalid value for {name} property")
        if kind == "axes" and key in ("xcolor", "ycolor", "color"):
            _unr(rec, f"axes {name}")
    if key == "linewidth" and not (_is_num(value) and np.size(value) == 1):
        raise MatlabError("set: linewidth must be a scalar")
    if key == "linestyle" and (not isinstance(value, str) or value not in ("-", "--", ":", "-.", "none")):
        raise MatlabError("set: invalid value for linestyle property")
    if key == "marker" and (not isinstance(value, str) or value not in ("+", "o", "*", ".", "x", "s", "square", "d", "diamond", "^", "v", ">",
                                                                       "<", "p", "pentagram", "h", "hexagram", "none")):
        raise MatlabError("set: invalid value for marker property")
    if key in ("userdata", "tag") and not isinstance(value, str):
        if key == "tag":
            raise MatlabError("set: tag must be a string")
    rec["p"][key] = value
    if kind == "legend" and key in ("location", "box", "visible", "orientation", "fontsize"):
        if key == "location":
            rec["location"] = str(value).lower()
        elif key in ("box", "visible"):
            rec[key] = _onoff(value, key)
        elif key == "orientation":
            rec["orientation"] = str(value).lower()
        else:
            rec["fontsize"] = float(np.asarray(value).ravel()[0])
        return
    if kind == "text" and key == "string":
        rec["string"] = _text_value(value)


def _text_value(v):
    if isinstance(v, str):
        return v
    if isinstance(v, Cell):
        return "\n".join(str(x) for x in v.items)
    if _is_num(v):
        return None
    return None


def _apply_props(g, h, rec, pairs):
    for i in range(0, len(pairs), 2):
        _apply_prop(g, h, rec, pairs[i], pairs[i + 1])


def _pairs(args, who):
    if len(args) % 2:
        raise MatlabError(f"{who}: invalid parameter/value pair arguments")
    for k in range(0, len(args), 2):
        if not isinstance(args[k], str):
            raise MatlabError(f"{who}: invalid parameter/value pair arguments")
    return list(args)


# ------------------------------------------------------------------------------------------------ figures
@bi("figure")
def _figure(I, a, nout):
    g = _gs(I)
    _check_args(a, "figure")
    n = None
    props = a
    if a and not isinstance(a[0], str):
        h = _scalar(a[0], "figure")
        if h is None:
            raise MatlabError("figure: N must be a scalar figure handle or integer")
        if h in g.figs:
            n = int(h)
        elif h >= 1 and h == int(h) and h not in g.objs:
            n = int(h)
        else:
            raise MatlabError("figure: N must be figure handle or integer >= 1")
        props = a[1:]
    props = _pairs(props, "figure")
    if n is not None and n in g.figs:
        g.cur_fig = n
    else:
        n = g.new_fig(n)
    f = g.figs[n]
    for k in range(0, len(props), 2):
        _apply_prop(g, n, f, props[k], props[k + 1])
    return [np.float64(n)] if nout > 0 else []


@bi("gcf")
def _gcf(I, a, nout):
    g = _gs(I)
    g.fig()
    return [np.float64(g.cur_fig)]


@bi("gca")
def _gca(I, a, nout):
    return [_gs(I).axes()]


def _cells_of(m, n, p, who):
    """The rectangle (row0, col0, row1, col1) of the cells ``p`` (scalar or vector of cell numbers) of an m-by-n grid."""
    idx = np.asarray(p, float).ravel()
    if idx.size == 0 or np.any(idx != np.floor(idx)) or np.any(idx < 1) or np.any(idx > m * n):
        raise MatlabError(f"{who}: INDEX must be in the range [1, ROWS*COLS]")
    r = (idx.astype(int) - 1) // n
    c = (idx.astype(int) - 1) % n
    return (int(r.min()), int(c.min()), int(r.max()), int(c.max()))


@bi("subplot")
def _subplot(I, a, nout):
    g = _gs(I)
    _check_args(a, "subplot")
    if len(a) == 1:
        h = _scalar(a[0], "subplot")
        if h is not None and h in g.objs and g.objs[h][0] == "axes" and not g.rec[h].get("is_legend"):
            f = g.figs[g.rec[h]["fig"]]
            g.cur_fig = g.rec[h]["fig"]
            f["cur"] = np.float64(h)
            return [np.float64(h)] if nout > 0 else []
        if h is None or h != int(h) or not 111 <= h <= 999:
            raise MatlabError("subplot: INDEX must be a three-digit integer")
        m, n, p = int(h) // 100, (int(h) // 10) % 10, int(h) % 10
    elif len(a) == 3:
        if not all(_is_num(x) for x in a):
            raise MatlabError("subplot: ROWS, COLS, and INDEX must be numeric")
        m, n = _scalar(a[0]), _scalar(a[1])
        if m is None or n is None or m != int(m) or n != int(n) or m < 1 or n < 1:
            raise MatlabError("subplot: ROWS and COLS must be positive integers")
        m, n, p = int(m), int(n), a[2]
    else:
        raise Unsupported("subplot with property arguments", "plot")
    f = g.fig()
    cells = _cells_of(m, n, p, "subplot")
    key = (m, n) + cells
    if key not in f["grid"]:
        h = g.new_axes(g.cur_fig, key)
        f["grid"][key] = h
        f["axes"].append(h)
    f["cur"] = f["grid"][key]
    return [f["cur"]] if nout > 0 else []


@bi("axes")
def _axes_fn(I, a, nout):
    g = _gs(I)
    _check_args(a, "axes")
    if len(a) == 1:
        h = _scalar(a[0], "axes")
        if h is not None and h in g.objs and g.objs[h][0] == "axes" and not g.rec[h].get("is_legend"):
            g.cur_fig = g.rec[h]["fig"]
            g.figs[g.cur_fig]["cur"] = np.float64(h)
            return [np.float64(h)] if nout > 0 else []
        raise MatlabError("axes: invalid axes handle")
    raise Unsupported("axes with properties or without a handle (axes at an explicit position)", "plot")


@bi("close")
def _close(I, a, nout):
    g = _gs(I)
    if not a:
        if g.cur_fig is not None and g.cur_fig in g.figs:
            _drop(g, g.cur_fig)
        return []
    if len(a) == 1 and isinstance(a[0], str):
        w = a[0].lower()
        if w in ("all", "hidden"):
            for n in list(g.figs):
                _drop(g, n)
            return []
        raise MatlabError(f"close: unrecognized string argument {a[0]!r}")
    if len(a) == 2 and isinstance(a[0], str) and a[0].lower() == "all" and isinstance(a[1], str) and a[1].lower() == "hidden":
        for n in list(g.figs):
            _drop(g, n)
        return []
    for x in a:
        if isinstance(x, str):
            if x.lower() == "force":
                continue
            raise MatlabError("close: invalid argument")
        arr = np.asarray(x, float).ravel() if isinstance(x, (np.ndarray,) + _SCAL) else None
        if arr is None:
            raise MatlabError("close: invalid argument")
        for h in arr:
            if h in g.figs:
                _drop(g, int(h))
            elif not _is_handle(g, h):
                raise MatlabError("close: invalid figure handle")
    return []


def _drop(g, n):
    f = g.figs.pop(n, None)
    if f is not None:
        for h in list(f["axes"]):
            g.delete(h)
        for h in list(g.objs):               # anything left below this figure
            if h in g.objs and _owner_fig(g, h) == n:
                g.delete(h)
    if g.cur_fig == n:
        g.cur_fig = max(g.figs) if g.figs else None


def _owner_fig(g, h):
    seen = 0
    while h in g.objs and seen < 10:
        h = g.objs[h][1]
        seen += 1
    return h


def _clear_axes(g, ax, children_only):
    """``cla`` (children only: title, labels, limits stay) or ``cla reset`` / Octave's ``reset(ax)`` (everything but the position)."""
    r = g.rec[ax]
    for k in list(r["kids"]):
        g.delete(k)
    r["kids"] = []
    r["cidx"] = 0
    if r["legend"] is not None:
        g.delete(r["legend"])
        r["legend"] = None
    if not children_only:
        for k in ("title", "xlabel", "ylabel", "zlabel"):
            if r[k] is not None:
                g.delete(r[k])
            r[k] = None
        r.update(xlim=None, ylim=None, limmethod="padded", grid=False, minorgrid=False, box=True, nextplot="replace", xtick=None,
                 ytick=None, xticklabel=None, yticklabel=None, xdates=None, xscale="linear", yscale="linear", xdir="normal",
                 ydir="normal", decorated=False, colororder=None)
        r["p"] = {}
        r.pop("unrenderable", None) if False else None


@bi("clf")
def _clf(I, a, nout):
    g = _gs(I)
    g.fig()
    reset = False
    for x in a:
        if isinstance(x, str) and x.lower() == "reset":
            reset = True
        elif _scalar(x) is not None and _scalar(x) in g.figs:
            g.cur_fig = int(_scalar(x))
        else:
            raise MatlabError("Invalid call to clf")
    f = g.fig()
    for h in list(f["axes"]):
        g.delete(h)
    f.update(axes=[], cur=None, grid={}, suptitle=None)
    if reset:
        f["p"] = {}
    return [np.float64(g.cur_fig)] if nout > 0 else []


@bi("cla")
def _cla(I, a, nout):
    g = _gs(I)
    ax = g.axes()
    reset = False
    for x in a:
        if isinstance(x, str) and x.lower() == "reset":
            reset = True
        elif _scalar(x) is not None and _scalar(x) in g.objs and g.objs[_scalar(x)][0] == "axes":
            ax = np.float64(_scalar(x))
        else:
            raise MatlabError("Invalid call to cla")
    _clear_axes(g, ax, not reset)
    return []


# ------------------------------------------------------------------------------------------------ axes bookkeeping
def _axes_arg(g, a):
    """(axes handle, remaining args) for calls with an optional leading axes handle."""
    if a and not isinstance(a[0], str) and _is_num(a[0]) and np.asarray(a[0]).size == 1 and _is_handle(g, a[0]):
        h = float(np.asarray(a[0]).ravel()[0])
        if h in g.objs and g.objs[h][0] == "axes" and not g.rec[h].get("is_legend"):
            return np.float64(h), a[1:]
    return None, a


def _newplot(g, ax):
    """``newplot.m`` for an axes: with ``hold off`` the children are deleted and the axes is reset (Octave's ``reset``)."""
    r = g.rec[ax]
    g.cur_fig = r["fig"]
    g.figs[r["fig"]]["cur"] = ax
    if r["nextplot"] == "replace":
        had = r["decorated"] or any(r[k] is not None for k in ("title", "xlabel", "ylabel", "zlabel", "legend"))
        _clear_axes(g, ax, False)
        if had:
            _unr(g.rec[ax], "a plot into an axes that already had a title, labels, a legend, limits or a grid with hold off: whether "
                 "Octave's newplot/reset keeps them depends on its toolkit; put title/label calls after the plot call")
    return r


def _next_color(r):
    order = r["colororder"] or COLOR_ORDER
    c = order[r["cidx"] % len(order)]
    r["cidx"] = (r["cidx"] + 1) % len(order) if len(order) else 0
    return tuple(float(t) for t in c)


def _add_kid(g, ax, h):
    r = g.rec[ax]
    r["kids"].append(h)
    lg = r["legend"]
    if lg is not None and g.rec[h]["kind"] in ("line", "patch", "hggroup", "scatter"):
        _unr(g.rec[lg], "an object added to an axes after legend() (Octave's legend autoupdate numbers its label from its own counter)")


def _mk_line(g, ax, x, y, o, props, default_marker_point=False):
    r = g.rec[ax]
    ls, mk = o["linestyle"], o["marker"]
    if not ls and not mk:
        if default_marker_point:
            ls, mk = "-", "."
        else:
            ls, mk = "-", "none"
    col = o["color"] if o["color"] is not None else _next_color(r)
    h = g.new_obj("line", ax, x=np.asarray(x, float).ravel(), y=np.asarray(y, float).ravel())
    lr = g.rec[h]
    lr.update(color=col, linestyle=ls, marker=mk, linewidth=0.5, markersize=6.0)
    lr["p"].update(color=col, linestyle=ls, marker=mk)
    if o.get("key"):
        lr["p"]["displayname"] = o["key"]
    _apply_props(g, h, lr, props)
    _add_kid(g, ax, h)
    return h


def _plt2(g, ax, x, y, o, props):
    """``__plt2__``: the lines for one (x, y) pair; returns the handles."""
    hs = []
    if x.size == 0 and y.size == 0:
        return hs
    sx, sy = x.size == 1, y.size == 1
    if sx and sy:
        hs.append(_mk_line(g, ax, x, y, o, props, True))
    elif sx and _isvec(y):
        for v in y.ravel():
            hs.append(_mk_line(g, ax, x.ravel(), [v], o, props, True))
    elif _isvec(x) and sy:
        for v in x.ravel():
            hs.append(_mk_line(g, ax, [v], y.ravel(), o, props, True))
    elif _isvec(x) and _isvec(y):
        if x.size != y.size:
            raise MatlabError("__plt2vv__: vector lengths must match")
        hs.append(_mk_line(g, ax, x, y, o, props))
    elif _isvec(x) and y.ndim == 2 and y.size > 1:
        xc = x.reshape(-1, 1)
        if xc.shape[0] == y.shape[0]:
            pass
        elif xc.shape[0] == y.shape[1]:
            y = y.T
        else:
            raise MatlabError("__plt2vm__: matrix dimensions must match")
        for i in range(y.shape[1]):
            hs.append(_mk_line(g, ax, xc[:, 0], y[:, i], o, props))
    elif x.ndim == 2 and x.size > 1 and _isvec(y):
        yc = y.reshape(-1, 1)
        if x.shape[0] == yc.shape[0]:
            pass
        elif x.shape[1] == yc.shape[0]:
            x = x.T
        else:
            raise MatlabError("__plt2mv__: matrix dimensions must match")
        for i in range(x.shape[1]):
            hs.append(_mk_line(g, ax, x[:, i], yc[:, 0], o, props))
    elif x.size > 1 and y.size > 1:
        if x.shape[0] != y.shape[0] and x.shape[1] != y.shape[1]:
            raise MatlabError("__plt2mm__: matrix dimensions must match")
        for i in range(x.shape[1]):
            hs.append(_mk_line(g, ax, x[:, i], y[:, i], o, props))
    else:
        raise MatlabError("__plt2__: invalid data for plotting")
    return hs


def _plt1(g, ax, y, o, props):
    if y.shape[0] == 1:
        y = y.T
    nr = y.shape[0]
    return _plt2(g, ax, np.arange(1, nr + 1, dtype=float).reshape(-1, 1), y, o, props)


_DEFAULT_O = {"key": "", "color": None, "linestyle": None, "marker": None}


def _plot_args(g, ax, a, who):
    """``__plt__.m``: create the lines of ``plot(args...)`` in ``ax``; returns the handles."""
    hs = []
    k = 0
    n = len(a)
    x = y = None
    x_set = y_set = False
    props = []
    while k < n or x_set:
        if k >= n:
            nxt = ""
        else:
            nxt = a[k]
            k += 1
        if isinstance(nxt, Cell):
            raise Unsupported(f"{who}: a cell array argument", "plot")
        if isinstance(nxt, str):
            if x_set:
                o, valid = decode_linespec(nxt)
                if not valid:
                    if k >= n:
                        raise MatlabError(f"{who}: properties must appear followed by a value")
                    props += [nxt, a[k]]
                    k += 1
                    continue
                while k < n and isinstance(a[k], str):
                    if n - k < 2:
                        raise MatlabError(f"{who}: properties must appear followed by a value")
                    props += [a[k], a[k + 1]]
                    k += 2
                hs += _plt2(g, ax, x, y, o, props) if y_set else _plt1(g, ax, x, o, props)
                props = []
                x_set = y_set = False
            else:
                raise MatlabError("plot: no data to plot")
        elif x_set:
            if y_set:
                hs += _plt2(g, ax, x, y, dict(_DEFAULT_O), props)
                x = _arr(nxt, who)
                y_set = False
                props = []
            else:
                y = _arr(nxt, who)
                y_set = True
        else:
            if not _is_num(nxt):
                raise Unsupported(f"{who}: an argument of type {type(nxt).__name__}", "plot")
            x = _arr(nxt, who)
            x_set = True
    return hs


def _ret_handles(hs, nout):
    if nout == 0:
        return []
    return [ret(np.array(hs, float).reshape(-1, 1))] if hs else [np.zeros((0, 1))]


def _is_dseries(x):
    return getattr(x, "obj_kind", None) == "dseries"


def _align(o0, o1):
    from .dseries import DSeries
    first = min(o0.init, o1.init)
    last = max(o0.init + (o0.nobs - 1), o1.init + (o1.nobs - 1))
    n = (last - first) + 1 if not isinstance(last - first, (int, np.integer)) else (last - first) + 1
    n = int(n)
    out = []
    for o in (o0, o1):
        d = np.full((n, o.vobs), np.nan)
        s = int(o.init - first)
        d[s:s + o.nobs, :] = o.data
        out.append(DSeries(d, o.names, first))
    return out


def _plot_dseries(I, g, ax, a, nout, who):
    """``@dseries/plot.m``."""
    o = a[0]
    rest = list(a[1:])
    if rest and _is_dseries(rest[0]):
        o1 = rest[0]
        if any(_is_dseries(x) for x in rest[1:]):
            raise MatlabError("dseries::plot: You cannot pass more than two dseries objects!")
        if o.vobs != o1.vobs:
            raise MatlabError("dseries::plot: The two dseries objects must have the same number of variables!")
        if o.nobs != o1.nobs:
            raise MatlabError("dseries::plot: The two dseries objects must have the same number of observations!")
        o0, o1 = _align(o, o1)
        r = _newplot(g, ax)
        if o.vobs == 1:
            hs = _plot_args(g, ax, [o0.data.reshape(-1, 1), o1.data.reshape(-1, 1)] + rest[1:], who)
        else:
            if len(rest) > 1:
                _warn(I, "dseries::plot: dseries objects have more than one variable but additional arguments were passed to the plot "
                         "function; they are not interpreted")
            hs = _plot_args(g, ax, [o0.data, o1.data], who)
        return _ret_handles(hs, nout)
    if any(_is_dseries(x) for x in rest):
        raise MatlabError("dseries::plot: You cannot pass more than two dseries objects!")
    _newplot(g, ax)
    if o.vobs == 1:
        hs = _plot_args(g, ax, [o.data.reshape(-1, 1)] + rest, who)
    else:
        if rest:
            _warn(I, "dseries::plot: dseries object has more than one variable but additional arguments were passed to the plot function; "
                     "they are not interpreted")
        hs = _plot_args(g, ax, [o.data], who)
    r = g.rec[ax]
    r["limmethod"] = "tight"                                           # axis tight
    r["xdates"] = [str(d) for d in o.dates_list()]                     # integer ticks labelled with dates
    # Dynare's @dseries/plot.m labels the ticks with the first k dates whatever their positions (a bug); pydyn labels tick v
    # with observation v unless pydyn.dynare(..., replicate_dynare_bugs=True)
    res = getattr(I, "res", None)
    r["xdates_dynare_bug"] = bool(getattr(getattr(res, "model", None), "_replicate_dynare_bugs", False))
    r["decorated"] = True
    return _ret_handles(hs, nout)


_LINE_FUNCS = ("plot", "semilogx", "semilogy", "loglog")


def _plot(I, a, nout, who="plot"):
    g = _gs(I)
    _check_args(a, who)
    ax, a = _axes_arg(g, a)
    if not a:
        raise MatlabError(f"Invalid call to {who}")
    if ax is None:
        ax = g.axes()
    if any(_is_dseries(x) for x in a):
        if who != "plot" or not _is_dseries(a[0]):
            raise Unsupported(f"{who}: a dseries argument other than the first of plot", "plot")
        return _plot_dseries(I, g, ax, a, nout, who)
    _newplot(g, ax)
    hs = _plot_args(g, ax, list(a), who)
    r = g.rec[ax]
    if who == "semilogx":
        r["xscale"] = "log"
    elif who == "semilogy":
        r["yscale"] = "log"
    elif who == "loglog":
        r["xscale"] = r["yscale"] = "log"
    return _ret_handles(hs, nout)


def _mk_plot(who):
    return lambda I, a, nout: _plot(I, a, nout, who)


for _n in _LINE_FUNCS:
    BUILTINS[_n] = _mk_plot(_n)


@bi("line")
def _line(I, a, nout):
    g = _gs(I)
    _check_args(a, "line")
    ax, a = _axes_arg(g, a)
    ax = g.axes() if ax is None else ax
    a = list(a)
    if len(a) >= 2 and _is_num(a[0]) and _is_num(a[1]):
        x, y = _arr(a[0], "line"), _arr(a[1], "line")
        props = _pairs(a[2:], "line")
        if x.size != y.size:
            raise MatlabError("line: X and Y must have the same number of elements")
    elif a and isinstance(a[0], str):
        props = _pairs(a, "line")
        x = y = None
    else:
        raise Unsupported("line with z data or other argument forms", "plot")
    r = g.rec[ax]
    h = g.new_obj("line", ax, x=np.array([]) if x is None else x.ravel(), y=np.array([]) if y is None else y.ravel())
    lr = g.rec[h]
    lr.update(color=(0.0, 0.0, 0.0), linestyle="-", marker="none", linewidth=0.5, markersize=6.0)
    lr["p"].update(color=(0.0, 0.0, 0.0))
    lo = {}
    for i in range(0, len(props), 2):
        lo[props[i].lower() if isinstance(props[i], str) else ""] = props[i + 1]
    if x is None and ("xdata" not in lo or "ydata" not in lo):
        _unr(lr, "line without data")
    _apply_props(g, h, lr, props)
    if x is None and "xdata" in lo and "ydata" in lo:
        lr["x"], lr["y"] = np.asarray(lo["xdata"], float).ravel(), np.asarray(lo["ydata"], float).ravel()
    _add_kid(g, ax, h)
    return [h] if nout > 0 else []


# ------------------------------------------------------------------------------------------------ bar, area, stairs, fill, scatter, hist
def _bar_geometry(x, y, width, group, histstyle, stacked, bv=0.0):
    """``__bar__.m``: the rectangles (xb, yb of shape 4 x ngrp x nbars)."""
    ngrp, nbars = y.shape
    if histstyle:
        cwidth, gwidth = 1.0, (1.0 if nbars == 1 else width ** 2)
    elif nbars == 1:
        cwidth, gwidth = 1.0, width
    else:
        cwidth = gwidth = width
    cutoff = np.min(np.diff(x.astype(float))) / 2 if x.size > 1 else 1.0
    if group:
        gdelta = cutoff * gwidth / nbars
        cdelta = np.full(ngrp, (1 - ((1 - cwidth) / 2)) * gdelta)
    else:
        cdelta = np.full(ngrp, cutoff * gwidth)
    x1, x2 = x - cdelta, x + cdelta
    xb = np.empty((4, ngrp, nbars))
    for j in range(nbars):
        xb[0, :, j], xb[1, :, j], xb[2, :, j], xb[3, :, j] = x1, x1, x2, x2
    if group:
        offset = 2 * cdelta[0] * (np.arange(nbars) - (nbars - 1) / 2.0)
        sh = (1 - cwidth) / 2 * (2 * gdelta)
        for j in range(nbars):
            xb[0, :, j] += offset[j] + sh
            xb[1, :, j] += offset[j] + sh
            xb[2, :, j] += offset[j] - sh
            xb[3, :, j] += offset[j] - sh
        y0, y1 = np.zeros_like(y) + bv, y
    else:
        if stacked and np.any(y < 0):
            pos, neg = y >= 0, y < 0
            y1p, y1n = np.cumsum(y * pos, axis=1), np.cumsum(y * neg, axis=1)
            y1 = y1p * pos + y1n * neg
            y0p = np.hstack([np.zeros((ngrp, 1)) + bv, y1p[:, :-1]])
            y0n = np.hstack([np.zeros((ngrp, 1)) + bv, y1n[:, :-1]])
            y0 = y0p * pos + y0n * neg
        else:
            y1 = np.cumsum(y, axis=1)
            y0 = np.hstack([np.zeros((ngrp, 1)) + bv, y1[:, :-1]])
    yb = np.empty((4, ngrp, nbars))
    yb[0], yb[1], yb[2], yb[3] = y0, y1, y1, y0
    return xb, yb


def _bar(I, a, nout, who="bar", vertical=True, hist_xy=None):
    g = _gs(I)
    _check_args(a, who)
    ax, a = _axes_arg(g, a)
    a = list(a)
    if not a:
        raise MatlabError(f"Invalid call to {who}")
    if not _is_num(a[0]):
        raise MatlabError(f"{who}: Y must be numeric")
    width, group, stacked, histc = 0.8, True, False, None
    bv = 0.0
    idx = 1
    if len(a) > 1 and _is_num(a[1]):
        x, y = _arr(a[0], who), _arr(a[1], who)
        if _isvec(x) or x.size == 1:
            x = x.reshape(-1, 1)
        if _isvec(y) or y.size == 1:
            y = y.reshape(-1, 1)
        if y.size == 1 and x.size != 1:
            y, x = x, np.arange(1, x.shape[0] + 1, dtype=float).reshape(-1, 1)
            idx = 1
        else:
            if not (x.shape[1] == 1):
                raise MatlabError(f"{who}: X must be a vector")
            if len(np.unique(x)) != x.size:
                raise MatlabError(f"{who}: X vector values must be unique")
            idx = 2
    else:
        y = _arr(a[0], who)
        if _isvec(y) or y.size == 1:
            y = y.reshape(-1, 1)
        x = np.arange(1, y.shape[0] + 1, dtype=float).reshape(-1, 1)
    newargs = []
    spec_color = None
    have_spec = False
    n = len(a)
    while idx < n:
        v = a[idx]
        if isinstance(v, str) and v.lower() in ("grouped", "stacked", "histc", "hist"):
            lv = v.lower()
            if lv == "grouped":
                group = True
            elif lv == "stacked":
                stacked, group = True, False
            elif lv == "histc":
                group, histc = True, True
            else:
                group, histc = True, False
            idx += 1
        else:
            if isinstance(v, str) and not have_spec:
                o, valid = decode_linespec(v)
                if valid:
                    have_spec = True
                    spec_color = o["color"]
                    idx += 1
                    continue
            if _is_num(v) and np.size(v) == 1:
                width = float(np.asarray(v).ravel()[0])
                idx += 1
            elif idx == n - 1:
                newargs.append(v)
                idx += 1
            elif isinstance(v, str) and v.lower() == "basevalue" and _is_num(a[idx + 1]) and np.size(a[idx + 1]) == 1:
                bv = float(np.asarray(a[idx + 1]).ravel()[0])
                idx += 2
            else:
                newargs += [v, a[idx + 1]]
                idx += 2
    ishist = histc is not None
    ngrp = x.shape[0]
    if y.shape[0] != ngrp and _isvec(y):
        y = y.T
    if y.shape[0] != ngrp:
        raise MatlabError(f"{who}: length of X and Y must be equal")
    ax = g.axes() if ax is None else ax
    r = _newplot(g, ax)
    if r["yscale"] == "log":
        _unr(r, "bar on a logarithmic axis")
    xb, yb = _bar_geometry(x.ravel(), y, width, group, ishist, stacked, bv)
    nb = y.shape[1]
    hs = []
    for j in range(nb):
        if ishist:
            h = g.new_obj("patch", ax, polys=_polys(xb[:, :, j], yb[:, :, j], vertical), hist=True)
            g.rec[h]["facecolor"] = COLOR_ORDER[0]
            g.rec[h]["p"]["facecolor"] = "flat"
        else:
            h = g.new_obj("hggroup", ax, polys=_polys(xb[:, :, j], yb[:, :, j], vertical), xdata=x.ravel(), ydata=y[:, j],
                          group_kind="bar")
            g.rec[h]["facecolor"] = spec_color if have_spec and spec_color is not None else _next_color(r)
        g.rec[h]["edgecolor"] = (0.0, 0.0, 0.0)
        g.rec[h]["linewidth"] = 0.5
        try:
            _apply_props(g, h, g.rec[h], _pairs(newargs, who))
        except MatlabError:
            raise
        _add_kid(g, ax, h)
        hs.append(h)
    if r["nextplot"] == "replace":
        if x.shape[0] <= 15 and np.all(x == np.trunc(x)):
            r["xtick" if vertical else "ytick"] = x.ravel().copy()
        if not ishist:
            r["xlim" if vertical else "ylim"] = ("unknown",)           # xlimmode manual: Octave's limits at that moment
    r["decorated"] = True if not ishist else r["decorated"]
    return _ret_handles(hs, nout)


def _polys(xb, yb, vertical):
    out = []
    for i in range(xb.shape[1]):
        out.append((xb[:, i].copy(), yb[:, i].copy()) if vertical else (yb[:, i].copy(), xb[:, i].copy()))
    return out


@bi("bar")
def _bar_fn(I, a, nout):
    return _bar(I, a, nout, "bar", True)


@bi("barh")
def _barh_fn(I, a, nout):
    return _bar(I, a, nout, "barh", False)


@bi("hist")
def _hist(I, a, nout):
    """``hist.m``: the counts and bin centres (``nargout > 0``, nothing drawn) or the bars."""
    g = _gs(I)
    _check_args(a, "hist")
    ax, a = _axes_arg(g, a)
    a = list(a)
    if not a:
        raise MatlabError("Invalid call to hist")
    y = _arr(a[0], "hist")
    arg_is_vector = _isvec(y) or y.size == 1
    if arg_is_vector:
        y = y.reshape(-1, 1)
    yf = y[np.isfinite(y)]
    if yf.size == 0:
        raise Unsupported("hist of data without finite values", "plot")
    mx, mn = yf.max(), yf.min()
    iarg = 1
    equal = True

    def centres(n):
        if mn != mx:
            xs = np.arange(1, 2 * n, 2, dtype=float)
            return ((mx - mn) * xs + 2 * n * mn) / (2 * n)
        return np.arange(-np.floor((n - 1) / 2), np.ceil((n - 1) / 2) + 1) + mn
    if len(a) == 1 or isinstance(a[1], str):
        x = centres(10)
    else:
        xv = _arr(a[1], "hist")
        iarg = 2
        if xv.size == 1:
            nb = int(np.trunc(xv.ravel()[0]))
            if nb <= 0:
                raise MatlabError("hist: number of bins NBINS must be positive")
            x = centres(nb)
        elif _isvec(xv):
            x = xv.ravel()
            d = np.diff(x)
            equal = bool(np.all(d == d[0]))
            if np.any(np.diff(x) < 0):
                x = np.sort(x)
        else:
            raise MatlabError("hist: bin specification must be a scalar or vector")
    norm = None
    if len(a) > 2 and not isinstance(a[2], str):
        nv = np.asarray(a[2], float).ravel()
        if not np.all(nv > 0):
            raise MatlabError("hist: NORM must be a numeric constant > 0")
        norm = nv
        iarg = 3
    n = x.size
    cutoff = (x[:-1] + x[1:]) / 2
    nanidx = np.isnan(y)
    freq = np.zeros((n, y.shape[1]))
    for j in range(y.shape[1]):
        col = y[:, j]
        good = ~np.isnan(col)
        idxs = np.searchsorted(cutoff, col[good], side="left")        # y <= cutoff(i) belongs to bin i
        freq[:, j] = np.bincount(idxs, minlength=n)[:n]
    if norm is not None:
        freq = freq * (norm / np.sum(~nanidx, axis=0))
    if nout > 0:
        if arg_is_vector:
            return [ret(freq.T), ret(x.reshape(1, -1))][:max(nout, 1)]
        return [ret(freq), ret(x.reshape(-1, 1))][:max(nout, 1)]
    return _bar(I, ([ax] if ax is not None else []) + [x.reshape(-1, 1), freq, "hist"] + a[iarg:], 0, "hist", True)


@bi("area")
def _area(I, a, nout):
    g = _gs(I)
    _check_args(a, "area")
    ax, a = _axes_arg(g, a)
    a = list(a)
    nnum = next((i for i, v in enumerate(a) if isinstance(v, str)), len(a))
    if nnum == 0 or nnum > 3:
        raise MatlabError("Invalid call to area")
    bv = 0.0
    x = None
    if nnum == 1:
        y = _arr(a[0], "area")
    elif nnum == 2:
        if np.size(a[1]) == 1:
            y, bv = _arr(a[0], "area"), float(np.asarray(a[1]).ravel()[0])
        else:
            x, y = _arr(a[0], "area"), _arr(a[1], "area")
    else:
        x, y = _arr(a[0], "area"), _arr(a[1], "area")
        bv = float(np.asarray(a[2]).ravel()[0])
    if _isvec(y) or y.size == 1:
        y = y.reshape(-1, 1)
    if x is None:
        x = np.tile(np.arange(1, y.shape[0] + 1, dtype=float).reshape(-1, 1), (1, y.shape[1]))
    elif _isvec(x) or x.size == 1:
        x = np.tile(x.reshape(-1, 1), (1, y.shape[1]))
    props = _pairs(a[nnum:], "area")
    ax = g.axes() if ax is None else ax
    r = _newplot(g, ax)
    y0 = np.zeros(y.shape[0])
    hs = []
    for i in range(y.shape[1]):
        col = _next_color(r)
        x1, y1 = x[:, 0], y[:, i]
        if i == 0:
            px = np.concatenate([[x1[0]], x1, x1[::-1]])
            py = np.concatenate([[bv], y1, np.full(y1.size, bv)])
        else:
            y1 = y0 + y1
            px = np.concatenate([[x1[0]], x1, x1[::-1]])
            py = np.concatenate([[y0[0]], y1, y0[::-1]])
        h = g.new_obj("hggroup", ax, polys=[(px, py)], xdata=x1, ydata=y[:, i], group_kind="area")
        g.rec[h]["facecolor"] = col
        g.rec[h]["edgecolor"] = (0.0, 0.0, 0.0)
        g.rec[h]["linewidth"] = 0.5
        _apply_props(g, h, g.rec[h], props)
        _add_kid(g, ax, h)
        hs.append(h)
        y0 = y1
    if r["nextplot"] == "replace":
        r["box"] = True
    return _ret_handles(hs, nout)


@bi("stairs")
def _stairs(I, a, nout):
    g = _gs(I)
    _check_args(a, "stairs")
    ax, a = _axes_arg(g, a)
    a = list(a)
    if not a:
        raise MatlabError("Invalid call to stairs")
    if len(a) == 1 or isinstance(a[1], str):
        y = _arr(a[0], "stairs")
        rest = a[1:]
        if _isvec(y) or y.size == 1:
            y = y.reshape(-1, 1)
        x = np.arange(1, y.shape[0] + 1, dtype=float).reshape(-1, 1)
    else:
        if not (_is_num(a[0]) and _is_num(a[1])):
            raise MatlabError("stairs: X and Y must be numeric 2-D vectors or matrices")
        x, y = _arr(a[0], "stairs"), _arr(a[1], "stairs")
        rest = a[2:]
        vec_x = _isvec(x) or x.size == 1
        if vec_x:
            x = x.reshape(-1, 1)
        if _isvec(y) or y.size == 1:
            y = y.reshape(-1, 1)
        elif vec_x:
            x = np.tile(x, (1, y.shape[1]))
        if x.shape != y.shape:
            raise MatlabError("stairs: X and Y sizes must match")
    spec = None
    rest = list(rest)
    for i in range(0, len(rest), 2):
        if isinstance(rest[i], str):
            o, valid = decode_linespec(rest[i])
            if valid:
                spec = o
                del rest[i]
                break
    props = _pairs(rest, "stairs")
    ax = g.axes() if ax is None else ax
    r = _newplot(g, ax)
    nr, nc = y.shape
    hs = []
    for i in range(nc):
        xs = np.zeros(2 * nr - 1)
        ys = np.zeros(2 * nr - 1)
        xs[0], ys[0] = x[0, i], y[0, i]
        if nr > 1:
            xs[1::2], ys[1::2] = x[1:, i], y[:-1, i]
            xs[2::2], ys[2::2] = x[1:, i], y[1:, i]
        if spec is not None:
            lc = spec["color"] if spec["color"] is not None else _next_color(r)
            ls = spec["linestyle"] or "-"
            mk = spec["marker"] or "none"
        else:
            lc, ls, mk = _next_color(r), "-", "none"
        h = g.new_obj("hggroup", ax, xdata=x[:, i], ydata=y[:, i], group_kind="stairs")
        sub = g.new_obj("line", h, x=xs, y=ys)
        g.rec[sub].update(color=lc, linestyle=ls, marker=mk, linewidth=0.5, markersize=6.0)
        g.rec[h]["sub"] = [sub]
        g.rec[h]["lines"] = [sub]
        _apply_props(g, sub, g.rec[sub], props)
        _add_kid(g, ax, h)
        hs.append(h)
    if r["nextplot"] == "replace":
        r["box"] = True
    return _ret_handles(hs, nout)


@bi("fill")
def _fill(I, a, nout):
    g = _gs(I)
    _check_args(a, "fill")
    ax, a = _axes_arg(g, a)
    a = list(a)
    if len(a) < 3 or not (_is_num(a[0]) and _is_num(a[1])):
        raise Unsupported("fill with other than (x, y, c) arguments", "plot")
    x, y = _arr(a[0], "fill"), _arr(a[1], "fill")
    c = a[2]
    props = _pairs(a[3:], "fill")
    if _isvec(x) or x.size == 1:
        x = x.reshape(-1, 1)
    if _isvec(y) or y.size == 1:
        y = y.reshape(-1, 1)
    if x.shape[1] == 1 and y.shape[1] > 1:
        x = np.tile(x, (1, y.shape[1]))
    if x.shape != y.shape:
        raise MatlabError("fill: X and Y must have the same dimensions")
    ax = g.axes() if ax is None else ax
    r = _newplot(g, ax)
    hs = []
    for i in range(y.shape[1]):
        h = g.new_obj("patch", ax, polys=[(x[:, i].copy(), y[:, i].copy())])
        pr = g.rec[h]
        pr["edgecolor"] = (0.0, 0.0, 0.0)
        pr["linewidth"] = 0.5
        if isinstance(c, str) and color_value(c) is not None:
            pr["facecolor"] = color_value(c)
        elif _is_num(c) and np.size(c) == 3 and color_value(c) is not None:
            pr["facecolor"] = color_value(c)
        elif _is_num(c) and np.size(c) == 1:
            pr["facecolor"] = "indexed"
            pr["cindex"] = float(np.asarray(c).ravel()[0])
            _unr(pr, "fill with a colour index (it selects a colormap entry whose value depends on the colormap and the figure's other patches)")
        else:
            _unr(pr, "fill with this colour argument")
        _apply_props(g, h, pr, props)
        _add_kid(g, ax, h)
        hs.append(h)
    if r["nextplot"] == "replace":
        r["box"] = True
    return _ret_handles(hs, nout)


@bi("scatter")
def _scatter(I, a, nout):
    g = _gs(I)
    _check_args(a, "scatter")
    ax, a = _axes_arg(g, a)
    a = list(a)
    if len(a) < 2 or not (_is_num(a[0]) and _is_num(a[1])):
        raise Unsupported("scatter with other than (x, y[, size[, color]]) arguments", "plot")
    x, y = _arr(a[0], "scatter").ravel(), _arr(a[1], "scatter").ravel()
    if x.size != y.size:
        raise MatlabError("scatter: X and Y must have the same number of elements")
    s = None
    col = None
    rest = a[2:]
    if rest and _is_num(rest[0]):
        s = np.asarray(rest[0], float).ravel()
        rest = rest[1:]
        if s.size not in (0, 1):
            raise Unsupported("scatter with a vector of marker sizes", "plot")
    if rest and (isinstance(rest[0], str) and color_value(rest[0]) is not None):
        col = color_value(rest[0])
        rest = rest[1:]
    elif rest and _is_num(rest[0]) and np.size(rest[0]) == 3:
        col = color_value(rest[0])
        rest = rest[1:]
    filled = False
    if rest and isinstance(rest[0], str) and rest[0].lower() == "filled":
        filled = True
        rest = rest[1:]
    marker = "o"
    if rest and isinstance(rest[0], str) and rest[0] in ("+", "o", "*", ".", "x", "s", "d", "^", "v", ">", "<", "p", "h"):
        marker = rest[0]
        rest = rest[1:]
    props = _pairs(rest, "scatter")
    ax = g.axes() if ax is None else ax
    r = _newplot(g, ax)
    h = g.new_obj("hggroup", ax, xdata=x, ydata=y, group_kind="scatter")
    sr = g.rec[h]
    sr.update(marker=marker, filled=filled, size=36.0 if s is None or s.size == 0 else float(s[0]),
              color=col if col is not None else _next_color(r))
    _apply_props(g, h, sr, props)
    _add_kid(g, ax, h)
    if r["nextplot"] == "replace":
        r["box"] = True
    return _ret_handles([h], nout)


_UNRENDERED = ("plot3", "errorbar", "contour", "surf", "mesh", "patch", "quiver", "fplot", "ezplot", "histogram", "pie", "stem",
               "polar", "plotyy", "pcolor", "imagesc", "image", "imshow", "contourf", "surface", "comet", "feather", "rose",
               "waterfall", "ribbon", "pareto", "plotmatrix")


def _mk_unrendered(who):
    def f(I, a, nout):
        g = _gs(I)
        _check_args(a, who)
        ax, a = _axes_arg(g, a)
        ax = g.axes() if ax is None else ax
        h = g.new_obj("hggroup", ax, group_kind=who)
        _unr(g.rec[h], f"{who}: pydyn cannot render this kind of plot (Octave 8.4, the reference, "
                       f"{'has no such function' if who == 'histogram' else 'draws it'})")
        g.rec[ax]["kids"].append(h)
        if nout == 0:
            return []
        raise Unsupported(f"{who}: with an output this returns data computed from the arguments", "plot")
    return f


for _n in _UNRENDERED:
    BUILTINS[_n] = _mk_unrendered(_n)


# ------------------------------------------------------------------------------------------------ text, legend, labels
def _label_obj(g, ax, which, string, props):
    r = g.rec[ax]
    h = r[which]
    if h is None:
        h = g.new_obj("text", ax, string=None, role=which)
        r[which] = h
    tr = g.rec[h]
    if isinstance(string, (str, Cell)):
        tr["string"] = _text_value(string)
    else:
        raise Unsupported(f"{which} with a non-text argument", "plot")
    tr["p"]["string"] = string
    _apply_props(g, h, tr, props)
    r["decorated"] = True
    return h


def _text_obj(who):
    def f(I, a, nout):
        g = _gs(I)
        _check_args(a, who)
        ax, a = _axes_arg(g, a)
        a = list(a)
        if who in ("title", "xlabel", "ylabel", "zlabel"):
            if not a or len(a) % 2 != 1:
                raise MatlabError(f"Invalid call to {who}")
            ax = g.axes() if ax is None else ax
            h = _label_obj(g, ax, who, a[0], _pairs(a[1:], who))
            return [h] if nout > 0 else []
        if who in ("suptitle", "sgtitle"):
            if not a or not isinstance(a[0], (str, Cell)):
                raise MatlabError(f"Invalid call to {who}")
            f_ = g.fig()
            h = f_.get("suptitle_h")
            if h is None:
                h = g.new_obj("text", g.cur_fig, string=None, role="suptitle")
                f_["suptitle_h"] = h
            g.rec[h]["string"] = _text_value(a[0])
            _apply_props(g, h, g.rec[h], _pairs(a[1:], who))
            f_["suptitle"] = g.rec[h]
            return [h] if nout > 0 else []
        # text(x, y, string, props)
        if len(a) < 3 or not (_is_num(a[0]) and _is_num(a[1])) or not isinstance(a[2], (str, Cell)):
            raise Unsupported("text with other than (x, y, string) arguments", "plot")
        px, py = _scalar(a[0]), _scalar(a[1])
        if px is None or py is None:
            raise Unsupported("text with a vector position", "plot")
        ax = g.axes() if ax is None else ax
        h = g.new_obj("text", ax, string=_text_value(a[2]), role="text", pos=(px, py))
        g.rec[h]["p"]["string"] = a[2]
        _apply_props(g, h, g.rec[h], _pairs(a[3:], who))
        g.rec[ax]["kids"].append(h)
        return [h] if nout > 0 else []
    return f


for _n in ("title", "xlabel", "ylabel", "zlabel", "text", "suptitle", "sgtitle"):
    BUILTINS[_n] = _text_obj(_n)


def _legend_objects(g, ax):
    return [k for k in g.rec[ax]["kids"] if g.rec[k]["kind"] in ("hggroup", "line", "patch", "scatter")]


def _default_label(g, h, i):
    d = g.rec[h]["p"].get("displayname")
    return d if isinstance(d, str) and d else f"data{i + 1}"


@bi("legend")
def _legend(I, a, nout):
    g = _gs(I)
    _check_args(a, "legend")
    ax, a = _axes_arg(g, a)
    a = list(a)
    ax = g.axes() if ax is None else ax
    r = g.rec[ax]
    actions = ("show", "hide", "toggle", "boxon", "boxoff", "right", "left", "off")
    action = None
    if a and isinstance(a[0], str) and a[0].lower() in actions:
        action = a[0].lower()
        a = []
    lprops = {"location", "orientation", "numcolumns", "numcolumnsmode", "textposition", "position", "units", "autoupdate", "string",
              "title", "interpreter", "fontname", "fontsize", "fontweight", "fontangle", "textcolor", "color", "edgecolor", "box",
              "linewidth", "visible", "tag", "userdata"}
    idx = next((i for i, v in enumerate(a) if isinstance(v, str) and v.lower() in lprops), None)
    propval = []
    if idx is not None:
        propval = a[idx:]
        a = a[:idx]
    hl = r["legend"]
    if action == "off":
        if hl is not None:
            g.delete(hl)
            r["legend"] = None
        return []
    objs = _legend_objects(g, ax)
    labels = None
    if len(a) > 1 and _is_num(a[0]):                      # legend(h, 'a', ...): the objects to label are given
        hs = np.ravel(a[0], order="F").astype(float).tolist()
        if hs and all(h in g.rec and g.rec[h]["kind"] in ("hggroup", "line", "patch", "scatter") for h in hs):
            objs, a = hs, a[1:]
    if a:
        if isinstance(a[0], Cell) and all(isinstance(x, str) for x in a[0].items):
            labels = list(a[0].items)
            a = a[1:]
        elif all(isinstance(x, str) for x in a):
            labels = list(a)
            a = []
        if a:
            # a legend changes no result: the run goes on, and the figure is refused if it is to be written
            if nout > 0:
                raise Unsupported("legend with these arguments and an output", "plot")
            _unr(r, "legend with these arguments")
            _warn(I, "legend: these arguments are not modelled; the figure cannot be written.")
            return []
    elif hl is not None and action is not None:
        objs = g.rec[hl]["peers"]
    if hl is None and not objs:
        raise MatlabError("legend: no valid object to label")
    if hl is not None and labels is None and action is not None:
        pass
    if labels is not None:
        nlab, nobj = len(labels), len(objs)
        if nlab != nobj:
            if nobj > nlab:
                objs = objs[:nlab]
            else:
                labels = labels[:nobj]
                _warn(I, "legend: ignoring extra labels.")
    elif action is None or hl is None:
        labels = [_default_label(g, h, i) for i, h in enumerate(objs)]
    if hl is None:
        hl = g.new_obj("axes", r["fig"], is_legend=True, axes=ax)
        g.rec[hl].update(peers=list(objs), labels=list(labels or []), location="northeast", box=True, visible=True,
                         orientation="vertical", fontsize=None)
        g.rec[hl]["p"]["tag"] = "legend"
        r["legend"] = hl
    else:
        lr = g.rec[hl]
        if labels is not None:
            lr["peers"], lr["labels"] = list(objs), list(labels)
    lr = g.rec[hl]
    if action == "hide":
        lr["visible"] = False
    elif action == "show":
        lr["visible"] = True
    elif action == "toggle":
        lr["visible"] = not lr["visible"]
    elif action == "boxoff":
        lr["box"] = False
    elif action == "boxon":
        lr["box"] = True
    elif action in ("left", "right"):
        _unr(lr, f"legend {action}")
    for i in range(0, len(propval) - 1, 2):
        pn, pv = propval[i].lower(), propval[i + 1]
        if pn == "location" and isinstance(pv, str):
            lr["location"] = pv.lower()
        elif pn == "box" and isinstance(pv, str) and pv.lower() in ("on", "off"):
            lr["box"] = pv.lower() == "on"
        elif pn == "orientation" and isinstance(pv, str) and pv.lower() in ("vertical", "horizontal"):
            lr["orientation"] = pv.lower()
        elif pn == "visible" and isinstance(pv, str) and pv.lower() in ("on", "off"):
            lr["visible"] = pv.lower() == "on"
        elif pn == "fontsize" and _is_num(pv) and np.size(pv) == 1:
            lr["fontsize"] = float(np.asarray(pv).ravel()[0])
        else:
            _unr(lr, f"the legend property {propval[i]!r}")
    if len(propval) % 2:
        raise MatlabError("legend: invalid parameter/value pair arguments")
    r["decorated"] = True
    return [hl] if nout > 0 else []


@bi("annotation", "colorbar")
def _annot(I, a, nout):
    g = _gs(I)
    _check_args(a, "annotation")
    h = g.new_obj("axes", g.cur_fig if g.cur_fig is not None else 0, is_legend=True, axes=None)
    _unr(g.rec[h], "annotation/colorbar objects")
    fg = g.fig()
    fg.setdefault("unrenderable", "annotation/colorbar objects are not drawn by pydyn")
    return [h] if nout > 0 else []


@bi("hold")
def _hold(I, a, nout):
    _no_output(nout, "hold")
    g = _gs(I)
    _check_args(a, "hold")
    ax, a = _axes_arg(g, a)
    ax = g.axes() if ax is None else ax
    r = g.rec[ax]
    if len(a) > 1:
        raise MatlabError("Invalid call to hold")
    if not a:
        r["nextplot"] = "add" if r["nextplot"] == "replace" else "replace"
        return []
    s = a[0]
    if not isinstance(s, str) or s.lower() not in ("on", "off", "all", "reset"):
        raise MatlabError(f"hold: invalid hold state {s!r}")
    s = s.lower()
    if s in ("on", "all"):
        r["nextplot"] = "add"
    elif s == "off":
        r["nextplot"] = "replace"
    else:
        _unr(r, "hold reset")
    return []


@bi("ishold")
def _ishold(I, a, nout):
    g = _peek(I)
    ax = g.axes() if g.cur_fig is not None else None
    return [np.bool_(ax is not None and g.rec[ax]["nextplot"] == "add")]


def _auto_limits(g, ax, which):
    """The limits Octave reports when they follow from the record: manual limits, or ``axis tight`` (the extent of the data); else None."""
    r = g.rec[ax]
    v = r[which]
    if v is not None:
        return v if v != ("unknown",) else None
    if r["limmethod"] != "tight":
        return None
    xs = []
    for k in r["kids"]:
        kr = g.rec[k]
        data = _data_extent(g, kr, which)
        if data is None:
            return None
        xs.append(data)
    if not xs:
        return None
    lo, hi = min(t[0] for t in xs), max(t[1] for t in xs)
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo == hi:
        return None
    return (float(lo), float(hi))


def _data_extent(g, kr, which):
    if kr["kind"] == "line":
        v = kr["x"] if which == "xlim" else kr["y"]
    elif kr["kind"] in ("hggroup", "patch") and kr.get("polys"):
        v = np.concatenate([p[0 if which == "xlim" else 1] for p in kr["polys"]])
    elif kr["kind"] == "hggroup" and kr.get("lines"):
        v = np.concatenate([g.rec[s]["x" if which == "xlim" else "y"] for s in kr["lines"]])
    elif kr["kind"] == "text":
        return (np.inf, -np.inf)
    else:
        return None
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.inf, -np.inf)
    return (float(v.min()), float(v.max()))


def _lim_fn(which):
    def f(I, a, nout):
        g = _gs(I)
        _check_args(a, which)
        ax, a = _axes_arg(g, a)
        ax = g.axes() if ax is None else ax
        r = g.rec[ax]
        if which == "zlim":
            raise Unsupported("zlim: three-dimensional axes", "plot")
        if not a:
            lim = _auto_limits(g, ax, which)
            if nout == 0:
                return []
            if lim is None:
                raise Unsupported(f"{which} with an output: the limits of an axes whose limits are automatic come from Octave's graphics "
                                  "toolkit (use axis tight or set the limits first)", "plot")
            return [ret(np.array([[lim[0], lim[1]]]))]
        arg = a[0]
        if nout > 0:
            if isinstance(arg, str) and arg.lower() == "mode":
                return [("manual" if r[which] is not None else "auto")]
            raise Unsupported(f"{which} with arguments and an output", "plot")
        if isinstance(arg, str):
            if arg.lower() == "auto":
                r[which] = None
            elif arg.lower() == "manual":
                if r[which] is None:
                    r[which] = _auto_limits(g, ax, which) or ("unknown",)
            elif arg.lower() != "mode":
                pass
            return []
        v = np.asarray(arg, float) if _is_num(arg) else None
        if v is None or v.size != 2:
            raise MatlabError(f"{which}: LIMITS must be a 2-element vector")
        v = v.ravel()
        if v[0] >= v[1]:
            raise MatlabError(f"{which}: axis limits must be increasing")
        r[which] = (float(v[0]), float(v[1]))
        r["decorated"] = True
        return []
    return f


BUILTINS["xlim"] = _lim_fn("xlim")
BUILTINS["ylim"] = _lim_fn("ylim")
BUILTINS["zlim"] = _lim_fn("zlim")
for _w in ("xlim", "ylim"):
    pass


def _key_of(which):
    return which


@bi("axis")
def _axis(I, a, nout):
    g = _gs(I)
    _check_args(a, "axis")
    ax, a = _axes_arg(g, a)
    ax = g.axes() if ax is None else ax
    r = g.rec[ax]
    if not a:
        if nout > 0:
            xl, yl = _auto_limits(g, ax, "xlim"), _auto_limits(g, ax, "ylim")
            if xl is None or yl is None:
                raise Unsupported("axis with an output: the limits of an axes whose limits are automatic come from Octave's graphics "
                                  "toolkit (use axis tight or set the limits first)", "plot")
            return [ret(np.array([[xl[0], xl[1], yl[0], yl[1]]]))]
        r["xlim"] = r["ylim"] = None
        return []
    _no_output(nout, "axis")
    for opt in a:
        if isinstance(opt, str):
            o = opt.lower()
            if o == "tight":
                r["xlim"] = r["ylim"] = None
                r["limmethod"] = "tight"
            elif o == "padded":
                r["xlim"] = r["ylim"] = None
                r["limmethod"] = "padded"
            elif o == "auto":
                r["xlim"] = r["ylim"] = None
            elif o in ("xy", "ij"):
                r["ydir"] = "normal" if o == "xy" else "reverse"
            elif o == "manual":
                for w in ("xlim", "ylim"):
                    if r[w] is None:
                        r[w] = _auto_limits(g, ax, w) or ("unknown",)
            elif o in ("on", "off"):
                r["p"]["visible"] = o
                if o == "off":
                    _unr(r, "axis off (the axes is hidden; pydyn does not hide axes)")
            else:
                _unr(r, f"axis {opt}")
        elif _is_num(opt):
            v = np.asarray(opt, float).ravel()
            if v.size not in (2, 4, 6, 8) or not (np.asarray(opt).ndim <= 2):
                raise MatlabError("axis: LIMITS vector must have 2, 4, 6, or 8 elements")
            for i in range(0, v.size, 2):
                if v[i] >= v[i + 1]:
                    raise MatlabError(f"axis: LIMITS({i + 1}) must be less than LIMITS({i + 2})")
            r["xlim"] = (float(v[0]), float(v[1]))
            if v.size > 3:
                r["ylim"] = (float(v[2]), float(v[3]))
            if v.size > 4:
                _unr(r, "axis with z or colour limits")
        else:
            raise MatlabError("axis: expecting no args, or a numeric vector with 2, 4, 6, or 8 elements")
    r["decorated"] = True
    return []


@bi("colormap", "caxis", "view", "daspect", "pbaspect")
def _axis_like(I, a, nout):
    _no_output(nout, "colormap")
    _check_args(a, "colormap")
    g = _gs(I)
    ax = g.axes()
    _unr(g.rec[ax], "colormap/caxis/view/daspect/pbaspect (not modelled)")
    return []


def _grid(I, a, nout):
    _no_output(nout, "grid")
    g = _gs(I)
    _check_args(a, "grid")
    ax, a = _axes_arg(g, a)
    ax = g.axes() if ax is None else ax
    r = g.rec[ax]
    if len(a) > 2:
        raise MatlabError("Invalid call to grid")
    if not a:
        r["grid"] = not r["grid"]
        if not r["grid"]:
            r["minorgrid"] = False
    else:
        s = a[0]
        if not isinstance(s, str):
            raise MatlabError("grid: argument 1 must be an axis handle or a string")
        s = s.lower()
        if s == "off":
            r["grid"] = False
            r["minorgrid"] = False
        elif s == "on":
            r["grid"] = True
            r["minorgrid"] = r["xscale"] == "log" and r["yscale"] == "log" if False else False
        elif s == "minor":
            if len(a) == 2 and isinstance(a[1], str) and a[1].lower() in ("on", "off"):
                r["minorgrid"] = a[1].lower() == "on"
            elif len(a) == 1:
                r["minorgrid"] = not r["minorgrid"]
            else:
                raise MatlabError("Invalid call to grid")
        else:
            raise MatlabError("Invalid call to grid")
    r["decorated"] = True
    return []


BUILTINS["grid"] = _grid


@bi("box")
def _box(I, a, nout):
    _no_output(nout, "box")
    g = _gs(I)
    _check_args(a, "box")
    ax, a = _axes_arg(g, a)
    ax = g.axes() if ax is None else ax
    r = g.rec[ax]
    if not a:
        r["box"] = not r["box"]
    elif isinstance(a[0], str) and a[0].lower() in ("on", "off"):
        r["box"] = a[0].lower() == "on"
    else:
        raise MatlabError("Invalid call to box")
    return []


@bi("xticks", "yticks")
def _ticks_unavailable(I, a, nout):
    raise Unsupported("xticks/yticks: set the XTick property with set(gca, ...) instead", "plot")


@bi("shading", "orient", "movegui", "uistack", "linkaxes", "set_legend", "drawnow", "pause", "refresh")
def _gfx_noop(I, a, nout):
    _no_output(nout, "graphics call")
    _check_args(a, "graphics call")
    g = _peek(I)
    if g.figs:
        pass
    return []


# ------------------------------------------------------------------------------------------------ handles: set / get
def _handles_of(g, v, who):
    if not isinstance(v, (np.ndarray,) + _SCAL):
        raise MatlabError(f"{who}: invalid handle")
    arr = np.asarray(v, float)
    if arr.size == 0 or not all(_is_handle(g, x) for x in arr.ravel()):
        raise MatlabError(f"{who}: invalid handle (= {float(arr.ravel()[0]) if arr.size else '[]'})")
    return arr


def _record_of(g, x):
    x = float(x)
    if x in g.figs:
        return g.figs[int(x)]
    return g.rec.get(x)


@bi("set")
def _set(I, a, nout):
    _no_output(nout, "set")
    g = _gs(I)
    _check_args(a, "set")
    if not a:
        raise MatlabError("Invalid call to set")
    hs = _handles_of(g, a[0], "set")
    rest = list(a[1:])
    if len(rest) == 1 and isinstance(rest[0], Struct):
        flat = []
        for k, v in rest[0].items():
            flat += [k, v]
        rest = flat
    if len(rest) == 1 and isinstance(rest[0], Cell):
        raise Unsupported("set with a cell of properties", "plot")
    if len(rest) % 2:
        raise MatlabError("set: invalid parameter/value pair arguments")
    for x in hs.ravel():
        if float(x) == 0.0:
            g.root_unrenderable = "set(0, ...): root properties and default values (pydyn does not apply them)"
            continue
        rec = _record_of(g, x)
        for i in range(0, len(rest), 2):
            if not isinstance(rest[i], str):
                raise MatlabError("set: invalid parameter/value pair arguments")
            _apply_prop(g, float(x), rec, rest[i], rest[i + 1])
    return []


def _dseries_free(v):
    return v


def _getprop(g, h, rec, key, name):
    kind = rec["kind"]
    p = rec.get("p", {})
    if key == "type":
        return "legend" if False else ("figure" if kind == "figure" else ("axes" if kind == "axes" else kind))
    if key == "parent":
        return np.float64(g.objs[h][1]) if h in g.objs else np.float64(0)
    if key == "tag":
        return p.get("tag", "")
    if kind == "figure":
        if key == "number":
            return np.float64(h)
        if key == "name":
            return p.get("name", "")
        if key == "currentaxes":
            return rec["cur"] if rec["cur"] is not None else np.zeros((0, 0))
        if key == "children":
            hs = [x for x in rec["axes"] if x in g.objs]
            return ret(np.array(hs[::-1], float).reshape(-1, 1)) if hs else np.zeros((0, 1))
        if key in p:
            return p[key]
        raise Unsupported(f"get(figure, '{name}'): pydyn has no value for this property", "plot")
    if kind == "axes" and not rec.get("is_legend"):
        if key in ("xlim", "ylim"):
            lim = _auto_limits(g, h, key)
            if lim is None:
                raise Unsupported(f"get(axes, '{name}'): the limits of an axes whose limits are automatic come from Octave's graphics "
                                  "toolkit (use axis tight or set the limits first)", "plot")
            return ret(np.array([[lim[0], lim[1]]]))
        if key == "children":
            hs = [x for x in rec["kids"] if x in g.objs]
            return ret(np.array(hs[::-1], float).reshape(-1, 1)) if hs else np.zeros((0, 1))
        if key in ("title", "xlabel", "ylabel", "zlabel"):
            if rec[key] is None:
                rec[key] = g.new_obj("text", h, string="", role=key)
            return rec[key]
        if key == "nextplot":
            return rec["nextplot"]
        if key == "box":
            return "on" if rec["box"] else "off"
        if key in ("xgrid", "ygrid"):
            return "on" if rec["grid"] else "off"
        if key in ("xscale", "yscale", "xdir", "ydir"):
            return rec[key]
        if key == "xlimmode":
            return "manual" if rec["xlim"] is not None else "auto"
        if key == "ylimmode":
            return "manual" if rec["ylim"] is not None else "auto"
        if key == "colororder":
            return ret(np.array(rec["colororder"] or COLOR_ORDER, float))
        if key in p:
            return p[key]
        raise Unsupported(f"get(axes, '{name}'): pydyn has no value for this property", "plot")
    if kind == "line":
        if key == "xdata":
            return ret(rec["x"].reshape(1, -1))
        if key == "ydata":
            return ret(rec["y"].reshape(1, -1))
        if key == "color":
            c = color_value(p["color"]) if "color" in p and color_value(p["color"]) is not None else rec["color"]
            return ret(np.array([c], float))
        if key in ("linestyle", "marker", "linewidth", "markersize"):
            v = p.get(key, rec[key])
            return np.float64(v) if isinstance(v, (float, int)) else v
        if key == "displayname":
            return p.get("displayname", "")
        if key in p:
            return p[key]
        raise Unsupported(f"get(line, '{name}'): pydyn has no value for this property", "plot")
    if kind == "text":
        if key == "string":
            return rec["string"] if rec.get("string") is not None else ""
        if key in p:
            return p[key]
        raise Unsupported(f"get(text, '{name}'): pydyn has no value for this property", "plot")
    if rec.get("is_legend"):
        if key == "string":
            return Cell(list(rec["labels"]), (len(rec["labels"]), 1))
        if key == "location":
            return rec["location"]
        if key == "box":
            return "on" if rec["box"] else "off"
        raise Unsupported(f"get(legend, '{name}'): pydyn has no value for this property", "plot")
    if key in ("xdata", "ydata") and rec.get("xdata") is not None:
        return ret((rec["xdata"] if key == "xdata" else rec["ydata"]).reshape(1, -1))
    if key in p:
        return p[key]
    raise Unsupported(f"get({kind}, '{name}'): pydyn has no value for this property", "plot")


@bi("get")
def _get(I, a, nout):
    g = _gs(I)
    _check_args(a, "get")
    if len(a) != 2 or not isinstance(a[1], str):
        raise Unsupported("get with other than (handle, 'property')", "plot")
    h = _handles_of(g, a[0], "get")
    key = a[1].lower()
    if h.size != 1:
        if key != "type":
            raise Unsupported(f"get(h, '{a[1]}') of several handles", "plot")
        return [Cell([("root" if float(x) == 0.0 else "figure" if float(x) in g.figs else
                       g.rec[float(x)]["kind"]) for x in h.ravel()], (h.size, 1))]
    x = float(h.ravel()[0])
    if x == 0.0:
        if key == "type":
            return ["root"]
        if key == "currentfigure":
            return [np.float64(g.cur_fig)] if g.cur_fig is not None else [np.zeros((0, 0))]
        raise Unsupported(f"get(0, '{a[1]}'): pydyn keeps no root properties", "plot")
    rec = _record_of(g, x)
    if rec.get("is_legend") and key == "type":
        return ["axes"]
    return [_getprop(g, x, rec, key, a[1])]


@bi("ishandle", "ishghandle")
def _ishandle(I, a, nout):
    g = _peek(I)
    if len(a) != 1:
        raise MatlabError("Invalid call to ishandle")
    v = a[0]
    if isinstance(v, (str, Cell)) or not isinstance(v, (np.ndarray,) + _SCAL):
        return [np.bool_(False)]
    arr = np.asarray(v, float)
    out = np.array([_is_handle(g, x) for x in arr.ravel()], dtype=bool).reshape(arr.shape, order="C")
    return [ret(out) if out.ndim == 2 else out]


@bi("isfigure")
def _isfigure(I, a, nout):
    g = _peek(I)
    v = a[0]
    if isinstance(v, (str, Cell)) or not isinstance(v, (np.ndarray,) + _SCAL):
        return [np.bool_(False)]
    arr = np.asarray(v, float)
    out = np.array([x in g.figs for x in arr.ravel()], dtype=bool).reshape(arr.shape)
    return [ret(out)]


@bi("isaxes")
def _isaxes(I, a, nout):
    g = _peek(I)
    v = a[0]
    if isinstance(v, (str, Cell)) or not isinstance(v, (np.ndarray,) + _SCAL):
        return [np.bool_(False)]
    arr = np.asarray(v, float)
    out = np.array([x in g.objs and g.objs[x][0] == "axes" for x in arr.ravel()], dtype=bool).reshape(arr.shape)
    return [ret(out)]


# ------------------------------------------------------------------------------------------------ writing images
_DEV_SUFFIX = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "svg": "svg", "pdf": "pdf", "eps": "eps", "eps2": "eps", "epsc": "eps",
               "epsc2": "eps", "ps": "ps", "ps2": "ps", "psc": "ps", "psc2": "ps"}
#: devices written as black and white (Octave's ``-deps`` and ``-dps`` print in monochrome)
_MONO = {"eps", "eps2", "ps", "ps2"}
_DEV_MPL = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "svg": "svg", "pdf": "pdf", "eps": "eps", "eps2": "eps", "epsc": "eps",
            "epsc2": "eps", "ps": "ps", "ps2": "ps", "psc": "ps", "psc2": "ps"}


def _mpl_missing():
    try:
        import matplotlib  # noqa: F401
        return False
    except ImportError:
        return True


def _image_target(I, name, what):
    """The path inside the .mod file's folder for an image: (base, path); the sandbox rules of ``save``/``copyfile``."""
    s = getattr(I, "session", None)
    if s is None or not hasattr(s, "_folder_path"):
        raise Unsupported(f"{what}: there is no .mod file folder to write into here", "file")
    base, path = s._folder_path(name, what)
    return s, base, path


def write_figure_file(I, fig_n, name, device, dpi=None, mono=None, what="print"):
    """Write figure ``fig_n`` to ``name`` (relative to the .mod file's folder) as ``device``; the sandbox rule: inside the folder,
    never over a file pydyn.dynare() did not write."""
    g = _gs(I)
    if device not in _DEV_MPL:
        raise Unsupported(f"{what}: the output format {device!r} is not supported (supported: png, jpeg, svg, pdf, eps, epsc, ps, psc)", "plot")
    if _mpl_missing():
        raise Unsupported(f"{what}: writing images needs matplotlib, which is not installed (pip install pydyn[plot])", "plot")
    s, base, path = _image_target(I, name, what)
    if not path.parent.is_dir():
        raise MatlabError(f"print: directory {path.parent.relative_to(base).as_posix()} does not exist")
    if path.exists():
        ok, _, _, _ = s._written_by_pydyn(base, path)
        if not ok:
            raise Unsupported(f"{what}: {path.relative_to(base).as_posix()} exists and was not written by pydyn.dynare() (or was changed "
                              "since); it is not overwritten", "file")
    from . import mlgfx_render as R
    mf = R.render_figure(g, fig_n, mono=(device in _MONO) if mono is None else mono)
    try:
        R.save(mf, path, _DEV_MPL[device], dpi)
    finally:
        R.close(mf)
    s.gfx.ledger.record(path)
    s.gfx.written.append(str(path))


def _print_args(I, a, who="print"):
    """``__print_parse_opts__.m`` for the options pydyn honours: (figure number, name, device, dpi)."""
    g = _gs(I)
    _check_args(a, who)
    a = list(a)
    fig = g.cur_fig
    if a and not isinstance(a[0], str) and _is_num(a[0]):
        h = _scalar(a[0])
        if h is not None and h in g.figs:
            fig = int(h)
            a = a[1:]
        else:
            raise MatlabError("print: first argument must be string or figure handle")
    name, device, dpi = "", None, None
    color = False
    for arg in a:
        if not isinstance(arg, str):
            if _is_num(arg) and _scalar(arg) in g.figs:
                fig = int(_scalar(arg))
                continue
            raise MatlabError("print: input arguments must be a graphics handle or strings.")
        s = arg.strip()
        if not s:
            continue
        if s in ("-color", "-tight", "-loose", "-vector", "-painters", "-noui", "-portrait", "-landscape", "-svgconvert",
                 "-nosvgconvert", "-opengl", "-image", "-polymerge", "-nopolymerge", "-polymerge-all"):
            if s in ("-landscape", "-portrait", "-opengl", "-image", "-loose"):
                raise Unsupported(f"print: the option {s} (it changes the page or the renderer, which pydyn does not model)", "plot")
            if s == "-color":
                color = True
            continue
        if s in ("-mono", "-solid", "-dashed", "-append", "-RGBImage", "-fillpage", "-bestfit", "-textspecial"):
            raise Unsupported(f"print: the option {s} is not supported", "plot")
        if s.startswith("-d") and len(s) > 2:
            device = s[2:].lower()
        elif s.startswith("-r") and len(s) > 2:
            try:
                dpi = float(s[2:])
            except ValueError:
                raise MatlabError("print: unknown option '%s'" % s) from None
            if dpi <= 0:
                raise Unsupported("print: -r0 (screen resolution)", "plot")
        elif s.startswith("-f") and len(s) > 2:
            try:
                fig = int(float(s[2:]))
            except ValueError:
                raise MatlabError("print: unknown option '%s'" % s) from None
            if fig not in g.figs:
                raise MatlabError("print: no figure to print")
        elif s.startswith("-S") or s.startswith("-F") or s.startswith("-P") or s.startswith("-G") or s.startswith("-debug"):
            raise Unsupported(f"print: the option {s} is not supported", "plot")
        elif s.startswith("-"):
            raise MatlabError(f"print: unknown option '{s}'")
        else:
            name = s
    return fig, name, device, dpi, color


def _do_print(I, fig, name, device, dpi, who="print", color=False):
    g = _gs(I)
    if fig is None or fig not in g.figs:
        raise MatlabError("print: no figure to print")
    if not g.figs[fig]["axes"]:
        raise MatlabError("print: no axes object in figure to print")
    dot = name.rfind(".")
    if device is None:
        device = "psc" if dot < 0 else name[dot + 1:].lower()
    if device == "jpg":
        device = "jpeg"
    if not name:
        raise Unsupported("print without a file name (Octave sends the figure to the printer)", "plot")
    if dot < 0:
        suf = _DEV_SUFFIX.get(device)
        if suf is None:
            raise Unsupported(f"{who}: the output format {device!r} is not supported", "plot")
        name = f"{name}.{suf}"
    write_figure_file(I, fig, name, device, dpi, mono=False if color else None, what=who)


@bi("print")
def _print(I, a, nout):
    if nout:
        raise Unsupported("print with an output (-RGBImage)", "plot")
    g = _gs(I)
    fig, name, device, dpi, color = _print_args(I, a)
    _do_print(I, fig, name, device, dpi, color=color)
    return []


@bi("saveas")
def _saveas(I, a, nout):
    g = _gs(I)
    _check_args(a, "saveas")
    if nout:
        raise MatlabError("saveas: function called with too many outputs")
    if len(a) not in (2, 3):
        raise MatlabError("Invalid call to saveas")
    h = a[0]
    if not (_is_num(h) and np.size(h) == 1 and _is_handle(g, h)) or float(np.asarray(h).ravel()[0]) == 0.0:
        raise MatlabError("saveas: H must be a graphics handle")
    if not isinstance(a[1], str):
        raise MatlabError("saveas: FILENAME must be a string")
    hv = float(np.asarray(h).ravel()[0])
    fig = int(hv) if hv in g.figs else _owner_fig(g, hv)
    filename = a[1]
    base, ext = _splitext(filename)
    if len(a) == 2:
        if not ext:
            ext = ".ofig"
            filename += ext
        fmt = ext[1:]
    else:
        if not isinstance(a[2], str):
            raise MatlabError("saveas: FMT must be a string")
        fmt = a[2] or "ofig"
        if not ext:
            filename += "." + fmt
    fmt = fmt.lower()
    if fmt in ("ofig", "fig", "m", "mfig"):
        raise Unsupported("saveas to a MATLAB/Octave figure file (.fig/.ofig): pydyn cannot write them", "plot")
    _do_print(I, fig, filename, fmt, None, "saveas")
    return []


def _splitext(name):
    """``fileparts``'s extension (the part from the last dot of the last path component)."""
    j = name.rfind("/")
    d = name.rfind(".")
    if d > j:
        return name[:d], name[d:]
    return name, ""


@bi("savefig", "hgsave", "export_fig", "exportgraphics")
def _gfx_write(I, a, nout):
    raise Unsupported("savefig/hgsave/export_fig/exportgraphics: pydyn cannot write MATLAB/Octave figure files, and export_fig and "
                      "exportgraphics are not in Octave 8.4 (use print or saveas)", "plot")


# ------------------------------------------------------------------------------------------------ rendering on request
def render_all(I):
    """{figure number: matplotlib Figure} of the figures of the interpreter's graphics state (``Results.figures()``)."""
    g = _peek(I)
    if not g.figs:
        return {}
    if _mpl_missing():
        raise Unsupported("figures(): matplotlib is not installed (pip install pydyn[plot])", "plot")
    from . import mlgfx_render as R
    return {n: R.render_figure(g, n) for n in sorted(g.figs)}


#: graphics calls that may be written in command syntax (``hold on``, ``close all``)
COMMANDS = ("figure", "close", "hold", "grid", "box", "axis", "clf", "cla", "drawnow", "pause", "legend", "colormap", "shading",
            "orient", "print", "xlim", "ylim")
