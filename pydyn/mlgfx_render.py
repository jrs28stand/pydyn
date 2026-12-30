# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""matplotlib figures from the record of MATLAB graphics calls (:mod:`pydyn.mlgfx`).

Imported only when something needs a figure (``print``/``saveas`` of .mod code, ``Results.figures()``): matplotlib is not imported
before.  A figure is built with matplotlib's object-oriented API (``Figure`` + the Agg canvas, no ``pyplot``: nothing is registered
globally, nothing is shown), following the convention of :mod:`pydyn.gfx`.  What the record cannot reproduce faithfully is refused
(``Unsupported``) with the reason noted when the call was recorded: nothing is guessed.

Mapping notes (the figures are not meant to match Octave's pixel for pixel): Octave line widths (default 0.5) are drawn twice as wide
in points; marker, line style and colour are Octave's; ``axis tight`` and manual limits are applied, automatic limits are
matplotlib's; tick positions are matplotlib's except where the code sets them."""
from __future__ import annotations

import numpy as np
from .dynare_bugs import dynare_bug

from .matlab import Unsupported

_MARK = {"+": "+", "o": "o", "*": (6, 2, 0), ".": ".", "x": "x", "s": "s", "square": "s", "d": "D", "diamond": "D", "^": "^", "v": "v",
         ">": ">", "<": "<", "p": "*", "pentagram": "*", "h": "H", "hexagram": "H", "|": "|", "_": "_", "none": ""}
_LS = {"-": "-", "--": "--", ":": ":", "-.": "-.", "none": "none"}
_LOC = {"northeast": "upper right", "northwest": "upper left", "southeast": "lower right", "southwest": "lower left",
        "north": "upper center", "south": "lower center", "east": "center right", "west": "center left", "best": "upper right"}
_GREEK = set("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega "
             "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split())
_LW = 2.0                                           # mpl points per Octave line-width unit


def _tex(s):
    """Octave's default text interpreter (TeX subset) as matplotlib mathtext: ``\\eta``, ``_x``, ``^{2}``; other markup is refused."""
    out, buf, i, n = [], [], 0, len(s)

    def flush():
        if buf:
            out.append("".join(buf).replace("$", r"\$"))
            buf.clear()
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n and s[i + 1].isalpha():
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            name = s[i + 1:j]
            if name not in _GREEK:
                raise Unsupported(f"text {s!r}: the TeX markup \\{name} is not rendered by pydyn", "plot")
            flush()
            out.append(f"${chr(92)}{name}$")
            i = j
        elif c in "_^" and i + 1 < n:
            if s[i + 1] == "{":
                j = s.find("}", i + 2)
                if j < 0:
                    buf.append(c)
                    i += 1
                    continue
                body = s[i + 2:j]
                i = j + 1
            else:
                body, i = s[i + 1], i + 2
            if "\\" in body or "{" in body:
                raise Unsupported(f"text {s!r}: nested TeX markup is not rendered by pydyn", "plot")
            flush()
            out.append(f"${c}{{{body}}}$".replace("$$", ""))
        else:
            buf.append(c)
            i += 1
    flush()
    res = "".join(out)
    return res.replace("$$", "")


def _text(rec):
    s = rec.get("string")
    if s is None:
        raise Unsupported("a text object whose string is not text", "plot")
    interp = str(rec["p"].get("interpreter", "tex")).lower()
    if interp == "latex":
        raise Unsupported(f"text {s!r}: the latex interpreter is not rendered by pydyn", "plot")
    return s if interp == "none" else _tex(s)


def _gray(c):
    g = 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    return (g, g, g)


def _val(rec, key, default=None):
    p = rec.get("p", {})
    return p[key] if key in p else rec.get(key, default)


def _check(g, n):
    f = g.figs[n]
    why = g.root_unrenderable or f.get("unrenderable") or f["p"] and None
    for src in [f] + [g.rec[h] for h in f["axes"] if h in g.rec]:
        if src.get("unrenderable"):
            why = src["unrenderable"]
            break
        kids = list(src.get("kids", [])) if src is not f else []
        for k in kids:
            if k in g.rec and g.rec[k].get("unrenderable"):
                why = g.rec[k]["unrenderable"]
                break
        for key in ("title", "xlabel", "ylabel", "legend"):
            h = src.get(key) if src is not f else None
            if h is not None and h in g.rec and g.rec[h].get("unrenderable"):
                why = g.rec[h]["unrenderable"]
        if why:
            break
    if why:
        raise Unsupported(f"figure {n} cannot be rendered faithfully: {why}", "plot")


def render_figure(g, n, mono=False):
    """The matplotlib ``Figure`` of figure ``n`` of the graphics state ``g``."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon
    from matplotlib.ticker import MaxNLocator
    from . import mlgfx as G

    _check(g, n)
    f = g.figs[n]
    col = (lambda c: _gray(c) if (mono and not isinstance(c, str)) else c)
    size = (5.6, 4.2)
    pos = f["p"].get("position")
    if pos is not None and str(f["p"].get("units", "pixels")).lower() == "pixels":
        a = np.asarray(pos, float).ravel()
        size = (max(a[2], 1.0) / 100.0, max(a[3], 1.0) / 100.0)
    elif pos is not None:
        raise Unsupported(f"figure {n}: Position in units other than pixels", "plot")
    bg = f["p"].get("color")
    fig = Figure(figsize=size, dpi=100, facecolor=col(G.color_value(bg)) if bg is not None and G.color_value(bg) else "white")
    FigureCanvasAgg(fig)
    fig.set_label(str(f["p"].get("name", "")))
    fig.pydyn_number = n
    explicit = any(g.rec[h]["cells"] is None for h in f["axes"] if h in g.rec) or any(g.rec[h]["position"] for h in f["axes"] if h in g.rec)
    if f["axes"] and not explicit:
        fig.set_layout_engine("constrained")
    grids = {}
    for h in f["axes"]:
        r = g.rec[h]
        if r["position"] is not None:
            ax = fig.add_axes(list(r["position"]))
        elif r["cells"] is None:
            ax = fig.add_axes([0.13, 0.11, 0.775, 0.815])
        else:
            m, nn, r0, c0, r1, c1 = r["cells"]
            gs = grids.setdefault((m, nn), fig.add_gridspec(m, nn))
            ax = fig.add_subplot(gs[r0:r1 + 1, c0:c1 + 1])
        _draw_axes(g, h, r, ax, col, Polygon, MaxNLocator, mono)
    sup = f.get("suptitle")
    if sup is not None:
        fig.suptitle(_text(sup), **_text_kw(sup, col))
    return fig


def _text_kw(rec, col):
    kw = {}
    p = rec["p"]
    if "fontsize" in p:
        kw["fontsize"] = float(np.asarray(p["fontsize"]).ravel()[0])
    if "fontweight" in p:
        kw["fontweight"] = str(p["fontweight"])
    if "fontname" in p:
        kw["fontname"] = str(p["fontname"])
    if "fontangle" in p:
        kw["fontstyle"] = str(p["fontangle"]).replace("oblique", "italic")
    if "color" in p:
        c = G_color(p["color"])
        if c is not None:
            kw["color"] = col(c)
    if "rotation" in p:
        kw["rotation"] = float(np.asarray(p["rotation"]).ravel()[0])
    return kw


def G_color(v):
    from .mlgfx import color_value
    return color_value(v)


def _draw_axes(g, h, r, ax, col, Polygon, MaxNLocator, mono):
    art = {}
    for k in r["kids"]:
        kr = g.rec[k]
        kind = kr["kind"]
        if kind == "line":
            art[k] = _draw_line(ax, kr, col)
        elif kind in ("patch", "hggroup"):
            if kr.get("lines"):
                a = None
                for s in kr["lines"]:
                    a = _draw_line(ax, g.rec[s], col)
                art[k] = a
            elif kr.get("group_kind") == "scatter":
                art[k] = _draw_scatter(ax, kr, col)
            else:
                art[k] = _draw_polys(ax, kr, col, Polygon)
        elif kind == "text":
            px, py = kr["pos"]
            kw = _text_kw(kr, col)
            ha = str(kr["p"].get("horizontalalignment", "left"))
            va = str(kr["p"].get("verticalalignment", "middle"))
            ax.text(px, py, _text(kr), ha=ha, va={"middle": "center"}.get(va, va), visible=str(kr["p"].get("visible", "on")) == "on", **kw)
    # scales (before limits)
    for w, setter in (("xscale", ax.set_xscale), ("yscale", ax.set_yscale)):
        if r[w] == "log":
            for k in r["kids"]:
                kr = g.rec[k]
                if kr["kind"] == "line":
                    d = kr["x" if w == "xscale" else "y"]
                    if np.any(d[np.isfinite(d)] <= 0):
                        raise Unsupported("a logarithmic axis with non-positive data (Octave drops those points with a warning)", "plot")
            setter("log")
    # limits
    for w, setter, ax_name in (("xlim", ax.set_xlim, "x"), ("ylim", ax.set_ylim, "y")):
        lim = r[w]
        if lim is not None and lim != ("unknown",):
            setter(lim[0], lim[1])
        elif lim is None and r["limmethod"] == "tight":
            from .mlgfx import _auto_limits
            t = _auto_limits(g, h, w)
            if t is not None:
                setter(t[0], t[1])
    if r["xdir"] == "reverse":
        ax.invert_xaxis()
    if r["ydir"] == "reverse":
        ax.invert_yaxis()
    # ticks
    for w, setf, labf, getlim in (("xtick", ax.set_xticks, ax.set_xticklabels, ax.get_xlim), ("ytick", ax.set_yticks, ax.set_yticklabels, ax.get_ylim)):
        if r[w] is not None:
            setf(list(r[w]))
        labs = r[w.replace("tick", "ticklabel")]
        if labs is not None:
            ticks = ax.get_xticks() if w == "xtick" else ax.get_yticks()
            if labs:
                labf([labs[i % len(labs)] for i in range(len(ticks))])
            else:
                labf([])
    if r["xdates"] is not None:
        lo, hi = ax.get_xlim()
        t = [v for v in MaxNLocator(integer=True).tick_values(lo, hi) if lo <= v <= hi and v == int(v)]
        ax.set_xticks(t)
        d = r["xdates"]
        # tick v is observation v (1-based); @dseries/plot.m instead uses the first len(t) dates, whatever the tick positions
        good = [d[int(v) - 1] if 1 <= v <= len(d) else "" for v in t]
        first = list(d[:len(t)])
        ax.set_xticklabels(first if first != good and dynare_bug("dseries-plot-xticks", r.get("xdates_dynare_bug")) else good)
    if r["grid"]:
        ax.grid(True)
        if r["minorgrid"]:
            ax.minorticks_on()
            ax.grid(True, which="minor", alpha=0.4)
    if not r["box"]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    p = r["p"]
    if "fontsize" in p:
        fs = float(np.asarray(p["fontsize"]).ravel()[0])
        ax.tick_params(labelsize=fs)
    if "tickdir" in p:
        ax.tick_params(direction=str(p["tickdir"]).lower())
    if "fontname" in p or "fontweight" in p:
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            if "fontname" in p:
                lab.set_fontname(str(p["fontname"]))
            if "fontweight" in p:
                lab.set_fontweight(str(p["fontweight"]))
    for key, setter in (("title", ax.set_title), ("xlabel", ax.set_xlabel), ("ylabel", ax.set_ylabel)):
        t = r[key]
        if t is not None and g.rec[t].get("string"):
            setter(_text(g.rec[t]), **_text_kw(g.rec[t], col))
    lg = r["legend"]
    if lg is not None:
        lr = g.rec[lg]
        if lr["visible"]:
            loc = lr["location"]
            if loc not in _LOC:
                raise Unsupported(f"legend location {loc!r}", "plot")
            peers = [(art[k], lab) for k, lab in zip(lr["peers"], lr["labels"]) if k in art and art[k] is not None]
            if peers:
                kw = {}
                if lr["fontsize"]:
                    kw["fontsize"] = lr["fontsize"]
                if lr["orientation"] == "horizontal":
                    kw["ncol"] = len(peers)
                ax.legend([a for a, _ in peers], [_tex_label(l) for _, l in peers], loc=_LOC[loc], frameon=lr["box"], framealpha=1.0, **kw)


def _tex_label(s):
    return _tex(s)


def _draw_line(ax, kr, col):
    c = _val(kr, "color")
    c = G_color(c) if not isinstance(c, tuple) else c
    ls = _LS[_val(kr, "linestyle", "-")]
    mk = _MARK[_val(kr, "marker", "none")]
    kw = dict(color=col(c), linestyle=ls, marker=mk if mk != "" else None, linewidth=float(np.asarray(_val(kr, "linewidth", 0.5)).ravel()[0]) * _LW,
              markersize=float(np.asarray(_val(kr, "markersize", 6.0)).ravel()[0]))
    mfc, mec = _val(kr, "markerfacecolor"), _val(kr, "markeredgecolor")
    if mfc is not None:
        kw["markerfacecolor"] = "none" if (isinstance(mfc, str) and mfc.lower() == "none") else (kw["color"] if (isinstance(mfc, str) and mfc.lower() == "auto") else col(G_color(mfc)))
    if mec is not None and G_color(mec) is not None:
        kw["markeredgecolor"] = col(G_color(mec))
    if not _val(kr, "visible", "on") == "on":
        kw["visible"] = False
    (line,) = ax.plot(kr["x"], kr["y"], **{k: v for k, v in kw.items() if v is not None})
    return line


def _many_polys(ax, polys, fc, ec, lw, alpha, visible, Polygon):
    """The bars of a series as one collection: the picture of one patch per bar, without its cost.  Returns a patch for the legend."""
    from matplotlib.collections import PolyCollection
    look = dict(linewidth=lw, alpha=alpha)
    c = PolyCollection([np.column_stack(p) for p in polys], closed=True, facecolors=[fc], edgecolors=[ec], linewidths=lw, alpha=alpha,
                       joinstyle="miter", capstyle="butt", zorder=1)
    c.set_visible(visible)
    ax.add_collection(c, autolim=False)
    sample = Polygon(np.column_stack(polys[0]), closed=True, facecolor=fc, edgecolor=ec, **look)
    sample.set_visible(visible)
    return sample


def _draw_polys(ax, kr, col, Polygon):
    fc = _val(kr, "facecolor")
    ec = _val(kr, "edgecolor")
    fc, ec = (tuple(np.asarray(c, float).ravel()) if isinstance(c, np.ndarray) else c for c in (fc, ec))   # set(h, 'facecolor', [r g b])
    fc = G_color(fc) if not isinstance(fc, tuple) and fc not in (None, "none") and not (isinstance(fc, str) and fc in ("flat", "auto", "interp")) else fc
    if fc in ("flat", "auto", None):
        fc = kr.get("facecolor")
        if isinstance(fc, str) or fc is None:
            fc = (0.0, 0.447, 0.741)
    ec = G_color(ec) if not isinstance(ec, tuple) and ec not in (None, "none") else ec
    lw = float(np.asarray(_val(kr, "linewidth", 0.5)).ravel()[0]) * _LW
    alpha = _val(kr, "facealpha")
    first = None
    polys = kr["polys"]
    if len(polys) > 7 and not kr.get("hatch") and all(np.isfinite(x).all() and np.isfinite(y).all() for x, y in polys):
        first = _many_polys(ax, polys, "none" if fc == "none" else col(fc),
                            "none" if ec == "none" else col(ec if ec not in (None, "auto", "flat") else (0.0, 0.0, 0.0)), lw,
                            None if alpha is None else float(np.asarray(alpha).ravel()[0]), str(_val(kr, "visible", "on")) == "on", Polygon)
        polys = []
    for xs, ys in polys:
        poly = Polygon(np.column_stack([xs, ys]), closed=True, facecolor="none" if fc == "none" else col(fc),
                       edgecolor="none" if ec == "none" else col(ec if ec not in (None, "auto", "flat") else (0.0, 0.0, 0.0)), linewidth=lw,
                       alpha=None if alpha is None else float(np.asarray(alpha).ravel()[0]), hatch=kr.get("hatch"))
        poly.set_visible(str(_val(kr, "visible", "on")) == "on")
        ax.add_patch(poly)
        if first is None:
            first = poly
    if kr["polys"]:
        allx = np.concatenate([p[0] for p in kr["polys"]])
        ally = np.concatenate([p[1] for p in kr["polys"]])
        fx, fy = allx[np.isfinite(allx)], ally[np.isfinite(ally)]      # NaN heights leave x and y of different counts
        if fx.size and fy.size:
            ax.update_datalim([(fx.min(), fy.min()), (fx.max(), fy.max())])
        ax.autoscale_view()
    return first


def _draw_scatter(ax, kr, col):
    c = _val(kr, "color")
    c = c if isinstance(c, tuple) else G_color(c)
    mk = _MARK.get(kr["marker"], "o")
    kw = dict(s=kr["size"], marker=mk)
    if kr["filled"]:
        kw["c"] = [col(c)]
    else:
        kw["facecolors"] = "none"
        kw["edgecolors"] = [col(c)]
    return ax.scatter(kr["xdata"], kr["ydata"], **kw)


def save(fig, path, fmt, dpi=None):
    """Write the figure to ``path`` in matplotlib format ``fmt`` (png, jpg, svg, pdf, eps, ps)."""
    kw = {"format": fmt}
    if dpi:
        kw["dpi"] = dpi
    if fmt == "jpg":
        kw["format"] = "jpeg"
    from ._mplfast import fonts_once, ticks_once
    with fonts_once(), ticks_once(fig):
        fig.savefig(str(path), **kw)


def close(fig):
    """Nothing is registered with pyplot, so there is nothing to release."""
