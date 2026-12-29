# This file is part of pydyn.
#
# It follows matlab/ms-sbvar/{plot_ms_probabilities,plot_ms_irf,plot_ms_forecast,plot_ms_variance_decomposition,
# plot_ms_variance_decomposition_error_bands,dyn_save_graph}.m and the figures of msstart2.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team),
# and contrib/ms-sbvar/TZcode/MatlabFiles/{fn_imcgraph,fn_foregraph}.m (Copyright (C) 1997-2012 Tao Zha), GPL-3.0-or-later, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The figures of the MS-SBVAR toolbox, on pydyn's figure layer (:mod:`pydyn.gfx`).  ``box`` is the
:class:`pydyn.ms_sbvar.commands.Toolbox` of the command.  Dynare draws them in spite of ``nograph``; pydyn obeys the option."""
from __future__ import annotations

import math

import numpy as np

from ..palettes import series_colours
from ..dynare_bugs import dynare_bug

COLOURS = [(.1, .1, .75), (.8, 0, 0), (1, .7, .25), (1, 1, 0), (.5, 1, .5), (.7, .7, .1), (.5, .6, .2), (.1, .5, .1)]


def _save(box, tag, folder, name, caption, tex_names):
    """``dyn_save_graph.m``: ``<tag>/Output/<folder>/<name>`` as eps (and pdf where asked) and, with ``options_.TeX``, the .tex file."""
    s = box.s
    stem = f"{tag}/Output/{folder}/{name.replace(' ', '_')}"
    tex = s.opt_flag("TeX")
    formats = [f for f in ("eps", "pdf") if s.opt_flag("graph_save_formats." + f) or (f == "eps" and tex)]
    if formats:
        s.gfx.saveas(stem, formats)
    if tex:
        text = "" if dynare_bug("ms-tex-begin-figure", box.rep, s.model) else "\\begin{figure}\n"
        text += "".join("\\psfrag{%s}[1][][0.5][0]{%s}\n" % p for p in tex_names)
        text += "\\centering \n\\includegraphics[width=0.8\\textwidth]{%s}\n" % stem
        text += "\\caption{%s}" % caption + "\\label{Fig:%s}\n\\end{figure}\n\n%% End of TeX file.\n" % stem
        box.write(stem + ".tex", text)


def _tex_names(box, exo=True):
    m = box.s.M_
    out = []
    for names, tex in (("endo_names", "endo_names_tex"), ("exo_names", "exo_names_tex"))[:2 if exo else 1]:
        a, b = m.get(names), m.get(tex)
        if a is not None and b is not None and hasattr(a, "items") and hasattr(b, "items") and not callable(a.items):
            out += [(x, t) for x, t in zip(a.items, b.items) if isinstance(t, str) and t]
    return out


def marginal_probabilities(p, sizes):
    """``iterate_chain``: from the probabilities of the combinations of regimes (the last chain runs fastest) those of each chain."""
    a = p.reshape((len(p), *sizes))
    return [a.sum(axis=tuple(j + 1 for j in range(len(sizes)) if j != i)) for i in range(len(sizes))]


def probabilities(box, p, sizes, tag):
    if not box.s.fig_on():
        return
    gfx = box.s.gfx
    for i, chain in enumerate(marginal_probabilities(p, sizes), 1):
        name = f"MS-Probabilities, Chain {i}"
        gfx.figure(name)
        gfx.plot(None, chain, LineWidth=1.2)
        gfx.legend([f"Regime {j + 1}" for j in range(chain.shape[1])])
        gfx.title(f"Chain {i}")
        gfx.ylim([0, 1.0])
        _save(box, tag, "Probabilities", f"MS-Probabilities-Chain-{i}", name, [])


def _suffix(box, regime):
    """The part of a figure's file name that tells the regimes apart."""
    s = box.s
    saved = s.opt_flag("TeX") or any(s.opt_flag("graph_save_formats." + f) for f in ("eps", "pdf"))
    if regime is None or not saved or dynare_bug("ms-regime-figures-overwritten", box.rep, s.model):
        return ""
    return f"-regime-{int(regime) + 1}"


def _panels(box, data, title, tag, folder, word, only=()):
    """One figure per block of ``nvar`` columns, one panel per column, one line per percentile."""
    s, gfx = box.s, box.s.gfx
    if not s.fig_on() and s.opt_flag("noprint"):
        return
    names = box.labels()
    n = len(names)
    bands = data if data.ndim == 3 else data[None]
    side = math.ceil(math.sqrt(n))
    tex = _tex_names(box)
    for j, shock in enumerate(names):
        show = [k for k in range(n) if not only or names[k] in only]
        for k in show:
            box.say(f"{names[k]} {word} {shock}")
        if not s.fig_on():
            continue
        gfx.figure(title)
        for k in show:
            gfx.subplot(side, side, k + 1)
            for b in bands:
                gfx.plot(None, b[:, j * n + k])
            gfx.title(f"{names[k]} {word} {shock}")
        _save(box, tag, folder, f"{title} {shock}", f"{title} {shock}", tex)


def irf(box, data, title, tag, only=()):
    _panels(box, data, title, tag, "IRF", "shock from", only)


def forecast(box, data, title, tag, regime=None):
    s, gfx = box.s, box.s.gfx
    if not s.fig_on():
        return
    names = box.labels()
    bands = data if data.ndim == 3 else data[None]
    tex, wide = _tex_names(box, False), data.ndim == 3
    middle = math.ceil(len(bands) / 2) - 1
    end = _suffix(box, regime)
    label = f"MS (1) {title}" if len(names) > 4 else title
    gfx.figure(label)
    page = 1
    for j, v in enumerate(names):
        if j and j % 4 == 0:
            label = f"MS ({page}) {title}"
            _save(box, tag, "Forecast", f"MS-forecast-{page}{end}", label, tex)
            page += 1
            gfx.figure(label)
        gfx.subplot(2, 2, j % 4 + 1)
        for i, b in enumerate(bands):
            gfx.plot(None, b[:, j], **(dict(LineWidth=1.5 if i == middle else 1.1) if wide else {}))
        gfx.title(v)
    _save(box, tag, "Forecast", f"MS-forecast-{page}{end}", label, tex)


def variance_decomposition(box, data, title, tag, regime=None):
    if data.ndim == 3:
        _panels(box, data, title, tag, "Variance_Decomposition", "contribution to")
        return
    from ..matlab import MatlabError
    s, gfx = box.s, box.s.gfx
    n = len(box.names())
    if n > len(COLOURS) and dynare_bug("ms-variance-colours", box.rep, s.model):
        raise MatlabError(f"colors(9,_): out of bound 8 (dimensions are 8x3) (plot_ms_variance_decomposition.m has colours for eight variables, "
                          f"the model has {n}; the results are in {tag}/Variance_Decomposition)")
    if not s.fig_on():
        return
    names, colours, hatches = box.labels(), series_colours(n, COLOURS), [{}] * n
    scheme = s._palette_scheme()
    if scheme.changed:
        keys = [str(k) for k in box.names()]
        got = scheme.assign(keys, base=lambda k: series_colours(k, COLOURS), hatch_from=0)
        colours = [got[k][0] for k in keys]
        hatches = [{"hatch": got[k][1]} if got[k][1] else {} for k in keys]
    gfx.figure(title)
    T = len(data)
    for i, v in enumerate(names):
        gfx.subplot(n, 1, i + 1)
        top = np.cumsum(data[:, i * n:(i + 1) * n], axis=1)
        low = np.column_stack([np.zeros(T), top[:, :-1]])
        for t in range(T):
            for j in range(n):
                gfx.fill([t + 1.0, t + 1.0, t + 2.0, t + 2.0], [low[t, j], top[t, j], top[t, j], low[t, j]], colours[j], **hatches[j])
        if i == n - 1:
            gfx.legend(names)
        gfx.xlim([1.0, T + 1.0])
        gfx.ylim([0, 1])
        gfx.title(v)
    end = _suffix(box, regime)
    _save(box, tag, "Variance_Decomposition", "MS-Variance-Decomposition" + end, "Variance decomposition", _tex_names(box, False))


# ------------------------------------------------------------------------------------------------ the sbvar command: drawn, never saved
def sbvar_data(box, by_period, names, freq):
    if not box.s.fig_on():
        return
    gfx, x = box.s.gfx, by_period[0, 0] + (by_period[0, 1] + np.arange(len(by_period)) - 1) / freq
    for i, v in enumerate(names):
        gfx.figure("")
        gfx.plot(x, by_period[:, 2 + i] / 100)
        gfx.xlabel(v)


def sbvar_irf(box, imf, names, on):
    """``fn_imcgraph.m``: rows: responses, columns: shocks."""
    if not on or not box.s.fig_on():
        return
    gfx, n, x = box.s.gfx, len(names), np.arange(1.0, len(imf) + 1)
    gfx.figure("")
    for i in range(n):
        low, high = min(imf[:, j * n + i].min() for j in range(n)), max(imf[:, j * n + i].max() for j in range(n))
        for j in range(n):
            gfx.subplot(n, n, i * n + j + 1)
            gfx.plot(x, imf[:, j * n + i])
            gfx.plot(x, np.zeros(len(x)), "r:")
            gfx.axis([1, len(x), low, high])
            if i == 0:
                gfx.title(names[j])
            if j == 0:
                gfx.ylabel(names[i])


def sbvar_forecast(box, both, actual, names, freq, label, on):
    """``fn_foregraph.m``: annual growth rates, the forecast dashed."""
    if not on or not box.s.fig_on():
        return
    gfx, n = box.s.gfx, len(names)
    gfx.figure("")
    for i, v in enumerate(names):
        gfx.subplot(n, 1, i + 1)
        gfx.plot(actual[:, 0] + actual[:, 1] / freq, actual[:, 2 + i] / 100)
        gfx.plot(both[:, 0] + both[:, 1] / freq, both[:, 2 + i] / 100, "--")
        if both[0, 1] == 0:
            gfx.set_xlim([both[0, 0], both[-1, 0]])
        if i == 0:
            gfx.title(label)
        elif i == n - 1:
            gfx.xlabel("unconditional")
        gfx.ylabel(v)
