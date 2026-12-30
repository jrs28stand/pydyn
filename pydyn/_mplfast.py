# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""matplotlib with less work: many bars as few artists, and tick labels laid out once (imported only when a figure is drawn).

A decomposition figure has one rectangle per component and period: 230 quarters of a model with 40 variables are 9,400, and
matplotlib spends about a millisecond on each when every one is an artist of its own (and draws the hatch pattern again for each).
Here the rectangles of a series are one collection, or two paths where they are hatched: the picture is the same.

``bars``: the replacement of ``Axes.bar`` for a series; ``fills``: of a run of ``Axes.fill`` calls; ``legend``: of ``Axes.legend`` for
axes with such series; ``ticks_once`` and ``fonts_once``: while a figure is laid out and drawn."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.container import Container
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Bbox


class BarSeries(Container):
    """The bars of one series, as they are found in ``Axes.containers``: arrays ``x`` (centres), ``height`` and ``bottom``, the
    ``width``, and ``sample``, a rectangle with their look (for a legend; it is not in the figure).  Its elements are the artists: a
    collection, or the paths of hatched bars."""

    def __new__(cls, artists, **kw):
        return tuple.__new__(cls, artists)

    def __init__(self, artists, x, height, bottom, width, sample, label=None):
        super().__init__(artists, label=label)
        self.x, self.height, self.bottom, self.width, self.sample = x, height, bottom, width, sample


class BarLegend(Legend):
    """A legend that looks for the best place as if every bar were a ``Rectangle``, as with ``Axes.bar`` (matplotlib would look at the
    corners of a collection's polygons one polygon after the other: slow, and another rule)."""

    def _auto_legend_data(self, *args):
        ax = self.parent
        series = [c for c in ax.containers if isinstance(c, BarSeries)]
        own, children = {id(a) for c in series for a in c}, ax._children
        try:
            ax._children = [a for a in children if id(a) not in own]
            boxes, *rest = super()._auto_legend_data(*args)
        finally:
            ax._children = children
        for s in series:
            left = s.x - s.width / 2
            low, right, top = (ax.transData.transform(np.column_stack(xy)) for xy in (
                (left, s.bottom), (left + s.width, s.bottom), (left, s.bottom + s.height)))
            high = np.column_stack([right[:, 0], top[:, 1]])           # (a height of NaN leaves the horizontal place, as in Bbox.transformed)
            boxes = list(boxes) + list(np.stack([low, high], axis=1))
        return (boxes, *rest)


Legend.update_default_handler_map({BarSeries: HandlerPatch(update_func=lambda to, series: to.update_from(series.sample))})


def _one_path(ax, verts, **look):
    """The rectangles ``verts`` (n x 4 x 2) as one path.  ``snap``: matplotlib aligns a path of rectangles with the pixels by itself only if
    it is short.  The limits of the axes are left to the caller (matplotlib looks for curves in a path, corner by corner)."""
    v = np.concatenate([verts, verts[:, :1]], axis=1).reshape(-1, 2)
    codes = np.array([Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY], np.uint8)
    p = PathPatch(Path(v, np.tile(codes, len(verts))), snap=True, **look)
    p.set_label("_nolegend_")
    ax.add_artist(p)
    p.set_clip_path(ax.patch)
    return p


def _limits(ax, verts):
    v = verts.reshape(-1, 2)
    v = v[np.isfinite(v).all(axis=1)]
    if len(v):
        ax.update_datalim([v.min(axis=0), v.max(axis=0)])
    ax._request_autoscale_view()


def _collection(ax, verts, **look):
    c = PolyCollection(verts, closed=True, joinstyle="miter", capstyle="butt", **look)
    c.set_label("_nolegend_")
    ax.add_collection(c, autolim=False)
    return c


def bars(ax, x, height, width, bottom, color, hatch=None, label=None, zorder=1, edgecolor=None, linewidth=0.0):
    """``ax.bar(x, height, width, bottom=bottom, ...)``; returns the :class:`BarSeries`."""
    x, height, bottom = (np.asarray(a, float) for a in (x, height, bottom))
    left, right, top = x - width / 2, x - width / 2 + width, bottom + height
    verts = np.stack([np.stack([left, right, right, left], axis=1), np.stack([bottom, bottom, top, top], axis=1)], axis=2)
    edge = "none" if edgecolor is None else edgecolor
    if hatch:       # every other bar in a path of its own: neighbours that touch are drawn one over the other, as single bars are
        artists = [_one_path(ax, verts[k::2], facecolor=color, edgecolor=edge, hatch=hatch, linewidth=linewidth, zorder=zorder)
                   for k in (0, 1) if len(verts) > k]
    else:
        artists = [_collection(ax, verts, facecolors=[to_rgba(color)], edgecolors=edge, linewidths=linewidth, zorder=zorder)]
    if artists:
        artists[0].sticky_edges.y[:] = np.unique(bottom[np.isfinite(bottom)]).tolist()
    _limits(ax, verts)
    sample = Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=edge, linewidth=linewidth, hatch=hatch or None)
    series = BarSeries(artists, x=x, height=height, bottom=bottom, width=width, sample=sample,
                       label=f"_container{len(ax.containers)}" if label is None else label)
    ax.add_container(series)
    return series


def legend(ax, *args, **kw):
    """``ax.legend(...)`` (see :class:`BarLegend`)."""
    got = ax.legend(*args, **kw)
    got.__class__ = BarLegend
    return got


def fills(ax, groups):
    """``ax.fill(x, y, facecolor=colour, hatch=hatch, linewidth=0)`` for many four-cornered polygons that do not overlap, with white
    hatching.  ``groups``: ``{(colour, hatch): [(x, y), ...]}``, each drawn as one path (which has no edges, so the order of
    the polygons does not show)."""
    for (colour, hatch), polygons in groups.items():
        verts = np.array(polygons, float).transpose(0, 2, 1)
        look = dict(edgecolor="white", hatch=hatch) if hatch else dict(edgecolor="none")
        _one_path(ax, verts, facecolor=colour, linewidth=0, zorder=1, **look)
        _limits(ax, verts)


def _nowhere(renderer):
    """The place of the label of an axis that has none."""


@contextmanager
def ticks_once(fig):
    """While it is open, the axes of ``fig`` place their ticks and format the labels once per state (limits, size, resolution):
    matplotlib does it some twenty times per axis for one ``tight_layout`` and one drawing, always with the same outcome.  Nothing
    but the limits, the layout and the resolution may change meanwhile."""
    done = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            place = getattr(axis, "_update_ticks", None)
            if place is None or "_update_ticks" in vars(axis):         # (another matplotlib: as it does it)
                continue

            def once(axis=axis, ax=ax, place=place, last=[None, None]):
                state = (*axis.get_view_interval(), *ax.bbox.bounds, fig.dpi)
                if last[0] != state:
                    last[1] = place()
                    last[0] = state
                return last[1]
            axis._update_ticks = once

            def box(renderer=None, axis=axis, ax=ax, get=axis.get_tightbbox, known={}, **kw):
                """The box around the ticks' labels: several are asked for in one state, to place the title and to lay out the figure."""
                key = (*axis.get_view_interval(), *ax.bbox.bounds, fig.dpi, type(renderer), axis.label.get_text(), *kw.items())
                if key not in known:
                    known.clear()
                    known[key] = get(renderer, **kw)
                return None if known[key] is None else Bbox(known[key].get_points().copy())
            axis.get_tightbbox = box
            if hasattr(axis, "_update_label_position") and not axis.label.get_text():       # no label: nobody asks for its place
                axis._update_label_position = _nowhere
            done.append(axis)
    try:
        yield
    finally:
        for axis in done:
            del axis._update_ticks, axis.get_tightbbox
            vars(axis).pop("_update_label_position", None)


def tight_layout(fig, rect=None):
    """``fig.tight_layout(rect=rect)``, which measures every panel twice where there is a ``rect``: here once."""
    axes = [ax for ax in fig.axes if "get_tightbbox" not in vars(ax)]
    for ax in axes:
        def box(*args, get=ax.get_tightbbox, known={}, **kw):
            key = (len(args), *kw.items())
            if key not in known:
                known[key] = get(*args, **kw)
            return known[key]
        ax.get_tightbbox = box
    try:
        with ticks_once(fig):
            fig.tight_layout(rect=rect)
    finally:
        for ax in axes:
            del ax.get_tightbbox


def _drawing_settings():
    """The rcParams that a layout of text depends on."""
    from matplotlib import rcParams
    return repr([(k, v) for k, v in rcParams.items() if k.startswith(("font.", "text.", "mathtext.", "ps.", "pdf."))])


_LAYOUTS = {"settings": None, "known": {}}


@contextmanager
def fonts_once():
    """While it is open, matplotlib looks for the file of a font once per set of properties, and lays out a piece of text once per
    font, size, resolution and kind of file (it does the first some three thousand times for a page of nine panels, the second eight
    hundred times for its hundred labels).  The rcParams may not change meanwhile."""
    from matplotlib import font_manager
    from matplotlib.text import Text
    manager, was = font_manager.fontManager, {}
    for name in ("_find_fonts_by_props", "findfont"):
        find = getattr(manager, name, None)
        if find is None or name in vars(manager):                    # another matplotlib, or already open
            continue

        def once(prop, fontext="ttf", *args, _find=find, _known={}, **kw):
            try:
                key = (tuple(vars(prop).values()), fontext, args, tuple(kw.items()))
                got = _known.get(key)
            except TypeError:                                          # a name, or properties that cannot be a key
                return _find(prop, fontext, *args, **kw)
            if got is None:
                got = _known[key] = _find(prop, fontext, *args, **kw)
            return list(got) if type(got) is list else got
        was[name] = once
        setattr(manager, name, once)
    settings = _drawing_settings()
    if _LAYOUTS["settings"] != settings or len(_LAYOUTS["known"]) > 20000:
        _LAYOUTS.update(settings=settings, known={})
    known, lay_out = _LAYOUTS["known"], Text._get_layout

    def layout(self, renderer):
        text = self._text
        if type(self) is not Text or not text.isascii() or "$" in text or self._wrap or self._usetex:
            return lay_out(self, renderer)
        # (every attribute of a Text that can move or resize it: what is not in the instance yet cannot matter either)
        look = {k: v for k, v in vars(self).items() if k in _LAYOUT_OF}
        try:
            key = (type(renderer), self.figure.dpi, getattr(renderer, "dpi", None), tuple(vars(self._fontproperties).values()),
                   *look.items())
            got = known.get(key)
        except (TypeError, AttributeError):
            return lay_out(self, renderer)
        if got is None:
            got = known[key] = lay_out(self, renderer)
        return got
    patched = lay_out.__name__ == "_get_layout"
    if patched:
        Text._get_layout = layout
    try:
        yield
    finally:
        if patched:
            Text._get_layout = lay_out
        for name in was:
            delattr(manager, name)


_LAYOUT_OF = {"_text", "_rotation", "_rotation_mode", "_horizontalalignment", "_verticalalignment", "_multialignment", "_linespacing",
              "_transform_rotates_text", "_parse_math", "_fontfeatures", "_language"}


class Page:
    """A figure whose axes serve for one page after the other: the same grid of panels, each with other lines, areas and titles.  Making
    the axes, their ticks and spines costs more than all they show."""

    def __init__(self, fig, axes):
        self.fig, self.axes = fig, axes
        self.margins = {k: getattr(fig.subplotpars, k) for k in ("left", "right", "bottom", "top", "wspace", "hspace")}

    def blank(self):
        """The axes as they were when they were made."""
        self.fig.subplots_adjust(**self.margins)
        for ax in self.axes:
            if ax.legend_ is not None:
                ax.legend_.remove()
            for artist in list(ax._children):
                artist.remove()
            ax.containers.clear()
            ax.dataLim = type(ax.dataLim).null()
            ax.ignore_existing_data_limits = True
            ax.set_xlim(0, 1, auto=True)
            ax.set_ylim(0, 1, auto=True)
            for text in (ax.title, ax.xaxis.label, ax.yaxis.label):
                text.set_text("")
        return self.fig
