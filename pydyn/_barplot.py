# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""Many bars as few matplotlib artists (imported only when a figure is drawn).

A decomposition figure has one rectangle per component and period: 230 quarters of a model with 40 variables are 9,400, and
matplotlib spends about a millisecond on each when every one is an artist of its own (and draws the hatch pattern again for each).
Here the rectangles of a series are one collection, or two paths where they are hatched: the picture is the same.

``bars``: the replacement of ``Axes.bar`` for a series; ``fills``: of a run of ``Axes.fill`` calls; ``legend``: of ``Axes.legend`` for
axes with such series."""
from __future__ import annotations

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.container import Container
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path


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
            low = ax.transData.transform(np.column_stack([left, s.bottom]))
            high = ax.transData.transform(np.column_stack([left + s.width, s.bottom + s.height]))
            boxes = list(boxes) + list(np.stack([low, high], axis=1))
        return (boxes, *rest)


Legend.update_default_handler_map({BarSeries: HandlerPatch(update_func=lambda to, series: to.update_from(series.sample))})


def _path(verts):
    """One path of all the rectangles ``verts`` (n x 4 x 2)."""
    v = np.concatenate([verts, verts[:, :1]], axis=1).reshape(-1, 2)
    codes = np.array([Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY], np.uint8)
    return Path(v, np.tile(codes, len(verts)))


def _hatched(ax, verts, **look):
    """The rectangles ``verts`` as one path.  ``snap``: matplotlib aligns a path of rectangles with the pixels by itself only if
    it is short.  The limits of the axes are left to the caller (matplotlib looks for curves in a path, corner by corner)."""
    p = PathPatch(_path(verts), snap=True, **look)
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
        artists = [_hatched(ax, verts[k::2], facecolor=color, edgecolor=edge, hatch=hatch, linewidth=linewidth, zorder=zorder)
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


def fills(ax, polygons):
    """``ax.fill(x, y, facecolor=colour, hatch=hatch, linewidth=0)`` for every ``(x, y, colour, hatch)`` of ``polygons`` (four
    corners each, not overlapping), white hatching."""
    verts = np.array([(p[0], p[1]) for p in polygons], float).transpose(0, 2, 1)
    _collection(ax, verts, facecolors=[to_rgba(p[2]) for p in polygons], edgecolors="none", linewidths=0, zorder=1)
    for hatch in dict.fromkeys(p[3] for p in polygons if p[3]):
        _hatched(ax, verts[[p[3] == hatch for p in polygons]], facecolor="none", edgecolor="white", hatch=hatch, linewidth=0, zorder=1)
    _limits(ax, verts)
