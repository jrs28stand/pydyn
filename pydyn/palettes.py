# This file is part of pydyn.
#
# :func:`distinguishable_colors` follows matlab/utilities/graphics/distinguishable_colors.m of Dynare 7.2 (Copyright (C) 2010-2011
# Timothy E. Holy; GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Colours of every figure that colours categories (shocks, groups, variables, regimes): see ``docs/PALETTES.md``.

One rule throughout: a colour belongs to an entity (the i-th shock of the model, the i-th group of the block), not to its place in
a figure, and too few colours never stop a run.  Without a chosen list the default list simply goes on (more colours, hatched);
a list the user chose that is too short is used again from the start, hatched, with one :class:`PaletteWarning`.
"""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

import numpy as np

__all__ = ["register", "pin", "unpin", "names", "colours", "show", "PaletteWarning", "distinguishable_colors", "series_colours",
           "calm_colours",
           "PYDYN", "DEFAULT", "HATCHES", "Scheme"]


class PaletteWarning(UserWarning):
    """A chosen colour list is unknown or shorter than the number of categories."""


#: pydyn's own eight (adjacent pairs checked for colour-vision-deficiency separation on the light surface)
PYDYN = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
#: the first colours of the list used when none is chosen: the eight, then four more (beyond, :func:`calm_colours`)
DEFAULT = PYDYN + ["#7a4a12", "#66c7e3", "#8e1f63", "#a9c52f"]
#: the chroma (OKLab) no further default colour exceeds
CHROMA_CAP = 0.125
#: the greys of the decomposition figures ("Initial values"/"All shocks", "Others", the residual)
_NEUTRALS = ("#a3a29d", "#d5d4cf", "#c4c3be")
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
_LINES = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]          # MATLAB's "lines"
_PARULA = ["#352a87", "#0363e1", "#1485d4", "#06a7c6", "#38b99e", "#92bf73", "#d9ba56", "#fcce2e", "#f9fb0e"]
HATCHES = ["////", "....", "xxxx", "\\\\\\\\", "++", "oo"]
#: with the default list, categories from this one on are hatched as well
HATCH_FROM = 12
_NAMED = {"b": "#0000ff", "blue": "#0000ff", "g": "#008000", "green": "#008000", "r": "#ff0000", "red": "#ff0000",
          "c": "#00bfbf", "cyan": "#00ffff", "m": "#bf00bf", "magenta": "#ff00ff", "y": "#bfbf00", "yellow": "#ffff00",
          "k": "#000000", "black": "#000000", "w": "#ffffff", "white": "#ffffff", "grey": "#808080", "gray": "#808080",
          "orange": "#ffa500", "purple": "#800080", "brown": "#a52a2a", "pink": "#ffc0cb"}

_REGISTERED: dict = {}
_PINS: dict = {}
_SAID: dict = {}


def to_rgb(colour):
    """``colour`` (``'#rrggbb'``, a name, a triple in 0..1 or 0..255) as three floats in [0, 1]."""
    if isinstance(colour, str):
        s = colour.strip()
        s = _NAMED.get(s.lower(), s)
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})([0-9a-fA-F]{2})?", s)
        if m:
            return tuple(int(m.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4))
        if re.fullmatch(r"#[0-9a-fA-F]{3}", s):
            return tuple(int(c, 16) / 15 for c in s[1:])
        try:
            from matplotlib.colors import to_rgb as mpl_rgb
            return tuple(float(v) for v in mpl_rgb(s))
        except ImportError:
            raise ValueError(f"unknown colour {colour!r}") from None
    a = np.asarray(colour, float).ravel()
    if a.size not in (3, 4) or not np.all((a >= 0) & (a <= 255)):
        raise ValueError(f"a colour is a name, a hex code or three numbers, not {colour!r}")
    if a[:3].max() > 1:
        a = a / 255
    return tuple(float(v) for v in a[:3])


def _lab(rgb):
    """sRGB (rows in [0, 1]) to CIE L*a*b* (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / [0.95047, 1.0, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def distinguishable_colors(n, taken=()):
    """``n`` RGB triples, each as far (in L*a*b*) as possible from white, from the colours ``taken`` and from those before it."""
    return list(_distinguishable(int(n), tuple(to_rgb(c) for c in taken)))


@lru_cache(maxsize=32)
def _distinguishable(n, taken):
    if n <= 0:
        return ()
    x = np.linspace(0, 1, 30)
    rgb = np.array(np.meshgrid(x, x, x, indexing="ij")).reshape(3, -1, order="F").T
    lab = _lab(rgb)
    nearest = np.full(len(rgb), np.inf)
    for c in _lab(np.array([(1.0, 1.0, 1.0), *taken])):
        nearest = np.minimum(nearest, np.sum((lab - c) ** 2, axis=1))
    out = []
    for _ in range(n):
        i = int(np.argmax(nearest))
        out.append(tuple(float(v) for v in rgb[i]))
        nearest = np.minimum(nearest, np.sum((lab - lab[i]) ** 2, axis=1))
    return tuple(out)


def _linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(rgb):
    """sRGB (rows in [0, 1]) to OKLab."""
    lms = np.cbrt(_linear(rgb) @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376],
                                           [0.0514459929, 0.1073969566, 0.6299787005]]))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


@lru_cache(maxsize=1)
def _calm_candidates():
    """``(rgb, OKLab)`` of the colours of moderate chroma and lightness that sRGB can show."""
    L, C, h = np.meshgrid(np.linspace(0.40, 0.84, 23), np.linspace(0.055, CHROMA_CAP, 8), np.radians(np.arange(0, 360, 4)),
                          indexing="ij")
    lab = np.column_stack([L.ravel(), (C * np.cos(h)).ravel(), (C * np.sin(h)).ravel()])
    lms = (lab @ np.array([[1, 1, 1], [0.3963377774, -0.1055613458, -0.0894841775], [0.2158037573, -0.0638541728, -1.2914855480]])) ** 3
    lin = lms @ np.array([[4.0767416621, -1.2684380046, -0.0041960863], [-3.3077115913, 2.6097574011, -0.7034186147],
                          [0.2309699292, -0.3413193965, 1.7076147010]])
    ok = np.all((lin >= 0) & (lin <= 1), axis=1)
    rgb = np.where(lin[ok] <= 0.0031308, 12.92 * lin[ok], 1.055 * np.maximum(lin[ok], 0) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1), lab[ok]


@lru_cache(maxsize=64)
def _calm(n, taken):
    if n <= 0:
        return ()
    rgb, lab = _calm_candidates()
    nearest = np.full(len(rgb), np.inf)
    for c in _oklab(np.array([to_rgb(v) for v in _NEUTRALS] + list(taken))):
        nearest = np.minimum(nearest, np.sum((lab - c) ** 2, axis=1))
    out = []
    for _ in range(n):
        i = int(np.argmax(nearest))
        out.append(tuple(float(v) for v in rgb[i]))
        nearest = np.minimum(nearest, np.sum((lab - lab[i]) ** 2, axis=1))
    return tuple(out)


def calm_colours(n, taken=()):
    """``n`` RGB triples of moderate chroma, each as far (in OKLab) as possible from the neutral greys, from the colours
    ``taken`` and from those before it."""
    return list(_calm(int(n), tuple(to_rgb(c) for c in taken)))


def series_colours(n, first):
    """``n`` distinct colours that start with the list ``first``."""
    return list(first[:n]) + calm_colours(n - len(first), first)


def _greyish(rgb):
    """Whether a colour can be taken for one of the neutral greys."""
    L, a, b = _oklab(np.array([rgb]))[0]
    return bool(np.hypot(a, b) < 0.03 and 0.45 < L < 0.92)


# ------------------------------------------------------------------------------------------------ lists by name
def register(name, colours):
    """Make ``colours`` (a sequence of colours, an n x 3 matrix, a matplotlib ``ListedColormap`` or a palettable palette) known
    as ``name``."""
    _REGISTERED[str(name)] = _as_list(colours)


def pin(name, colour):
    """Draw the shock, group or variable ``name`` in ``colour`` in every figure of this Python session."""
    _PINS[str(name)] = to_rgb(colour)


def unpin(name=None):
    """Remove the pin of ``name`` (without it, all pins)."""
    if name is None:
        _PINS.clear()
    else:
        _PINS.pop(str(name), None)


def _as_list(obj):
    """A list of RGB triples from a sequence of colours, a matrix, a ``ListedColormap`` or a palettable palette."""
    for attr in ("mpl_colors", "colors"):
        if hasattr(obj, attr) and not isinstance(obj, (str, np.ndarray)):
            obj = getattr(obj, attr)
            break
    if hasattr(obj, "items") and not hasattr(obj, "keys"):          # a MATLAB cell array
        obj = list(obj.items)
    if isinstance(obj, np.ndarray) and obj.ndim == 2 and obj.shape[1] == 3 and obj.dtype.kind in "fiu":
        scale = 255 if obj.max() > 1 else 1
        out = [to_rgb(row / scale) for row in np.asarray(obj, float)]
    elif isinstance(obj, str):
        out = [to_rgb(obj)]
    else:
        out = [to_rgb(c) for c in obj]
    if not out:
        raise ValueError("a colour list needs at least one colour")
    return out


def _sample(anchors, n):
    """``n`` colours evenly spaced along the continuous map through ``anchors``."""
    a = np.array(anchors, float)
    x, xi = np.linspace(0, 1, len(a)), np.linspace(0, 1, n) if n > 1 else np.array([0.0])
    return [tuple(float(np.interp(t, x, a[:, k])) for k in range(3)) for t in xi]


def _smooth(lst):
    """A gradient (``jet``, ``parula`` given as a matrix), of which a figure takes evenly spaced colours."""
    return len(lst) > 12 and np.abs(np.diff(np.array(lst), axis=0)).max() < 0.1


def names():
    """The names accepted (matplotlib's and those of packages that register theirs with it included, if installed)."""
    out = ["pydyn", "distinguishable", "greyscale", "okabe_ito", "lines", "parula", *_REGISTERED]
    try:
        import matplotlib
        out += list(getattr(matplotlib, "color_sequences", ())) + list(matplotlib.colormaps)
    except ImportError:
        pass
    return list(dict.fromkeys(out))


def colours(palette, n, own=None):
    """The list of ``palette`` (a name, a sequence of colours or a matrix) for ``n`` categories: a categorical list as it is
    (possibly shorter or longer than ``n``), a continuous map sampled at ``n`` points.  ``own``: further lists by name.
    Raises ``KeyError`` for an unknown name."""
    if not isinstance(palette, str):
        lst = _as_list(palette)
        return _sample(lst, n) if _smooth(lst) else lst
    key = palette.strip()
    for table in (own or {}, _REGISTERED):
        if key in table:
            return colours(table[key], n)
    low = key.lower()
    if low == "pydyn":
        return [to_rgb(c) for c in PYDYN]
    if low in ("distinguishable", "dynare"):
        return distinguishable_colors(n)
    if low in ("greyscale", "grayscale", "grey", "gray"):
        return [(v, v, v) for v in np.linspace(0.12, 0.8, n).tolist()]
    if low == "okabe_ito":
        return [to_rgb(c) for c in OKABE_ITO]
    if low == "lines":
        return [to_rgb(c) for c in _LINES]
    if low == "parula":
        return _sample([to_rgb(c) for c in _PARULA], n)
    try:
        import matplotlib
    except ImportError:
        raise KeyError(palette) from None
    sequences = getattr(matplotlib, "color_sequences", {})
    if key in sequences:
        return [to_rgb(c) for c in sequences[key]]
    cmaps = matplotlib.colormaps
    found = key if key in cmaps else next((c for c in cmaps if c.lower() == low), None)
    if found is None:
        raise KeyError(palette)
    cmap = cmaps[found]
    listed = getattr(cmap, "colors", None)
    if listed is not None and (len(listed) <= 32 or "glasbey" in found):
        return [to_rgb(c) for c in listed]
    return [tuple(float(v) for v in cmap(t)[:3]) for t in (np.linspace(0, 1, n) if n > 1 else [0.5])]


# ------------------------------------------------------------------------------------------------ one run's choice
class Scheme:
    """The colour choice of one figure: the list (``palette``, None: none chosen), the pinned colours and the user's own lists.
    ``run``: the object (a model) that remembers which warnings it has had."""

    def __init__(self, palette=None, pins=None, own=None, run=None):
        if palette is not None and isinstance(palette, str) and not palette.strip():
            palette = None
        if palette is not None and not isinstance(palette, str) and np.size(getattr(palette, "shape", (1,))) \
                and isinstance(palette, np.ndarray) and palette.size == 0:
            palette = None
        self.palette, self.run = palette, run
        self.own = dict(own or {})
        self.pins = {}
        for k, v in {**_PINS, **(pins or {})}.items():
            try:
                self.pins[str(k)] = to_rgb(v)
            except ValueError as exc:
                self._warn(f"the pinned colour of {k} is ignored: {exc}")

    @property
    def changed(self):
        """Whether anything but the default was asked for."""
        return self.palette is not None or bool(self.pins)

    def _warn(self, message, key=None):
        seen = self.run.__dict__.setdefault("_palette_warned", set()) if self.run is not None else None
        if seen is not None:
            if (key or message) in seen:
                return
            seen.add(key or message)
        warnings.warn(message, PaletteWarning, stacklevel=3)

    def assign(self, universe, shown=None, base=None, hatch_from=HATCH_FROM, neutral=False):
        """``{entity: (rgb, hatch)}`` for every entity of ``universe`` (all shocks, all groups ...).

        ``shown``: those the figure draws (for the warning).  ``base(n)``: the default colours of this kind of figure, ``n``
        of them (default: :data:`DEFAULT`); ``hatch_from``: with the default list, entities from this place on are hatched.
        ``neutral``: the figure has a grey band of its own, so the greys of a named categorical list are left out (colours
        given by the user, as a matrix or a list of their own, are taken as they are)."""
        universe = [str(u) for u in universe]
        n = len(universe)
        shown = universe if shown is None else [str(s) for s in shown]
        lst, note = None, ""
        if self.palette is not None:
            try:
                lst = colours(self.palette, n, self.own)
            except KeyError:
                self._warn(f"unknown colour palette {self.palette!r}: the default colours are used")
            except (ValueError, TypeError) as exc:
                self._warn(f"the colour list is ignored ({exc}): the default colours are used")

        def free(cands):
            if not self.pins:
                return list(cands)
            taken = _lab(np.array(list(self.pins.values())))
            keep = [c for c in cands if np.sqrt(((taken - _lab(np.array([c]))) ** 2).sum(axis=1)).min() > 12]
            return keep or list(cands)
        if lst is not None:
            name = self.palette.strip() if isinstance(self.palette, str) else None
            # a named categorical list (a sampled one has as many colours as are asked for)
            if neutral and name and name not in self.own and name not in _REGISTERED and len(colours(name, 997)) != 997:
                kept = [c for c in lst if not _greyish(c)]
                if kept and len(kept) < len(lst):
                    lst, note = kept, " besides its greys"
            lst = free(lst)
        else:
            make = base or (lambda k: series_colours(k, [to_rgb(c) for c in DEFAULT]))
            seq = free([to_rgb(c) for c in make(n + len(self.pins))])
            if len(seq) < n:
                seq += calm_colours(n - len(seq), seq)
        out, repeated = {}, False
        for i, key in enumerate(universe):
            if key in self.pins:
                out[key] = (self.pins[key], "")
            elif lst is not None:
                cycle = i // len(lst)
                out[key] = (lst[i % len(lst)], HATCHES[(cycle - 1) % len(HATCHES)] if cycle else "")
                repeated = repeated or (cycle > 0 and key in shown)
            else:
                hatch = HATCHES[(i // hatch_from - 1) % len(HATCHES)] if hatch_from and i >= hatch_from else ""
                out[key] = (seq[i], hatch)
        if repeated:
            what = f"'{self.palette}'" if isinstance(self.palette, str) else "given"
            self._warn(f"the colour list {what} has {len(lst)} colours{note} and {n} are needed: colours repeat, hatched",
                       ("short", what, len(lst)))
        return out


def settings(model):
    """The choice of the run that ``model`` belongs to (``dynare(..., palette=)`` and the ``options_`` lines of the .mod file)."""
    return dict(getattr(model, "_palette_settings", None) or {}) if model is not None else {}


def scheme(model=None, palette=None, pins=None):
    """The :class:`Scheme` of a figure drawn from Python: the keyword arguments over the run's settings."""
    run = settings(model)
    return Scheme(palette if palette is not None else run.get("palette"), {**run.get("pins", {}), **(pins or {})},
                  run.get("own"), model)


def shock_group_hint(model, n):
    """Said once per run when a figure has more than :data:`HATCH_FROM` shocks."""
    if n <= HATCH_FROM:
        return
    holder = model.__dict__ if model is not None else _SAID
    if holder.get("_palette_hinted"):
        return
    holder["_palette_hinted"] = True
    print(f"pydyn: {n} shocks in one decomposition figure; a shock_groups block and use_shock_groups make it easier to read "
          "(docs/PALETTES.md).")


def show(names=None, n=20, save=None):
    """A figure with the colours of each list in ``names`` (default: the main ones) at ``n`` categories."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    wanted = list(names or ["default", "pydyn", "okabe_ito", "petroff10", "tab10", "tab20", "Set1", "Set2", "Set3", "Dark2",
                            "Paired", "distinguishable", "viridis", "greyscale", *_REGISTERED])
    rows = []
    for name in wanted:
        if name == "default":
            rows.append((name, Scheme().assign(range(n)).values()))
            continue
        try:
            lst = colours(name, n)
        except KeyError:
            continue
        rows.append((name, [(c, "") for c in lst[:n]]))
    fig, ax = plt.subplots(figsize=(1.6 + 0.3 * n, 0.34 * len(rows) + 0.2))
    for y, (name, cells) in enumerate(rows):
        for x, (colour, hatch) in enumerate(cells):
            ax.add_patch(Rectangle((x, y), 0.92, 0.8, facecolor=colour, hatch=hatch or None, edgecolor="white", linewidth=0))
        ax.text(-0.3, y + 0.4, name, ha="right", va="center", fontsize=9)
    ax.set_xlim(-6, n)
    ax.set_ylim(len(rows), -0.2)
    ax.axis("off")
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=80)
    return fig
