# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""A small recording stand-in for the MATLAB graphics calls Dynare's figure routines make.

The figure code of :mod:`pydyn.figures` is written as a transliteration of the plotting parts of Dynare's ``.m`` files
and issues the same calls (``figure``, ``subplot``, ``plot``, ``bar``, ``area``, ``fill``, ``title``, ``legend``,
``xlim``, ``ylim``, ``text``, ``dyn_saveas``, ...) on a :class:`Gfx`.  A ``Gfx`` always *records* the calls (this is
what the tests compare with the calls Dynare makes under Octave, recorded by ``reference/fig/``'s stubs) and, when
asked to save a figure, replays the record with matplotlib (imported lazily, ``Agg`` backend) into the files that
``dyn_saveas`` would write: ``eps``, ``pdf`` (``graph_format``); ``fig`` cannot be written and is reported; ``none``
writes nothing.  The figures are not meant to match Dynare's pixel for pixel."""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import _parallel

#: calls that carry data or text and are compared with Dynare's
DATA_CALLS = ("subplot", "plot", "bar", "barh", "area", "fill", "title", "legend", "xlim", "ylim", "text", "xlabel",
              "ylabel", "errorbar", "hline")


def _long_cycle(ax):
    """matplotlib's colour cycle goes on with colours of their own instead of starting again (the first ones are as before)."""
    import matplotlib.pyplot as plt
    from .palettes import series_colours
    first = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if tuple(first) not in _CYCLES:
        _CYCLES[tuple(first)] = plt.cycler(color=series_colours(len(first) + 40, first))
    ax.set_prop_cycle(_CYCLES[tuple(first)])
    return ax


_CYCLES = {}


def _text(s):
    """A label as matplotlib can draw it: TeX that its math parser does not know is shown as it is written."""
    if s.count("$") < 2:
        return s.replace("$", r"\$")
    try:
        from matplotlib.mathtext import MathTextParser
        MathTextParser("agg").parse(s)
        return s
    except Exception:                       # noqa: BLE001 - the parser's own exceptions
        return s.replace("$", r"\$")


def _place(kw):
    """rotation, ha and va of a text, where the call gave them."""
    return {k: kw[k] for k in ("rotation", "ha", "va") if k in kw}


def _plot_runs(calls):
    """``calls`` with every run of ``plot`` calls of one point or one segment in one colour (the regimes of OccBin: four per period) as one
    call per marker or line style, the pieces apart from each other (NaN); one colour, so their order does not show."""
    if len(calls) < 50 or any(c[0] == "legend" for c in calls):
        return calls

    def look(call):
        kind, a, kw = call
        if kind != "plot" or a[0] is None or a[2] is None or not a[0].shape == a[1].shape or a[0].size not in (1, 2) or set(kw) - {"color"}:
            return None
        colour = kw.get("color") or a[2][-1:]
        return colour if a[2] in ("*r", "*b", "ob", "or", "-r", "-b") or (kw and a[2] in ("*", "o", "-")) else None
    out, run = [], {}
    colour = None

    def flush():
        for (fmt, _), (pieces, kw) in run.items():
            gap = np.array([np.nan])
            x, y = (np.concatenate([v for p in pieces for v in (p[k], gap)][:-1]) for k in (0, 1))
            out.append(("plot", (x, y, fmt), kw))
        run.clear()
    for call in calls:
        c = look(call)
        if c is None or c != colour:
            flush()
        colour = c
        if c is None:
            out.append(call)
        else:
            (x, y, fmt), kw = call[1:]
            run.setdefault((fmt, x.size), ([], kw))[0].append((x, y))
    flush()
    return out


def _fill_runs(calls):
    """``calls`` with every run of ``fill`` calls (the bars of a decomposition: one per component and period) as one call
    ``("fills", {(colour, hatch): [(x, y), ...]}, {})``, which is drawn as one path per colour and hatching.  Only four-cornered
    fills in a known colour are joined, and none in a figure with a ``legend``, whose labels go to the single fills."""
    if any(c[0] == "legend" for c in calls):
        return calls
    from matplotlib import colormaps
    from matplotlib.colors import is_color_like, to_rgba
    index = colormaps["tab20"]
    known = {}

    def colour(c):
        """As the figure shows it; None: not a colour."""
        key = c.tobytes() if isinstance(c, np.ndarray) else tuple(c) if isinstance(c, list) else c
        if key not in known:
            known[key] = index((int(c) - 1) % 20) if isinstance(c, (int, np.integer)) else to_rgba(c) if is_color_like(c) else None
        return known[key]
    out, groups, first = [], {}, []

    def flush():
        if len(first) > 1:
            out.append(("fills", dict(groups), {}))
        else:
            out.extend(first)
        groups.clear()
        first.clear()
    for call in calls:
        kind, a, kw = call
        if kind == "fill" and a[0].shape == a[1].shape == (4,) and not set(kw) - {"hatch"} and colour(a[2]) is not None:
            groups.setdefault((colour(a[2]), kw.get("hatch") or ""), []).append(a[:2])
            if len(first) < 2:
                first.append(call)
        else:
            flush()
            out.append(call)
    flush()
    return out


class Ledger:
    """The record of the files pydyn.dynare() wrote (SHA-256 by path relative to the .mod file's folder, the same JSON file
    ``save`` keeps): a file that exists is overwritten only if pydyn wrote it and nobody changed it since."""

    def __init__(self, base, path):
        self.base, self.path = Path(base), Path(path)

    def _load(self):
        import json
        try:
            return json.loads(self.path.read_text()) if self.path.is_file() else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _sha(p):
        import hashlib
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def key(self, p):
        try:
            return Path(p).relative_to(self.base).as_posix()
        except ValueError:
            return str(p)

    def may_write(self, p):
        p = Path(p)
        if not p.exists():
            return True
        return p.is_file() and not p.is_symlink() and self._load().get(self.key(p)) == self._sha(p)

    def record(self, p):
        import json
        rec = self._load()
        rec[self.key(p)] = self._sha(p)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rec, indent=0))


class Figure:
    """``size``: in inches; ``strip``: the height at the bottom, as a part of the figure's, that the panels leave to a legend with
    ``axes`` of its own."""
    __slots__ = ("name", "calls", "saved", "formats", "suptitle", "size", "strip")

    def __init__(self, name=None, size=(8, 6), strip=None):
        self.name, self.size, self.strip = name, size, strip
        self.calls = []
        self.saved = None
        self.formats = None
        self.suptitle = None


class Gfx:
    """Recorder and writer of figures.  ``enabled=False`` makes every call a no-op (``nograph``)."""

    def __init__(self, enabled=True, graph_format=("eps",), nodisplay=True, root=None, ledger=None):
        self.ledger = ledger
        self.enabled = bool(enabled)
        self.graph_format = [graph_format] if isinstance(graph_format, str) else list(graph_format)
        self.nodisplay = nodisplay
        self.root = Path(root) if root is not None else Path(".")
        self.figures: list[Figure] = []
        self.written: list[str] = []
        self._cur = None
        self._warned = False
        self._waiting = None               # the figures to be drawn together (see together)
        self._workers = 1
        self._pages, self._keep_pages = {}, False          # the axes of the last page of each kind (_mplfast.Page)

    # ---------------------------------------------------------------- recording
    def figure(self, name=None, **kw):
        """``kw``: ``size`` and ``strip`` of :class:`Figure`."""
        if not self.enabled:
            return None
        self._cur = Figure(name, **kw)
        self.figures.append(self._cur)
        return self._cur

    def _rec(self, kind, *args, **kw):
        if self.enabled:
            if self._cur is None:
                self.figure()
            self._cur.calls.append((kind, args, kw))

    def subplot(self, nr, nc, k):
        self._rec("subplot", int(nr), int(nc), int(k))

    def plot(self, x, y=None, fmt=None, **kw):
        if y is None:
            y, x = x, None
        self._rec("plot", None if x is None else np.array(x, float, ndmin=1), np.array(y, float, ndmin=1), fmt, **kw)

    def bar(self, x, y, **kw):
        """``colours``/``hatches``: of the series of a stacked bar chart, when not the default ones; ``width``: of its bars."""
        self._rec("bar", np.array(x, float, ndmin=1), np.array(y, float), **kw)

    def image(self, z, clim):
        """``imagesc(z, clim)`` with the colormap ``jet``; NaN and the lowest colour are grey."""
        self._rec("image", np.array(z, float, ndmin=2), tuple(float(c) for c in clim))

    def area(self, x, y, **kw):
        self._rec("area", np.array(x, float, ndmin=1), np.array(y, float), **kw)

    def fill(self, x, y, color, **kw):
        self._rec("fill", np.array(x, float, ndmin=1), np.array(y, float, ndmin=1), color, **kw)

    def stairs(self, x, y, **kw):
        """``stairs(x, y)``: a step function; infinite end points reach to the edges of the axes."""
        self._rec("stairs", np.array(x, float, ndmin=1), np.array(y, float, ndmin=1), **kw)

    def patch(self, x, y, color, **kw):
        """``patch(x, y, 'b')`` with its ``FaceColor`` set to ``color``."""
        self._rec("patch", np.array(x, float, ndmin=1), np.array(y, float, ndmin=1), color, **kw)

    def title(self, s, **kw):
        self._rec("title", str(s), **kw)

    def xlabel(self, s, **kw):
        self._rec("xlabel", str(s), **kw)

    def ylabel(self, s, **kw):
        self._rec("ylabel", str(s), **kw)

    def legend(self, labels, **kw):
        self._rec("legend", [str(s) for s in labels], **kw)

    def xlim(self, lim):
        self._rec("xlim", np.array(lim, float, ndmin=1))

    def ylim(self, lim):
        self._rec("ylim", np.array(lim, float, ndmin=1))

    def text(self, x, y, s, **kw):
        self._rec("text", float(x), float(y), str(s), **kw)

    def axis(self, lim):
        """``axis([xmin xmax ymin ymax])``."""
        self._rec("axis", np.array(lim, float, ndmin=1))

    def set_xlim(self, lim):
        """``set(ax, 'xlim', lim)``: not a call Dynare's comparable record keeps."""
        self._rec("set_xlim", np.array(lim, float, ndmin=1))

    def set_ylim(self, lim):
        self._rec("set_ylim", np.array(lim, float, ndmin=1))

    def set_xticks(self, at):
        self._rec("set_xticks", np.array(at, float, ndmin=1))

    def level_labels(self, offset):
        """The labels of the y axis are its values plus ``offset``, at round values of the sum (graph_decomp.m with ``steadystate``: ticks and
        labels that it works out from the axes MATLAB has drawn; not one of the calls that are compared)."""
        self._rec("level_labels", float(offset))

    def axes(self, position):
        """``axes('Position', pos)``: a new set of axes at ``pos`` (normalised figure units)."""
        self._rec("axes", np.array(position, float, ndmin=1))

    def no_ticks(self, which="xy"):
        """``set(gca, 'XTickLabel', [], 'XTick', [])`` (and the same for y)."""
        self._rec("no_ticks", which)

    def axis_off(self, limits=(0, 1, 0, 1)):
        self._rec("axis_off", np.array(limits, float))

    def hold(self, *_):
        pass

    def write_mat(self, stem, data):
        """A MAT-file ``<stem>.mat`` (under the .mod file's folder) holding the variables of ``data``; returns the path or
        None when an existing file that pydyn did not write is left alone."""
        from .matio import savemat
        p = Path(stem)
        p = p if p.is_absolute() else self.root / p
        p = p.with_suffix(".mat") if p.suffix != ".mat" else p
        if self.ledger is not None and not self.ledger.may_write(p):
            warnings.warn(f"{p} exists and was not written by pydyn.dynare(); it is not overwritten", stacklevel=2)
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        savemat(str(p), data, do_compression=False, oned_as="column", long_field_names=True)
        if self.ledger is not None:
            self.ledger.record(p)
        return str(p)

    def write_text(self, name, text):
        """A text file ``name`` (a plain file name) under the .mod file's folder, with the ledger's rule; returns the path or
        None when an existing file pydyn did not write is left alone."""
        p = self.root / name
        if self.ledger is not None and not self.ledger.may_write(p):
            warnings.warn(f"{p} exists and was not written by pydyn.dynare(); it is not overwritten", stacklevel=2)
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        if self.ledger is not None:
            self.ledger.record(p)
        return str(p)

    # ---------------------------------------------------------------- writing
    def saveas(self, stem, formats=None):
        """``dyn_saveas(h, stem, nodisplay, graph_format)``: ``stem`` is the path without extension."""
        if not self.enabled or self._cur is None:
            return []
        fig = self._cur
        fig.saved = str(stem)
        fmts = self.graph_format if formats is None else ([formats] if isinstance(formats, str) else list(formats))
        fig.formats = fmts
        out = []
        todo = [f for f in fmts if f in ("eps", "pdf")]
        if "fig" in fmts and not self._warned:
            self._warned = True
            warnings.warn("graph_format fig: MATLAB .fig files cannot be written by pydyn; only eps and pdf are", stacklevel=2)
        if todo:
            p = Path(stem)
            p = p if p.is_absolute() else self.root / p
            p.parent.mkdir(parents=True, exist_ok=True)
            paths = []
            for f in todo:
                path = f"{p}.{f}"
                if self._waiting and any(path in q for _, q in self._waiting):       # the same file again: the last one stays
                    self._flush()
                if self.ledger is not None and not self.ledger.may_write(path):
                    warnings.warn(f"{path} exists and was not written by pydyn.dynare(); it is not overwritten", stacklevel=2)
                    continue
                paths.append(path)
            if self._waiting is not None:
                if paths:
                    self._waiting.append((fig, paths))
            else:
                self._write_files(fig, paths, self._written_file)
            out = paths
        self.written += out
        return out

    def _write_files(self, fig, paths, then=lambda path: None):
        """Draws ``fig`` once and saves it as each of ``paths`` (the format is the extension); ``then(path)`` after each."""
        import matplotlib.pyplot as plt
        from ._mplfast import fonts_once, ticks_once
        if not paths:
            return
        with fonts_once():
            self._keep_pages = True
            try:
                mfig = self._render(fig)
            finally:
                self._keep_pages = False
            try:
                for path in paths:
                    with ticks_once(mfig):
                        mfig.savefig(path, format=path.rpartition(".")[2])
                    then(path)
            finally:
                if not any(page.fig is mfig for page in self._pages.values()):
                    plt.close(mfig)

    #: the calls that leave nothing behind in the axes once their artists are taken away (Page.blank) ...
    _PAGE_CALLS = {"plot", "area", "title", "legend", "xlim", "ylim", "axis", "set_xlim", "set_ylim", "stairs", "patch", "fill", "bar", "text"}
    #: ... and those that must be the same, in the same order, in the next page: the panels, their ticks and labels
    _PAGE_FRAME = {"subplot", "axes", "axis_off", "no_ticks", "xlabel", "ylabel"}
    _PAGES_KEPT = 6

    def _kind_of_page(self, fig):
        """What a figure must share with another to be drawn in its axes, or None."""
        if not self._keep_pages or not fig.calls or fig.calls[0][0] not in ("subplot", "axes"):
            return None
        frame = []
        for kind, a, kw in fig.calls:
            if kind in self._PAGE_FRAME:
                what = [] if kind.endswith("label") else [v.tobytes() if isinstance(v, np.ndarray) else v for v in a]
                frame.append((kind, *what, *sorted(_place(kw).items())))
            elif kind not in self._PAGE_CALLS:
                return None
        grid = [c for c in frame if c[0] == "subplot"]
        return (fig.size, fig.strip, bool(fig.name), *frame) if len(set(grid)) == len(grid) else None

    def release(self):
        """Closes the figures whose axes are kept for the next page."""
        if self._pages:
            import matplotlib.pyplot as plt
            for page in self._pages.values():
                plt.close(page.fig)
            self._pages.clear()

    def __getstate__(self):
        return {**self.__dict__, "_pages": {}}

    def _written_file(self, path):
        if self.ledger is not None:
            self.ledger.record(path)

    @contextmanager
    def together(self, workers):
        """The figures saved while it is open are drawn when it closes, in up to ``workers`` forked processes (``None`` or 1, or
        where processes cannot be forked: each is drawn at once, as outside).  The files, their order in ``written`` and in the
        ledger, warnings and errors are those of drawing them one after the other."""
        if not self.enabled or self._waiting is not None or not workers or int(workers) < 2 or not _parallel.available():
            yield
            return
        self._workers, self._waiting = min(int(workers), _parallel.cpu_count()), []
        try:
            yield
        finally:
            try:
                self._flush()
            finally:
                self._waiting = None

    def _flush(self):
        jobs, self._waiting = self._waiting, []
        if len(jobs) > 1 and self._workers > 1:
            import matplotlib.pyplot  # noqa: F401 - loaded once, before forking
            from . import _mplfast  # noqa: F401
        try:
            written = _parallel.map_forked(self._write_job, jobs, self._workers)
        except _parallel.WorkerDied as exc:           # the figures that are missing are drawn here
            warnings.warn(f"a process that draws figures {_parallel.how_it_ended(exc.exitcode)}; the figures that are missing are drawn one after the "
                          "other.", _parallel.ParallelFallbackWarning, stacklevel=4)
            written = [exc.results[i] if i in exc.results else self._write_job(job) for i, job in enumerate(jobs)]
        for (_, paths), (done, said, error) in zip(jobs, written):
            for message, category in said:
                warnings.warn(message, category, stacklevel=4)
            for path in done:
                self._written_file(path)
            if error is not None:
                raise error

    def _write_job(self, job):
        """In a worker: ``(files written, warnings, exception or None)``."""
        done, error = [], None
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                self._write_files(*job, done.append)
            except Exception as exc:                      # noqa: BLE001 - raised by the parent, in order
                error = _parallel.portable(exc)
        return done, [(str(w.message), w.category) for w in said], error

    def write_eps_converted(self, stems):
        """The ``<stem>-eps-converted-to.pdf`` that LaTeX's epstopdf package looks for next to ``<stem>.eps`` (it would make it
        with a restricted shell escape, which pydyn's pdflatex run does not allow): written from the recorded figure saved as
        that eps, for the ``stems`` (paths relative to the .mod folder, or absolute, without extension) whose eps pydyn wrote and
        nobody changed since; under the same ledger rule as every other file.  Returns the paths written."""
        out = []
        if not self.enabled or self.ledger is None:
            return out
        key = lambda q: str(Path(q) if Path(q).is_absolute() else self.root / q)
        last = {key(f.saved): f for f in self.figures if f.saved is not None and f.formats and "eps" in f.formats}
        for stem in stems:
            fig = last.get(key(stem))
            eps = Path(key(stem) + ".eps")
            if fig is None or not (eps.is_file() and not eps.is_symlink() and self.ledger._load().get(self.ledger.key(eps)) == self.ledger._sha(eps)):
                continue
            path = Path(key(stem) + "-eps-converted-to.pdf")
            if not self.ledger.may_write(path):
                warnings.warn(f"{path} exists and was not written by pydyn.dynare(); it is not overwritten", stacklevel=2)
                continue
            self._write_files(fig, [str(path)], self._written_file)
            out.append(str(path))
        self.release()
        self.written += out
        return out

    @staticmethod
    def _style(fmt, kw):
        k = dict()
        if fmt:
            k["fmt"] = fmt
        for a, b in (("linewidth", "linewidth"), ("LineWidth", "linewidth"), ("color", "color"), ("Color", "color")):
            if a in kw:
                k[b] = kw[a]
        return k

    def _render(self, fig):
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        sort = self._kind_of_page(fig)
        page = None if sort is None else self._pages.get(sort)
        if page is not None:
            mf, panels = page.blank(), iter(page.axes)
        else:
            mf, panels = plt.figure(figsize=fig.size), None
        if fig.name:
            mf.suptitle(fig.name, fontsize=9)
        ax = None
        legend_pending = None
        open_ends = []                      # (axes, x, y, style): the parts of the step functions that go to infinity
        for kind, a, kw in _plot_runs(_fill_runs(fig.calls)):
            if kind == "subplot":
                nr, nc, k = a
                ax = _long_cycle(mf.add_subplot(nr, nc, k) if panels is None else next(panels))
            elif kind == "axes":
                ax = _long_cycle(mf.add_axes(list(a[0])) if panels is None else next(panels))
            elif kind == "axis":
                if ax is not None:
                    lim = a[0]
                    if lim.size == 4 and np.all(np.isfinite(lim)):
                        if lim[0] < lim[1]:
                            ax.set_xlim(lim[0], lim[1])
                        if lim[2] < lim[3]:
                            ax.set_ylim(lim[2], lim[3])
            elif kind == "axis_off":
                if ax is not None:
                    ax.axis("off")
                    ax.set_xlim(a[0][0], a[0][1])
                    ax.set_ylim(a[0][2], a[0][3])
            else:
                if ax is None:
                    ax = _long_cycle(mf.add_subplot(1, 1, 1))
                if kind == "plot":
                    x, y, fmt = a
                    st = self._style(fmt, kw)
                    yy = np.asarray(y, float)
                    xx = np.arange(1, yy.shape[0] + 1) if x is None else x
                    if yy.ndim == 2 and yy.shape[0] != len(xx) and yy.shape[1] == len(xx):
                        yy = yy.T                                  # MATLAB plots the rows when only the columns fit x
                    if "color" in st and "fmt" in st:
                        st["fmt"] = "".join(ch for ch in st["fmt"] if ch not in "bgrcmykw")
                    fm = st.pop("fmt", "")
                    args = (xx, yy) + ((fm,) if fm else ())
                    try:
                        ax.plot(*args, **st)
                    except ValueError:
                        ax.plot(xx, yy)
                elif kind in ("bar", "area"):
                    x, y = a
                    yy = np.asarray(y, float)
                    if yy.ndim == 2 and kind == "bar":
                        from ._mplfast import bars
                        bottom_pos = np.zeros(yy.shape[0])
                        bottom_neg = np.zeros(yy.shape[0])
                        for j in range(yy.shape[1]):
                            col = yy[:, j]
                            bottom = np.where(col >= 0, bottom_pos, bottom_neg)
                            look = {"color": ax._get_patches_for_fill.get_next_color() if "colours" not in kw else kw["colours"][j]}
                            if "colours" in kw and kw["hatches"][j]:
                                look.update(hatch=kw["hatches"][j], edgecolor="white")
                            bars(ax, x, col, kw.get("width", 0.8), bottom, **look)
                            bottom_pos = bottom_pos + np.where(col >= 0, col, 0)
                            bottom_neg = bottom_neg + np.where(col < 0, col, 0)
                    elif kind == "bar":
                        k, n = kw.get("group", (0, 1))               # series k of n, side by side
                        w = kw.get("width", 0.8) * (float(np.min(np.diff(x))) if len(x) > 1 else 1.0) / n
                        from ._mplfast import bars
                        at = np.asarray(x) + (k - (n - 1) / 2) * w
                        bars(ax, at, np.where(np.isfinite(yy), yy, np.nan), w, np.zeros(len(at)), ax._get_patches_for_fill.get_next_color())
                    else:
                        ax.stackplot(x, yy.T) if yy.ndim == 2 else ax.fill_between(x, yy)
                elif kind == "fills":
                    from ._mplfast import fills
                    fills(ax, a)
                elif kind == "fill":
                    x, y, c = a
                    if isinstance(c, (int, np.integer)):          # a colormap index, as fill(x, y, k) in MATLAB
                        c = plt.get_cmap("tab20")((int(c) - 1) % 20)
                    try:
                        if kw.get("hatch"):
                            ax.fill(x, y, facecolor=c, edgecolor="white", hatch=kw["hatch"], linewidth=0)
                        else:
                            ax.fill(x, y, color=c, linewidth=0)
                    except (ValueError, TypeError):
                        ax.fill(x, y, linewidth=0)
                elif kind == "stairs":
                    x, y = a
                    st = self._style(None, kw)
                    ok = np.isfinite(x)
                    if ok.any() and np.isfinite(y).any():
                        ln, = ax.step(x[ok], y[ok], where="post", **st)
                        st["color"] = ln.get_color()
                        first, last = np.flatnonzero(ok)[[0, -1]]
                        if first > 0:
                            open_ends.append((ax, "left", x[first], (y[first - 1], y[first]), st))
                        if last < len(x) - 1:
                            open_ends.append((ax, "right", x[last], (y[last], y[last]), st))
                    else:                                  # nothing to draw, but the legend counts the line
                        ax.plot([], [], **st)
                elif kind == "image":
                    cmap = plt.get_cmap("jet").copy()
                    cmap.set_bad((0.9, 0.9, 0.9))
                    im = ax.imshow(a[0], cmap=cmap, vmin=a[1][0], vmax=a[1][1], aspect="auto",
                                   extent=(0.5, a[0].shape[1] + 0.5, a[0].shape[0] + 0.5, 0.5))
                    mf.colorbar(im, ax=ax)
                elif kind == "patch":
                    ax.fill(a[0], a[1], facecolor=a[2], edgecolor="k", linewidth=0.5)
                elif kind == "title":
                    ax.set_title(_text(a[0]), fontsize=8, **_place(kw))
                elif kind == "xlabel":
                    ax.set_xlabel(_text(a[0]), fontsize=8)
                elif kind == "ylabel":
                    ax.set_ylabel(_text(a[0]), fontsize=8, **_place(kw))
                elif kind == "no_ticks":
                    if "x" in a[0]:
                        ax.set_xticks([])
                    if "y" in a[0]:
                        ax.set_yticks([])
                elif kind == "legend":
                    legend_pending = a[0]
                    try:
                        if ax.containers:
                            from ._mplfast import legend
                            legend(ax, a[0], fontsize=7, frameon=False)
                        else:
                            ax.legend(a[0], fontsize=7, frameon=False)
                    except Exception:
                        pass
                elif kind in ("xlim", "set_xlim"):
                    lim = a[0]
                    if lim.size == 2 and np.all(np.isfinite(lim)) and lim[0] < lim[1]:
                        ax.set_xlim(lim)
                elif kind == "level_labels":
                    from matplotlib.ticker import FuncFormatter, MaxNLocator

                    class Levels(MaxNLocator):
                        def tick_values(self, lo, hi, _ss=a[0]):
                            return super().tick_values(lo + _ss, hi + _ss) - _ss
                    ax.yaxis.set_major_locator(Levels(nbins=8, steps=[1, 2, 2.5, 5, 10]))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos, ss=a[0]: f"{round(v + ss, 12) + 0.0:.4g}"))
                elif kind == "set_xticks":
                    ax.set_xticks(a[0])
                    ax.tick_params(axis="x", labelsize=8, labelrotation=90 if len(a[0]) > 4 else 0)
                elif kind in ("ylim", "set_ylim"):
                    lim = a[0]
                    if lim.size == 2 and np.all(np.isfinite(lim)) and lim[0] < lim[1]:
                        ax.set_ylim(lim)
                elif kind == "text":
                    ax.text(a[0], a[1], _text(a[2]), fontsize=7, **_place(kw))
        if sort is not None and page is None:
            from ._mplfast import Page
            self._pages[sort] = Page(mf, list(mf.axes))
            if len(self._pages) > self._PAGES_KEPT:
                plt.close(self._pages.pop(next(iter(self._pages))).fig)
        for ax, side, x, y, st in open_ends:
            lo, hi = ax.get_xlim()
            ax.plot([lo, x, x] if side == "left" else [x, hi], [y[0], y[0], y[1]] if side == "left" else list(y), **st)
            ax.set_xlim(lo, hi)
        if fig.strip is not None or not any(c[0] == "axes" for c in fig.calls):
            from ._mplfast import tight_layout
            with warnings.catch_warnings():
                if fig.strip is not None:                 # (the legend's axes are left out of the layout, and matplotlib says so)
                    warnings.filterwarnings("ignore", message=".*not compatible with tight_layout")
                tight_layout(mf, (0, fig.strip or 0, 1, 0.95) if fig.name else (0, fig.strip, 1, 1) if fig.strip else None)
        return mf


def normalise(figures):
    """The comparable form of recorded figures: list of dicts {name, saved, calls: [(kind, payload...)]}, keeping the
    calls of ``DATA_CALLS`` (the form the Octave recorder writes too)."""
    out = []
    for f in figures:
        calls = []
        for kind, a, kw in f.calls:
            if kind in DATA_CALLS:
                calls.append((kind, a))
        out.append({"name": f.name, "saved": None if f.saved is None else Path(f.saved).name, "calls": calls})
    return out
