"""The figures drawn with few matplotlib artists (pydyn/_mplfast.py) are those of one artist per bar, and the files written by
several processes (parallel_workers) are those of a serial run."""
import json
import warnings

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pydyn import _mplfast, _parallel, gfx, smoother  # noqa: E402


def pixels(fig):
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba()).astype(int)[..., :3].copy()
    plt.close(fig)
    return out


def data(n=5, T=60):
    z = np.random.default_rng(3).normal(size=(n, T))
    z[1, 7] = 0.0
    return np.arange(1.0, T + 1), z, smoother.stack_bars(z)[0]


@pytest.mark.parametrize("width,edge", [(0.86, dict(edgecolor="#fcfcfb", linewidth=0.4)), (1.0, dict(edgecolor="k", linewidth=0.3))])
@pytest.mark.parametrize("hatches", [[None] * 5, [None, "////", "xx", None, ".."]])
def test_bars_look_like_single_bars(width, edge, hatches):
    x, z, bottom = data()
    got = []
    for draw in (lambda ax, *a, **k: ax.bar(*a, **k), _mplfast.bars):
        fig, ax = plt.subplots(figsize=(8.13, 4), dpi=130)       # (a width at which no edge falls on the middle of a pixel, where the
        #                                                            last bit of its place decides which side it goes)
        for k in range(5):
            draw(ax, x, z[k], width, bottom[k], color=f"C{k}", hatch=hatches[k], label=f"s{k}", zorder=2, **edge)
        ax.set_xlim(0.5, 60.5)                       # the other limits: found by matplotlib, as from single bars
        if draw is _mplfast.bars:
            assert [c.get_label() for c in ax.containers] == [f"s{k}" for k in range(5)] and not ax.collections == []
            np.testing.assert_array_equal(ax.containers[2].height, z[2])
            np.testing.assert_array_equal(ax.containers[2].bottom, bottom[2])
            _mplfast.legend(ax)
        else:
            ax.legend()                              # "best" place and the entries, too
        got.append(pixels(fig))
    difference = np.abs(got[0] - got[1])
    if not any(hatches):
        assert difference.max() == 0
    assert difference.max() <= 16 and (difference > 0).mean() < 0.002


def fills_figure():
    """The recorded calls of a decomposition figure with hatched and unhatched components, an index colour, and a gap (NaN)."""
    x, z, bottom = data()
    z[3, 11] = np.nan
    g = gfx.Gfx()
    g.figure("a figure")
    g.axes([0.1, 0.1, 0.6, 0.8])
    looks = [(1, {}), ((0.8, 0.2, 0.2), {"hatch": "////"}), ("#207050", {}), ([0.2, 0.2, 0.9], {}), ((0.8, 0.2, 0.2), {"hatch": ".."})]
    for t in range(60):
        for k, (colour, kw) in enumerate(looks):
            lo, hi = bottom[k, t], bottom[k, t] + z[k, t]
            g.fill([x[t], x[t], x[t] + 1, x[t] + 1], [lo, hi, hi, lo], colour, **kw)
    g.plot(x, z.sum(axis=0), "k-", linewidth=2)
    g.axes([0.75, 0.1, 0.2, 0.8])
    g.axis_off()
    g.fill([0, 0, .2, .2], [0, .5, .5, 0], 4)
    g.text(0.3, 0.3, "x")
    return g


def test_fills_look_like_single_fills(monkeypatch):
    g = fills_figure()
    new = g._render(g._cur)
    assert len(new.axes[0].patches) == 5
    new = pixels(new)
    monkeypatch.setattr(gfx, "_fill_runs", lambda calls: calls)
    old = g._render(g._cur)
    assert len(old.axes[0].patches) == 300
    np.testing.assert_array_equal(new, pixels(old))


def test_fill_runs_leaves_other_calls_alone():
    sq = [np.array([0, 0, 1, 1.]), np.array([0, 1, 1, 0.])]
    one = ("fill", (*sq, 1), {})
    tri = ("fill", (sq[0][:3], sq[1][:3], 1), {})
    odd = ("fill", (*sq, "no colour"), {})
    line = ("plot", (None, sq[0], None), {})
    assert gfx._fill_runs([one, line, tri, odd, one]) == [one, line, tri, odd, one]
    joined = gfx._fill_runs([one, one, line, one, one, one])
    assert [c[0] for c in joined] == ["fills", "plot", "fills"] and len(next(iter(joined[2][1].values()))) == 3
    with_legend = [one, one, ("legend", (["a", "b"],), {})]
    assert gfx._fill_runs(with_legend) is with_legend


def test_ticks_once_changes_no_pixel_and_leaves_nothing():
    got = []
    for once in (False, True):
        fig, axes = plt.subplots(2, 2)
        for k, ax in enumerate(axes.ravel()):
            ax.plot(np.arange(30) * 10.0 ** k)
        with _mplfast.ticks_once(fig) if once else warnings.catch_warnings():
            fig.tight_layout()
            fig.canvas.draw()
            axes[0, 0].set_ylim(-3, 5)                # another state: the ticks follow
            got.append(pixels(fig))
        assert not any("_update_ticks" in vars(a) for ax in axes.ravel() for a in (ax.xaxis, ax.yaxis))
    np.testing.assert_array_equal(*got)


def draw_some(tmp_path, workers, monkeypatch):
    monkeypatch.setattr(_parallel, "cpu_count", lambda: 2)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    tmp_path.mkdir()
    (tmp_path / "f2.eps").write_text("the user's")
    g = gfx.Gfx(root=tmp_path, graph_format=("eps", "pdf"), ledger=gfx.Ledger(tmp_path, tmp_path / "ledger.json"))
    pids = []
    real = g._render

    def render(fig):
        import os
        (tmp_path / f"pid{len(list(tmp_path.glob('pid*')))}_{os.getpid()}").touch()
        if fig.name == "bad":
            raise ValueError("cannot draw this")
        warnings.warn(f"drawing {fig.name}")
        return real(fig)
    g._render = render
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        error = None
        try:
            with g.together(workers):
                for k, stem in enumerate(["f1", "f2", "f3", "f1", "f4", "bad", "f5"]):          # f1 twice: the later one stays
                    g.figure("bad" if stem == "bad" else f"fig {k}")
                    g.plot([1, 2, 3], [k, 2, 1])
                    g.title(f"number {k}")
                    g.saveas(stem)
        except ValueError as exc:
            error = str(exc)
    pids = {p.name.split("_")[1] for p in tmp_path.glob("pid*")}
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.suffix in (".eps", ".pdf")}
    return files, json.loads((tmp_path / "ledger.json").read_text()), [str(w.message).replace(str(tmp_path), "") for w in said], error, pids


@pytest.mark.skipif(not _parallel.available(), reason="no forked processes here")
def test_files_of_several_processes(tmp_path, monkeypatch):
    import os
    a, b = (draw_some(tmp_path / str(w), w, monkeypatch) for w in (1, 2))
    assert a[4] == {str(os.getpid())} and str(os.getpid()) not in b[4]
    assert a[3] == b[3] == "cannot draw this"
    assert a[0]["f2.eps"] == b[0]["f2.eps"] == b"the user's"
    for name, content in a[0].items():
        assert b[0][name] == content, name                                    # byte for byte
    assert set(a[1]) <= set(b[1]) and all(b[1][k] == v for k, v in a[1].items())
    mine = [m for m in b[2] if m.startswith("drawing")]
    assert mine == [m for m in a[2] if m.startswith("drawing")] == [f"drawing fig {k}" for k in (0, 1, 2, 3, 4)]
    assert sum("not overwritten" in m for m in b[2]) == sum("not overwritten" in m for m in a[2]) == 1


def test_sheets_written_together(tmp_path):
    pytest.importorskip("openpyxl")
    import zipfile
    from pydyn.xlswrite import XlsWriteError, write_sheet, write_sheets
    rng = np.random.default_rng(0)
    sheets = [(n, [["Decomposition", "e", "Smoot Var"]] + [[float(t), float(rng.normal()), None if t else np.nan] for t in range(5)])
              for n in ("y", "pi", "y")]                                      # y twice: replaced, at the end of the book
    for sheet, rows in sheets:
        write_sheet(tmp_path / "a.xlsx", sheet, rows)
    write_sheets(tmp_path / "b.xlsx", iter(sheets))

    def parts(name):
        with zipfile.ZipFile(tmp_path / name) as z:
            return {n: z.read(n) for n in z.namelist() if n != "docProps/core.xml"}        # (the time of writing)
    assert parts("a.xlsx") == parts("b.xlsx")
    with pytest.raises(XlsWriteError, match="31 characters"):
        write_sheets(tmp_path / "c.xlsx", [sheets[0], ("x" * 32, []), sheets[1]])
    write_sheet(tmp_path / "d.xlsx", *sheets[0])
    assert parts("c.xlsx") == parts("d.xlsx")
