"""Rendering of the MATLAB graphics calls of .mod code (pydyn/mlgfx.py record, pydyn/mlgfx_render.py matplotlib figures).  The tests
check the plotted data, labels, legends, layout and dates, not pixels; the sandbox tests check what ``print``/``saveas`` may write.
The semantics checked follow Octave 8.4's plot.m/__plt__.m/newplot.m/bar.m/hist.m/legend.m."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import ResultsError
from pydyn import matlab as M
from pydyn import mlgfx

mpl = pytest.importorskip("matplotlib")

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"


@pytest.fixture(autouse=True)
def _graphics_on(monkeypatch):
    monkeypatch.setattr(M.Interpreter, "graphics_enabled", True, raising=False)


def interp(code):
    I = M.Interpreter(None)
    body, funcs = M.parse(code)
    I.base.funcs = funcs
    I.exec_block(body, I.base)
    return I


def figs(code):
    I = interp(code)
    return I, mlgfx.render_all(I)


def xy(line):
    return np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)


# ---------------------------------------------------------------------------------------------------- plot
def test_plot_vectors_matrix_pairs_and_line_specs():
    I, F = figs("figure; plot([1 2 3]); hold on; plot([1 2 3], [4 5 6], 'r--o'); plot([1 2; 3 4; 5 6]); "
                "plot(1:2, [1 2], 'g', 1:2, [3 4], ':k', 'LineWidth', 2);")
    ax = F[1].axes[0]
    L = ax.lines
    assert len(L) == 1 + 1 + 2 + 2
    assert np.array_equal(xy(L[0])[0], [1, 2, 3]) and np.array_equal(xy(L[0])[1], [1, 2, 3])
    assert np.array_equal(xy(L[1])[1], [4, 5, 6])
    assert L[1].get_linestyle() == "--" and L[1].get_marker() == "o" and mpl.colors.to_rgb(L[1].get_color()) == (1, 0, 0)
    assert np.array_equal(xy(L[2])[1], [1, 3, 5]) and np.array_equal(xy(L[3])[1], [2, 4, 6])     # one line per column
    assert L[4].get_linestyle() == "-" and mpl.colors.to_rgb(L[4].get_color()) == (0, 1, 0)
    assert mpl.colors.to_rgb(L[5].get_color()) == (0, 0, 0) and L[5].get_linestyle() == ":"
    # Octave's __plt__: trailing properties apply to the (x, y) pair they follow, not to the whole call (MATLAB's rule differs)
    assert L[5].get_linewidth() == 4.0 and L[4].get_linewidth() == L[0].get_linewidth() == 1.0     # 2 vs the default 0.5 (twice in points)


def test_default_color_order_advances_only_without_explicit_color():
    I, F = figs("figure; hold on; plot(1:3); plot(1:3, 'r'); plot(1:3); plot(1:3);")
    cols = [mpl.colors.to_rgb(l.get_color()) for l in F[1].axes[0].lines]
    order = mlgfx.COLOR_ORDER
    assert cols[0] == order[0] and cols[1] == (1, 0, 0) and cols[2] == order[1] and cols[3] == order[2]


def test_hold_off_replaces_lines_and_hold_on_keeps_them():
    I, F = figs("figure; plot(1:3); plot(4:6); figure; plot(1:3); hold on; plot(4:6); hold off; plot(7:9);")
    assert [list(xy(l)[1]) for l in F[1].axes[0].lines] == [[4, 5, 6]]
    assert [list(xy(l)[1]) for l in F[2].axes[0].lines] == [[7, 8, 9]]


def test_property_pairs_and_handles_and_get():
    I = interp("figure; h = plot(1:3, [2 4 6], 'LineWidth', 3, 'Marker', 's', 'DisplayName', 'd'); x = get(h, 'xdata'); y = get(h, 'ydata'); "
               "w = get(h, 'linewidth'); m = get(h, 'marker'); c = get(h, 'color'); set(h, 'Color', [0 0.5 0], 'LineStyle', '--'); "
               "c2 = get(h, 'color'); s2 = get(h, 'linestyle'); dn = get(h, 'displayname');")
    v = I.base.vars
    assert list(np.ravel(v["x"])) == [1, 2, 3] and list(np.ravel(v["y"])) == [2, 4, 6]
    assert float(v["w"]) == 3 and v["m"] == "s"
    assert list(np.ravel(v["c"])) == list(mlgfx.COLOR_ORDER[0]) and list(np.ravel(v["c2"])) == [0, 0.5, 0]
    assert v["s2"] == "--" and v["dn"] == "d"


def test_plot_errors_like_octave():
    for code, msg in (("plot();", "Invalid call"), ("plot('r');", "no data to plot"), ("plot(1:3, 'r', 'LineWidth');", "properties must appear"),
                      ("plot([1 2 3], [1 2]);", "vector lengths must match")):
        with pytest.raises(M.MatlabError, match=msg):
            interp(code)


def test_title_labels_text_legend_grid_axis():
    I, F = figs("figure; plot(1:3); hold on; plot(3:-1:1); h1 = title('T'); h2 = title('T2'); xlabel('xx'); ylabel('yy'); "
                "text(1, 2, 'note'); legend('a', 'b'); grid on; axis([0 4 0 5]); same = h1 == h2;")
    ax = F[1].axes[0]
    assert bool(I.base.vars["same"])                            # the title object is reused, as in Octave
    assert ax.get_title() == "T2" and ax.get_xlabel() == "xx" and ax.get_ylabel() == "yy"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]
    assert [t.get_text() for t in ax.texts] == ["note"] and ax.texts[0].get_position() == (1, 2)
    assert ax.get_xlim() == (0, 4) and ax.get_ylim() == (0, 5)
    assert ax.xaxis.get_gridlines()[0].get_visible()


def test_legend_label_count_rules():
    I, F = figs("figure; hold on; plot(1:3); plot(2:4); plot(3:5); legend('only'); figure; hold on; plot(1:3); plot(2:4); legend({'a', 'b', 'c'});"
                "figure; hold on; plot(1:3, 'DisplayName', 'named'); plot(2:4); legend();")
    assert [t.get_text() for t in F[1].axes[0].get_legend().get_texts()] == ["only"]
    assert [t.get_text() for t in F[2].axes[0].get_legend().get_texts()] == ["a", "b"]
    assert [t.get_text() for t in F[3].axes[0].get_legend().get_texts()] == ["named", "data2"]


def test_tex_labels_become_mathtext():
    I, F = figs("figure; plot(1:3); title('e_y'); xlabel('\\eta_a');")
    assert F[1].axes[0].get_title() == "e$_{y}$" and F[1].axes[0].get_xlabel() == "$\\eta_{a}$"


# ---------------------------------------------------------------------------------------------------- subplot / figures
def test_subplot_layout_and_reuse():
    I, F = figs("figure; subplot(2,2,1); plot(1:3); subplot(2,2,4); plot(3:-1:1); subplot(221); title('first'); subplot(2,2,[3 4]); plot(1:2);"
                "figure; subplot(2,1,1); plot(1); figure(1); a = gca;")
    axs = F[1].axes
    assert len(axs) == 3
    shapes = [ax.get_subplotspec().get_gridspec().get_geometry() for ax in axs]
    assert shapes == [(2, 2)] * 3
    assert axs[0].get_title() == "first" and len(axs[0].lines) == 1
    sp = axs[2].get_subplotspec()
    assert (sp.rowspan.start, sp.rowspan.stop, sp.colspan.start, sp.colspan.stop) == (1, 2, 0, 2)   # cells 3 and 4: the whole bottom row
    assert len(F) == 2 and len(F[2].axes) == 1


def test_figure_name_close_clf_cla():
    I, F = figs("figure('Name', 'my fig'); plot(1:3); figure(2); plot(1:2); clf; plot(1:5); close(2); figure(3); plot(1:3); title('t'); hold on; cla; plot(2:4);")
    assert set(F) == {1, 3} and F[1].get_label() == "my fig"
    assert F[3].axes[0].get_title() == "t" and len(F[3].axes[0].lines) == 1       # cla keeps the title, drops the lines


def test_figure_position_sets_size():
    I, F = figs("figure('Position', [10 10 400 300]); plot(1:3);")
    assert tuple(F[1].get_size_inches()) == (4.0, 3.0)


def test_suptitle():
    I, F = figs("figure; subplot(2,1,1); plot(1:3); sgtitle('all');")
    assert F[1]._suptitle.get_text() == "all"


# ---------------------------------------------------------------------------------------------------- other plot types
def test_bar_geometry_grouped_and_stacked():
    I, F = figs("figure; bar([1 2; 3 4]); figure; bar([1 2 3], 'stacked'); figure; bar(1:3, [1 2 3; 4 5 6; 7 8 9], 'stacked');")
    ax = F[1].axes[0]
    P = [p.get_xy() for p in ax.patches]
    assert len(P) == 4                                          # 2 groups x 2 series
    first = np.array(P[0])[:4]
    assert np.allclose(sorted(set(first[:, 1])), [0, 1])        # the first bar of the first group goes from 0 to 1
    assert np.isclose(first[:, 0].min(), 0.68) and np.isclose(first[:, 0].max(), 0.96)     # Octave's __bar__: 2 grouped series, width 0.8
    assert list(F[1].axes[0].get_xticks()) == [1, 2]
    st = [np.array(p.get_xy())[:4, 1] for p in F[3].axes[0].patches]
    assert [max(st[i]) for i in (3, 4, 6, 8)] == [3, 9, 6, 24]            # stacked: cumulative tops


def test_hist_outputs_and_bars():
    I = interp("[nn, xx] = hist([1 2 2 3 3 3 4 4 4 4], 4); [n2, x2] = hist([0.1 0.5 0.9 0.9], [0 0.5 1]); [n3, x3] = hist([1 1 5], 3, 1);")
    v = I.base.vars
    assert list(np.ravel(v["nn"])) == [1, 2, 3, 4] and np.allclose(np.ravel(v["xx"]), [1.375, 2.125, 2.875, 3.625])
    assert list(np.ravel(v["n2"])) == [1, 1, 2]
    assert np.allclose(np.ravel(v["n3"]), [2 / 3, 0, 1 / 3]) and np.allclose(np.ravel(v["x3"]), [1 + 2 / 3, 3, 4 + 1 / 3])
    I, F = figs("figure; hist([1 2 2 3 3 3 4 4 4 4], 4);")
    ax = F[1].axes[0]
    assert len(ax.patches) == 4
    tops = [np.array(p.get_xy())[:4, 1].max() for p in ax.patches]
    assert tops == [1, 2, 3, 4]
    widths = [np.ptp(np.array(p.get_xy())[:4, 0]) for p in ax.patches]
    assert np.allclose(widths, 0.75)                            # hist bars touch: width = the bin spacing


def test_area_stairs_fill_scatter():
    I, F = figs("figure; area([1 2 3; 1 1 1]'); figure; stairs([1 3 2 5]); figure; fill([0 1 1 0], [0 0 1 1], 'r'); figure; scatter([1 2 3], [3 1 2]);")
    a = F[1].axes[0]
    assert len(a.patches) == 2
    top2 = np.array(a.patches[1].get_xy())
    assert np.allclose(top2[1:4, 1], [2, 3, 4]) and np.allclose(np.array(a.patches[0].get_xy())[1:4, 1], [1, 2, 3])   # stacked areas
    s = F[2].axes[0].lines[0]
    assert np.allclose(xy(s)[0], [1, 2, 2, 3, 3, 4, 4]) and np.allclose(xy(s)[1], [1, 1, 3, 3, 2, 2, 5])
    p = F[3].axes[0].patches[0]
    assert np.allclose(p.get_xy()[:4], [[0, 0], [1, 0], [1, 1], [0, 1]]) and mpl.colors.to_rgb(p.get_facecolor()[:3]) == (1, 0, 0)
    sc = F[4].axes[0].collections[0]
    assert np.allclose(sc.get_offsets(), [[1, 3], [2, 1], [3, 2]])


def test_semilog_and_loglog():
    I, F = figs("figure; semilogy([1 10 100]); figure; loglog(1:3, [1 10 100]);")
    assert F[1].axes[0].get_yscale() == "log" and F[1].axes[0].get_xscale() == "linear"
    assert F[2].axes[0].get_xscale() == "log" and F[2].axes[0].get_yscale() == "log"
    with pytest.raises(M.Unsupported, match="non-positive"):
        figs("figure; semilogy([0 10 100]);")


def test_stairs_with_x_and_spec():
    I, F = figs("figure; stairs([1 2 4], [5 6 7], 'r--');")
    l = F[1].axes[0].lines[0]
    assert np.allclose(xy(l)[0], [1, 2, 2, 4, 4]) and np.allclose(xy(l)[1], [5, 5, 6, 6, 7]) and l.get_linestyle() == "--"


# ---------------------------------------------------------------------------------------------------- outputs that depend on drawn state
def test_limits_outputs_follow_the_record():
    I = interp("figure; plot([1 2 3], [5 7 9]); axis tight; a = axis; x = xlim; y = ylim; figure; plot(1:3); xlim([0 10]); ylim([-1 1]); b = axis;"
               "figure; plot(1:3); axis([0 1 2 3]); c = xlim;")
    v = I.base.vars
    assert list(np.ravel(v["a"])) == [1, 3, 5, 9] and list(np.ravel(v["x"])) == [1, 3] and list(np.ravel(v["y"])) == [5, 9]
    assert list(np.ravel(v["b"])) == [0, 10, -1, 1] and list(np.ravel(v["c"])) == [0, 1]


def test_auto_limits_are_refused():
    for code in ("figure; plot(1:3); x = xlim;", "figure; plot(1:3); a = axis;", "figure; plot(1:3); y = get(gca, 'ylim');"):
        with pytest.raises(M.Unsupported, match="toolkit"):
            interp(code)


def test_tight_limits_grow_with_hold_on_and_render():
    I, F = figs("figure; plot([1 2 3], [1 2 3]); axis tight; hold on; plot([0 5], [0 1]); x = xlim;")
    assert list(np.ravel(I.base.vars["x"])) == [0, 5]
    assert F[1].axes[0].get_xlim() == (0, 5)


# ---------------------------------------------------------------------------------------------------- refusals at render time
def test_unrenderable_calls_run_but_refuse_to_render():
    I = interp("figure; contour([1 2 3; 4 5 6; 7 8 10]); x = 1;")
    assert I.base.vars["x"] == 1
    with pytest.raises(M.Unsupported, match="contour"):
        mlgfx.render_all(I)
    with pytest.raises(M.Unsupported, match="Octave's newplot/reset"):
        figs("figure; title('t'); plot(1:3);")
    with pytest.raises(M.Unsupported, match="Foo"):
        figs("figure; h = plot(1:3); set(h, 'Foo', 1);")
    with pytest.raises(M.Unsupported, match="latex"):
        figs("figure; plot(1:3); title('x', 'Interpreter', 'latex');")
    with pytest.raises(M.Unsupported, match="set\\(0"):
        figs("figure; plot(1:3); set(0, 'DefaultAxesFontSize', 12);")


def test_matplotlib_not_imported_by_running_graphics_code():
    code = ("import sys; from pydyn import matlab as M, mlgfx; M.Interpreter.graphics_enabled = True; I = M.Interpreter(None); "
            "b, f = M.parse('figure; plot(1:3); bar(1:3); hist([1 2 3]); title(\\'x\\'); legend(\\'a\\'); xlim([0 1]);'); I.base.funcs = f; "
            "I.exec_block(b, I.base); assert 'matplotlib' not in sys.modules; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(__file__).resolve().parent.parent))
    assert out.stdout.strip() == "ok", out.stderr


# ---------------------------------------------------------------------------------------------------- dseries
def test_dseries_plot_single_and_dates():
    I, F = figs("a = dseries([1 2 3 4 5 6 7 8 9 10]', dates('2000Q1'), 'x'); figure; h = plot(a); b = dseries([1 2; 3 4; 5 7], dates('2000Q1'), {'u','v'});"
                "figure; plot(b);")
    ax = F[1].axes[0]
    assert np.allclose(xy(ax.lines[0])[1], np.arange(1, 11)) and np.allclose(xy(ax.lines[0])[0], np.arange(1, 11))
    assert ax.get_xlim() == (1.0, 10.0)                                        # axis tight
    assert [t.get_text() for t in ax.get_xticklabels()][:3] == ["2000Q1", "2000Q2", "2000Q3"]
    assert len(F[2].axes[0].lines) == 2 and np.allclose(xy(F[2].axes[0].lines[1])[1], [2, 4, 7])


def test_dseries_tick_labels_follow_positions_unless_replicating_dynare_bug():
    """@dseries/plot.m labels the integer ticks with the first k dates whatever their positions (a Dynare bug); pydyn labels
    tick v with observation v, and reproduces Dynare's labels under pydyn.dynare(..., replicate_dynare_bugs=True)."""
    I, F = figs("a = dseries((1:40)', dates('2000Q1'), 'x'); figure; plot(a);")
    ax = F[1].axes[0]
    ticks = [int(v) for v in ax.get_xticks()]
    assert ticks[0] > 1                                                       # spaced ticks, so the two rules differ
    q = lambda v: f"{2000 + (v - 1) // 4}Q{(v - 1) % 4 + 1}"                  # noqa: E731 - observation v of 2000Q1..
    assert [t.get_text() for t in ax.get_xticklabels()] == [q(v) for v in ticks]
    for r in I._gstate.rec.values():
        if isinstance(r, dict) and r.get("xdates"):
            r["xdates_dynare_bug"] = True
    ax = mlgfx.render_all(I)[1].axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == [q(v) for v in range(1, len(ticks) + 1)]


def test_replicate_dynare_bugs_reaches_the_smoother_default():
    from pydyn import smoother

    class _M:
        statements = []
    m = _M()
    assert smoother._resolve_options(m, {})["replicate_dynare_bugs"] is False
    m._replicate_dynare_bugs = True
    assert smoother._resolve_options(m, {})["replicate_dynare_bugs"] is True
    assert smoother._resolve_options(m, {"replicate_dynare_bugs": False})["replicate_dynare_bugs"] is False


def test_dseries_plot_with_line_spec_and_two_series():
    I, F = figs("a = dseries([1 2 3]', dates('2000Q1'), 'x'); c = dseries([4 5 7]', dates('2000Q2'), 'y'); figure; plot(a, 'r--'); figure; plot(a, c, 'o');")
    l = F[1].axes[0].lines[0]
    assert l.get_linestyle() == "--" and mpl.colors.to_rgb(l.get_color()) == (1, 0, 0)
    l2 = F[2].axes[0].lines[0]
    # aligned on the union of the samples (2000Q1-2000Q4): y against x, NaN where one is missing
    assert np.allclose(xy(l2)[0], [1, 2, 3, np.nan], equal_nan=True) and np.allclose(xy(l2)[1], [np.nan, 4, 5, 7], equal_nan=True)


def test_dseries_plot_errors_like_dynare():
    for code, msg in (("a = dseries([1 2]', dates('2000Q1'), 'x'); b = dseries([1 2 3]', dates('2000Q1'), 'y'); plot(a, b);", "same number of observations"),
                      ("a = dseries([1 2]', dates('2000Q1'), 'x'); b = dseries([1 2; 3 4], dates('2000Q1'), {'y','z'}); plot(a, b);", "same number of variables"),
                      ("a = dseries([1 2]', dates('2000Q1'), 'x'); plot(a, a, a);", "more than two dseries")):
        with pytest.raises(M.MatlabError, match=msg):
            interp(code)


# ---------------------------------------------------------------------------------------------------- results: figures(), print, saveas
def _mod(tmp_path, body, name="f.mod"):
    src = (REF / "ep_back.mod").read_text().replace("extended_path(order=0, periods=40);", "extended_path(order=0, periods=5);\n" + body)
    (tmp_path / name).write_text(src)
    return tmp_path / name


def test_results_figures(tmp_path):
    ws = pydyn.dynare(_mod(tmp_path, "figure(2); plot(Simulated_time_series.Efficiency); title('eff'); legend('Efficiency');"))
    F = ws.figures()
    assert list(F) == [2]
    ax = F[2].axes[0]
    assert ax.get_title() == "eff" and [t.get_text() for t in ax.get_legend().get_texts()] == ["Efficiency"]
    ts = ws.vars["Simulated_time_series"]
    assert np.allclose(xy(ax.lines[0])[1], ts.data[:, ts.names.index("Efficiency")])
    assert [t.get_text() for t in ax.get_xticklabels()][0] == str(ts.init)
    assert not [p for p in tmp_path.iterdir() if p.suffix in (".eps", ".png")]            # nothing is written unless asked


def test_print_and_saveas_write_inside_the_folder(tmp_path):
    body = ("figure(1); plot(Simulated_time_series.Efficiency); title('eff');\n"
            "mkdir('out');\n"
            "print -depsc one\n"
            "print('-dpng', 'out/two');\n"
            "print(1, '-dpdf', 'three.pdf');\n"
            "saveas(1, 'four.svg');\n"
            "saveas(gcf, 'five', 'jpeg');\n"
            "print('-dpng', '-r50', 'six.png');\n"
            "h = figure(7); plot(1:3); saveas(h, 'seven.eps');\n")
    ws = pydyn.dynare(_mod(tmp_path, body))
    for name, magic in (("one.eps", b"%!PS"), ("out/two.png", b"\x89PNG"), ("three.pdf", b"%PDF"), ("four.svg", b"<?xml"), ("five.jpeg", b"\xff\xd8"),
                        ("six.png", b"\x89PNG"), ("seven.eps", b"%!PS")):
        p = tmp_path / name
        assert p.is_file() and p.read_bytes().startswith(magic), name
    import json
    rec = json.loads((tmp_path / "f" / "pydyn_written_files.json").read_text())
    assert "one.eps" in rec and "out/two.png" in rec
    # the same file may be written again by the same run's code
    pydyn.dynare(_mod(tmp_path, "figure(1); plot(1:3); print -depsc one\n"))


def test_print_refuses_foreign_files_and_paths_outside(tmp_path):
    (tmp_path / "keep.png").write_bytes(b"mine")
    with pytest.raises(ResultsError, match="was not written by pydyn"):
        pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); print('-dpng', 'keep.png');"))
    assert (tmp_path / "keep.png").read_bytes() == b"mine"
    for stmt in ("print('-dpng', '../x.png');", "print('-dpng', '/tmp/pydyn_x.png');", "saveas(gcf, '../y.png');", "print('-dpng', 'a*.png');"):
        with pytest.raises(ResultsError, match="plain relative path|leaves the"):
            pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); " + stmt, "g.mod"))
    assert not (tmp_path.parent / "x.png").exists() and not Path("/tmp/pydyn_x.png").exists()
    with pytest.raises(ResultsError, match="directory nope does not exist"):
        pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); print('-dpng', 'nope/x.png');", "h.mod"))
    if (tmp_path / "link").exists():
        (tmp_path / "link").unlink()
    (tmp_path / "outside").mkdir()
    (tmp_path / "link").symlink_to(Path("/tmp"))
    with pytest.raises(ResultsError, match="leaves the"):
        pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); print('-dpng', 'link/pydyn_z.png');", "i.mod"))
    assert not Path("/tmp/pydyn_z.png").exists()


def test_print_refusals(tmp_path):
    for stmt, msg in (("print -dpng", "without a file name"), ("print('-dtiff', 'a.tif');", "not supported"),
                      ("savefig('a');", "cannot write MATLAB/Octave figure files"), ("saveas(gcf, 'a.fig');", "figure file"),
                      ("print('-dpng', '-S100,100', 'a.png');", "not supported"), ("close all; print -dpng a.png", "no figure to print")):
        with pytest.raises((ResultsError, M.Unsupported, M.MatlabError), match=msg):
            pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); " + stmt, "j.mod"))


def test_print_without_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setattr(mlgfx, "_mpl_missing", lambda: True)
    with pytest.raises(ResultsError, match="needs matplotlib"):
        pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); print -dpng a"))
    ws = pydyn.dynare(_mod(tmp_path, "figure; plot(1:3);", "k.mod"))              # drawing nothing still works
    with pytest.raises(M.Unsupported, match="matplotlib is not installed"):
        ws.figures()


def test_deps_is_monochrome(tmp_path):
    pydyn.dynare(_mod(tmp_path, "figure; plot(1:3, 'r'); print -deps a\nprint -depsc b\n"))
    a, b = (tmp_path / "a.eps").read_text(errors="ignore"), (tmp_path / "b.eps").read_text(errors="ignore")
    assert "1 0 0 setrgbcolor" in b and "1 0 0 setrgbcolor" not in a          # -deps prints in grey (Octave's -mono default for eps)


def test_graphics_do_not_change_results(tmp_path):
    plain = pydyn.dynare(_mod(tmp_path, "r = rand(1, 3);"))
    with_gfx = pydyn.dynare(_mod(tmp_path, "figure; plot(1:3); hold on; bar(1:3); title('x'); r = rand(1, 3); print -dpng z\n", "m.mod"))
    assert np.array_equal(np.ravel(plain.vars["r"]), np.ravel(with_gfx.vars["r"]))
    assert np.array_equal(plain.vars["ts1"], with_gfx.vars["ts1"])


# ---------------------------------------------------------------------------------------------------- properties: honoured or refused
def test_set_properties_are_applied_to_the_figure():
    I, F = figs("figure; h = plot(1:3); t = text(1, 1, 'a'); set(t, 'Position', [2 3], 'FontSize', 14); set(h, 'Visible', 'off'); set(gca, 'XTick', [1 3], "
                "'XTickLabel', {'one', 'three'}, 'YScale', 'linear', 'Box', 'off', 'XGrid', 'on'); hold on; bar(1:2); legend('p', 'q'); set(legend, 'Location', 'southwest');")
    ax = F[1].axes[0]
    assert ax.texts[0].get_position() == (2, 3) and ax.texts[0].get_fontsize() == 14
    assert not ax.lines[0].get_visible()
    assert not ax.spines["top"].get_visible()
    assert ax.get_legend()._loc == 3


def test_set_unmodelled_properties_refuse_at_render():
    for code in ("figure; h = bar(1:3); set(h, 'BarWidth', 0.5);", "figure; h = bar(1:3); set(h, 'LineStyle', ':');",
                 "figure; plot(1:3); set(gca, 'TickLength', [0.1 0.1]);", "figure('PaperPosition', [0 0 4 3]); plot(1:3);",
                 "figure; plot(1:3); legend('a'); set(legend, 'TextColor', 'r');", "figure; plot(1:3); axis off;"):
        with pytest.raises(M.Unsupported, match="cannot be rendered"):
            figs(code)


def test_set_errors_like_octave():
    with pytest.raises(M.MatlabError, match="invalid"):
        interp("figure; h = plot(1:3); set(h, 'LineStyle', 'zigzag');")
    with pytest.raises(M.MatlabError, match="invalid parameter/value"):
        interp("figure; h = plot(1:3); set(h, 'LineWidth');")
    with pytest.raises(M.MatlabError, match="invalid handle"):
        interp("set(7.5, 'Color', 'r');")


def test_get_simple_properties():
    I = interp("figure(3); h = plot(1:3); a = gca; ty = get(a, 'type'); ch = get(a, 'children'); same = ch == h; hx = ishold; hold on; hy = ishold; "
               "t = title('abc'); s = get(t, 'string'); n = get(3, 'number'); nxt = get(a, 'nextplot');")
    v = I.base.vars
    assert v["ty"] == "axes" and bool(v["same"]) and not bool(v["hx"]) and bool(v["hy"]) and v["s"] == "abc" and float(v["n"]) == 3 and v["nxt"] == "add"
    with pytest.raises(M.Unsupported, match="no value for this property"):
        interp("figure; plot(1:3); x = get(gca, 'FontName');")


def test_dynare_run_with_graphics_never_imports_matplotlib(tmp_path):
    mod = _mod(tmp_path, "figure; plot(Simulated_time_series.Efficiency); title('x'); hold on; bar(1:3); hist(rand(10, 1)); legend('a');")
    code = (f"import sys, pydyn; ws = pydyn.dynare({str(mod)!r}, quiet=True); assert 'matplotlib' not in sys.modules; "
            "assert list(ws.figures()) == [1]; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(__file__).resolve().parent.parent))
    assert out.stdout.strip() == "ok", out.stderr


# ---------------------------------------------------------------------------------------------------- Dynare's own test files that plot a dseries
@pytest.mark.parametrize("name", ["deterministic_simulations/homotopy", "deterministic_simulations/homotopy_histval", "ecb/backward-models/irf/solow_1"])
def test_dynare_test_files_with_dseries_plots_run_to_the_end(name):
    import os
    import tempfile
    ref = Path(os.environ.get("PYDYN_ACCEPT_REF", "/home/claude/accept_ref"))
    if not (ref / f"{name}.mat").exists():
        pytest.skip("no Dynare reference for " + name)
    if not os.environ.get("DYNARE_PREPROCESSOR") and not Path("/home/claude/dl/src72/build-octave/preprocessor/src/dynare-preprocessor").exists():
        pytest.skip("Dynare 7.2 preprocessor not available")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import accept_sweep as s
    with tempfile.TemporaryDirectory() as out:
        res = s.run_tests([name], out=out, ref=ref, timeout=300)
    assert res[name]["verdict"] in ("match", "partial"), res[name]["detail"]         # before: refused ('plot: an argument of type DSeries')
