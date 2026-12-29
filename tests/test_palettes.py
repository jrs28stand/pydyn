"""The colour lists of the figures (pydyn.palettes, docs/PALETTES.md)."""
import warnings

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")

import pydyn  # noqa: E402
from pydyn import palettes, plotting, smoother  # noqa: E402
from pydyn.palettes import PaletteWarning, Scheme, to_rgb  # noqa: E402

EIGHT = [to_rgb(c) for c in palettes.PYDYN]


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PaletteWarning)
        return fn()


def test_default_list_goes_on_without_a_warning():
    for n in (5, 8, 12, 25, 60):
        got = _quiet(lambda: Scheme().assign(range(n)))
        colour = [c for c, _ in got.values()]
        assert colour[:8] == EIGHT[:n] and len(set(colour)) == n
        assert [bool(h) for _, h in got.values()] == [i >= 12 for i in range(n)]


@pytest.mark.parametrize("palette", ["okabe_ito", "OKABE_ITO", [(1, 0, 0), "#00ff00"], np.eye(3), np.eye(3) * 255])
def test_a_short_list_warns_once_and_hatches(palette):
    run = type("Run", (), {})()
    scheme = Scheme(palette, run=run)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = scheme.assign(range(12))
        Scheme(palette, run=run).assign(range(13))          # another figure of the run
    assert len(w) == 1 and "12 are needed" in str(w[0].message)
    m = len(palettes.colours(palette, 12))
    assert got["0"][0] == got[str(m)][0] and not got["0"][1] and got[str(m)][1]
    _quiet(lambda: Scheme(palette).assign(range(m)))
    _quiet(lambda: Scheme(palette).assign(range(12), shown=range(m)))    # nothing shown repeats


def test_names_continuous_maps_and_unknown_names():
    assert len(set(_quiet(lambda: Scheme("viridis").assign(range(40))).values())) == 40
    assert len(set(palettes.colours("greyscale", 6))) == 6
    assert len(palettes.colours("Set1", 3)) == 9 and len(palettes.colours("tab20", 3)) == 20
    jet = np.array(palettes.colours("jet", 64))
    assert palettes.colours(jet, 3) == [tuple(jet[0]), pytest.approx(tuple((jet[31] + jet[32]) / 2)), tuple(jet[-1])]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = Scheme("no such list").assign(range(3))
    assert "unknown" in str(w[0].message) and [c for c, _ in got.values()] == EIGHT[:3]
    palettes.register("mine", ["red", "blue"])
    try:
        assert palettes.colours("mine", 2) == [(1, 0, 0), (0, 0, 1)] and "mine" in palettes.names()
    finally:
        del palettes._REGISTERED["mine"]


def test_a_pinned_colour_is_taken_out_of_the_list():
    got = Scheme(pins={"b": palettes.PYDYN[0]}).assign(["a", "b", "c"])
    assert got["b"][0] == EIGHT[0] and got["a"][0] == EIGHT[1] and EIGHT[0] not in (got["a"][0], got["c"][0])
    palettes.pin("c", "black")
    try:
        assert Scheme().assign(["a", "b", "c"])["c"][0] == (0, 0, 0)
    finally:
        palettes.unpin()


def _decomposition(n):
    z = np.ones((1, n + 2, 6))
    z[:, n + 1] = n + 1
    return smoother.ShockDecomposition(z=z, endo_names=["y"], columns=[f"e{i}" for i in range(n)] + ["initial_conditions", "smoothed"])


def _faces(fig):
    """{legend label: colour of its bars}."""
    ax = fig.axes[0]
    return {c.get_label(): tuple(round(v, 4) for v in c.patches[0].get_facecolor()[:3]) for c in ax.containers}


def test_a_shock_keeps_its_colour_when_others_are_grouped_or_left_out():
    import matplotlib.pyplot as plt
    d = _decomposition(12)
    full = _faces(plotting.plot_shock_decomposition(d, palette="Paired")[0])
    part = _faces(plotting.plot_shock_decomposition(d, palette="Paired", groups={"A": ["e1"], "B": [f"e{i}" for i in range(4, 8)]},
                                                    expand="B")[0])
    assert all(part[f"e{i}"] == full[f"e{i}"] for i in range(4, 8))
    assert full["Initial values"] == tuple(round(v, 4) for v in to_rgb(plotting.DECOMP_NEUTRAL["initial"]))
    groups = {"A": ["e0"], "B": ["e1"]}
    pinned = _faces(plotting.plot_shock_decomposition(d, groups=groups, pins={"B": "black"})[0])
    assert pinned["B"] == (0, 0, 0)
    plt.close("all")


MOD = """var y z0 z1 z2; varexo e0 e1 e2;
model; y = z0+z1+z2; z0 = .5*z0(-1)+e0; z1 = .6*z1(-1)+e1; z2 = .7*z2(-1)+e2; end;
shocks; var e0; stderr .1; var e1; stderr .1; var e2; stderr .1; end;
varobs y;
verbatim;
y = [0.1 -0.2 0.3 0.1 -0.1 0.2 0.0 -0.3]';
save('data.mat','y');
cm = [1 0 0; 0 0 1];
end;
%s
calib_smoother(datafile=data);
shock_decomposition(datafile=data) y;
plot_shock_decomposition%s y;
"""


def _fills(tmp_path, pre="", opt="", **kw):
    import pydyn
    (tmp_path / "m.mod").write_text(MOD % (pre, opt))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, nograph=False, **kw)
    fig = r.gfx.figures[-1]
    legend = [a[2] for kind, a, _ in fig.calls if kind == "fill"][-4:]      # the legend boxes, from the last component up
    return r, legend, [str(x.message) for x in w if issubclass(x.category, PaletteWarning)]


def test_mod_route(tmp_path):
    _, plain, said = _fills(tmp_path)
    assert plain == [4, 3, 2, 1] and not said                       # fill(x, y, k), as Dynare
    grey = to_rgb(plotting.DECOMP_NEUTRAL["initial"])
    r, got, said = _fills(tmp_path, pre="options_.palette = 'okabe_ito';\noptions_.palette_pins.e1 = 'black';")
    assert got == [grey, to_rgb(palettes.OKABE_ITO[2]), (0, 0, 0), to_rgb(palettes.OKABE_ITO[0])] and not said
    assert r.model._palette_settings["palette"] == "okabe_ito"
    _, got, said = _fills(tmp_path, opt="(colormap = cm)")          # a variable of the workspace
    assert got == [grey, (1, 0, 0), (0, 0, 1), (1, 0, 0)] and len(said) == 1 and "2 colours and 3" in said[0]
    _, got, _ = _fills(tmp_path, pre="options_.palettes.mine = {'#00ff00','#ff0000','#0000ff'};", opt="(colormap = mine)")
    assert got[1:] == [(0, 0, 1), (1, 0, 0), (0, 1, 0)]
    _, got, _ = _fills(tmp_path, palette=["#111111", "#222222", "#333333"], palette_pins={"e0": "white"})
    assert got[1:] == [to_rgb("#333333"), to_rgb("#222222"), (1, 1, 1)]
    # numeric matrices written by MATLAB lines: a list, an own list and a pinned colour keep their rows
    rows = "[1 0 0; 0 1 0; 0 0 1]"
    for pre, opt in ((f"options_.palette = {rows};", ""), (f"options_.palettes.m3 = {rows};", "(colormap = m3)")):
        _, got, said = _fills(tmp_path, pre=pre, opt=opt)
        assert got[1:] == [(0, 0, 1), (0, 1, 0), (1, 0, 0)] and not said, (pre, got)
    _, got, _ = _fills(tmp_path, pre="options_.palette_pins.e1 = [0.2 0.4 0.6];")
    assert (0.2, 0.4, 0.6) in got


def test_report_series(tmp_path):
    from pydyn.reporting import Report, dseries

    def lines(**kw):
        r = Report(directory=str(tmp_path), showOutput=False, **kw)
        r.addPage()
        r.addSection()
        r.addGraph()
        for i, extra in enumerate(({}, {}, {"graphLineColor": "green"})):
            r.addSeries("data", dseries(np.arange(3.0), "2000Q1", [f"s{i}"]), **extra)
        r.write()
        text = next(tmp_path.rglob("graph_pg*.tex")).read_text()
        return [s.split("]")[0] for s in text.split("\\addplot")[1:]]
    assert [s.split(",")[0] for s in lines()] == ["[color=black", "[color=black", "[color=green"]
    got = lines(palette=["red"])
    assert "rgb,255:red,255;green,0;blue,0" in got[0] and "solid" in got[0] and "dashed" in got[1] and "color=green" in got[2]


def test_default_colours_are_calm_and_named_greys_are_left_to_the_neutral_band():
    first = [to_rgb(c) for c in palettes.DEFAULT]
    more = palettes.series_colours(30, first)
    lab = palettes._oklab(np.array(more[len(first):]))
    assert np.hypot(lab[:, 1], lab[:, 2]).max() <= palettes.CHROMA_CAP + 1e-3 and len(set(more)) == 30
    assert more[:20] == palettes.series_colours(20, first)                  # an entity keeps its colour
    for name, usable in (("Set1", 8), ("tab10", 9), ("tab20", 18)):
        got = palettes.Scheme(name).assign(range(usable), neutral=True)
        assert not any(palettes._greyish(c) for c, _ in got.values()) and not any(h for _, h in got.values()), name
        with pytest.warns(PaletteWarning, match=f"{usable} colours besides its greys"):
            palettes.Scheme(name).assign(range(usable + 1), neutral=True)
    grey = (0.6, 0.6, 0.6)
    assert palettes.Scheme([grey]).assign("a", neutral=True)["a"][0] == grey
    assert palettes.Scheme("mine", own={"mine": [grey]}).assign("a", neutral=True)["a"][0] == grey


def test_mod_route_screens_more_than_18_components(tmp_path):
    pytest.importorskip("matplotlib")
    names = [f"e{i}" for i in range(20)]
    zs = [f"z{i}" for i in range(20)]
    (tmp_path / "d.csv").write_text("y\n" + "\n".join(str(v) for v in 0.3 * np.random.default_rng(1).standard_normal(24)))
    (tmp_path / "m.mod").write_text(
        f"var y {' '.join(zs)};\nvarexo {' '.join(names)};\nmodel;\ny = {' + '.join(zs)};\n"
        + "".join(f"{z} = 0.5*{z}(-1) + (1+{i}/10)*{e};\n" for i, (z, e) in enumerate(zip(zs, names)))
        + "end;\nshocks;\n" + "".join(f"var {e}; stderr 0.1;\n" for e in names) + "end;\nvarobs y;\n"
        + "calib_smoother(datafile=d);\nshock_decomposition(datafile=d) y;\nplot_shock_decomposition(screen_shocks) y;\n"
        + "initial_condition_decomposition y;\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "m.mod", nograph=False, quiet=True)
    figs = [f for f in r.gfx.figures if "SCREEN" in f.name]
    assert len(figs) == 2
    for f, last in zip(figs, ("Initial values", "All shocks")):
        legend = [c[1][2] for c in f.calls if c[0] == "text"]
        assert len(legend) == 18 and legend[:2] == [last, "Others"], legend
    assert len(list((tmp_path / "m" / "graphs").glob("*_SCREEN_*"))) == 2
