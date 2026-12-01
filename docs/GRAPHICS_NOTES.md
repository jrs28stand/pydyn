# Graphics calls in .mod code: notes

Code: `pydyn/mlgfx.py` (record, Octave semantics), `pydyn/mlgfx_render.py` (matplotlib, imported on request only),
`Results.figures()` in `pydyn/figures.py`. Tests: `tests/test_mlgfx.py`, `tests/test_mlgfx_render.py`.

## Design

* Every graphics call is recorded in a table of figures and objects (figure = integer handle, other objects negative fractional
  handles, as before). The record follows the Octave 8.4 sources (`plot.m`, `__plt__.m`, `__pltopt__.m`, `newplot.m`, `__bar__.m`,
  `hist.m`, `stairs.m`, `area.m`, `legend.m`, `axis.m`, `xlim.m`, `print.m`, `saveas.m`, `cla.m`, `clf.m`): line-spec decoding,
  how many lines a call makes, colour order (`ColorOrderIndex` advances only when no colour is given), `hold` and the replacement of
  children, the bar rectangles, the hist bins, legend label rules, the file-name rules of `print`.
* Nothing is drawn while the file runs and matplotlib is not imported (tested in a subprocess, also through `pydyn.dynare()`).
  Figures are built from the record when `print`/`saveas` writes an image or when `ws.figures()` is called, with matplotlib's OO API
  (`Figure` + Agg canvas; no `pyplot`, nothing registered globally).
* Graphics never touch `oo_`/`M_`/`options_` or the random stream (a test compares `rand` draws with and without graphics calls).

## What is rendered

`figure` (Name, Position in pixels, Color), `subplot` (m,n,p, `subplot(mnp)`, vector `p` = bounding rectangle, reuse of axes),
`plot`/`line`/`semilogx`/`semilogy`/`loglog` (vectors, matrices = one line per column, x/y pairs, several pairs, line specs, property
pairs), `hold`, `bar`/`barh` (grouped, stacked, width, colour, exact Octave rectangles), `hist` (with and without outputs; the
outputs are computed as in `hist.m`), `area` (stacked), `stairs`, `fill` (colour specs), `scatter` (size, colour, `filled`, marker),
`title`/`xlabel`/`ylabel`/`text`/`sgtitle`/`suptitle` (TeX subset: Greek letters, `_x`, `^{..}`), `legend` (labels as strings or cell,
Location, Orientation, boxon/boxoff, show/hide/off), `grid`, `box`, `axis` (limits, tight, padded, auto, manual, xy/ij, on/off refused
for off), `xlim`/`ylim`, `set`/`get` on the properties below, `clf`, `cla`, `close`, `gca`/`gcf`/`ishold`/`ishandle`...

Properties honoured by `set`: line (Color, LineStyle, LineWidth, Marker, MarkerSize, MarkerFaceColor, MarkerEdgeColor, DisplayName, Visible,
XData, YData), patch/bar/area (FaceColor, EdgeColor, LineWidth, FaceAlpha, Visible), text (String, FontSize, FontWeight, FontName,
FontAngle, Color, Rotation, alignments, Interpreter, Position, Visible), axes (FontSize/Name/Weight, Box, XGrid/YGrid/minor, XScale/YScale,
XDir/YDir, NextPlot, Position (normalized), ColorOrder, XTick/YTick, XTickLabel/YTickLabel, XLim/YLim and their modes, TickDir,
X/YLimitMethod), figure (Name, Position, Color), legend (Location, Box, Visible, Orientation, FontSize, String). `Tag`, `UserData`,
`NumberTitle`, `MenuBar`, `ToolBar`... are stored without effect. Every other property marks the object unrenderable (see below).

`plot` of a `dseries` follows `@dseries/plot.m`: one variable = `plot(o.data, args...)`; several = all columns (extra arguments are not
interpreted, with a warning appended to the results' `warnings` list); then `axis tight` and integer x ticks whose labels are the first dates
(`strings(o.dates(1:k))`). Two dseries: aligned on the union of the samples, second against first; both must have the same number of
variables and observations (Dynare's error messages). **Dynare quirk, reproduced on purpose:** the labels are the *first k dates*
whatever the tick positions are, so with ticks at 5, 10, 15 the labels are dates 1, 2, 3. The tick positions are matplotlib's integer
ticks (Octave's come from its toolkit). If the coordinator prefers correct labels, it is a one-line change in `mlgfx_render._draw_axes`
(`xdates`).

## What is refused, and where

1. **At the call** (like Octave's own errors, or pydyn's rule for outputs): `get` of a property pydyn has no value for, `xlim`/`ylim`/
   `axis` with an output when the limits are automatic (Octave's values come from the toolkit's nice-number heuristics; they are answered
   after `axis tight` = data extent, after `xlim([a b])`/`axis([...])`, and `axis manual`), `savefig`/`hgsave`/`export_fig`/
   `exportgraphics`, `print` without a file name (Octave sends it to the printer), unsupported print devices/options (`-dtiff`,
   `-S`, `-landscape`, `-append`, `-mono`...), `plot` argument forms pydyn cannot interpret (cells, complex data), a dseries other than
   the first argument of `plot`.
2. **At render time** (`print`, `saveas`, `figures()`): objects *recorded but unrenderable*. The .mod file keeps running (a file that
   plots with an unsupported call and never writes an image still completes, as before), but a figure that contains one is refused with
   the reason: `contour`, `surf`, `mesh`, `patch`, `quiver`, `errorbar`, `plot3`, `pie`, `stem`, `histogram` (not in Octave 8.4, the
   reference), `fplot`..., unmodelled properties, `fill` with a colour index, `latex` text or TeX markup beyond Greek/sub/superscripts,
   log axes with non-positive data, annotation/colorbar, `set(0, ...)`, legend locations "outside"/"none", **and a plot into an axes
   that already had a title/labels/legend/limits/grid with `hold off`** (Octave's `newplot` calls `reset`; whether the title survives
   depends on the toolkit, and the Octave on this machine has no graphics toolkit to check; the call order "plot, then title" is fine),
   and objects added after `legend` (Octave's legend autoupdate labels them from its own counter).
   This is a deliberate softening of "refuse the call": a refused `contour` would stop files that merely plot and never write.
   Say if you prefer the strict reading.

## Octave vs MATLAB differences that were followed (Octave is the reference)

* Trailing properties of `plot(x1, y1, 'r', x2, y2, 'k', 'LineWidth', 2)` apply to the pair they follow (Octave's `__plt__`), not to all lines.
* Line specs: Octave's colour letters `k r g b y m c w` and its markers `+o*.x|_sd^v><ph` only.
* `deps`/`ps`/`eps2` are written in grey (Octave's default for them; `-color` keeps colour), `epsc`/`psc` in colour.
* `hist` bins use Octave's centres; for 11 or more bins Octave counts with a `ceil` formula that can differ from `y <= cutoff` on exact ties.
* `bar` sets the x limits to manual and x ticks for up to 15 integer positions (as `__bar__.m`); the limits themselves are Octave's auto
  values and are therefore not answerable by `xlim`.

## Sandbox (images)

`print`/`saveas` go through the same sandbox as `save`/`copyfile`: only a plain relative path inside the .mod file's folder (subfolders
allowed, symlinks leaving the folder refused, no `..`, no absolute paths, no wildcards); the target folder must exist (Octave's error);
an existing file is overwritten only if `pydyn.dynare()` wrote it (SHA-256 record in `<name>/pydyn_written_files.json`, also those of
sibling models) and nobody changed it; the new file is recorded. Name rules as Octave: no dot in the name appends the device suffix
(`print -depsc a` writes `a.eps`; `saveas(h, 'a', 'jpeg')` writes `a.jpeg`), no device takes the extension, no extension and no device
means `psc`. Devices: png, jpeg/jpg, svg, pdf, eps, eps2, epsc, epsc2, ps, ps2, psc, psc2; `-r<dpi>`, `-f<n>`, `-color`. Without matplotlib:
"print/saveas: writing images needs matplotlib" (no file is written); the run itself is unaffected.

## Verdicts (acceptance runner, files with graphics calls; before = `/home/claude/sweep_algo2/_verdicts.json`)

| file | before | after |
|---|---|---|
| deterministic_simulations/homotopy | refused (`plot: an argument of type DSeries`) | match |
| deterministic_simulations/homotopy_histval | refused (same) | match |
| ecb/backward-models/irf/solow_1 | refused (same) | match |
| ep/rbcii, lmmcp/rbcii | match | match |
| forecast/Hansen_exo_det_forecast, kalman_filter_smoother/gen_data | partial | partial (same fields) |
| model-inversion/nk-1/invert, nk-2/invert | refused (model_inversion of a model with leads) | refused (same, not graphics) |
| estimation/system_prior_restriction/Gali_2015, occbin/filter/NKM_0_std_shocks, NKM_calib_smoother, steady_state/Gali_2015_chapter_6_4 | refused | refused (other reasons: `prior_posterior_function`, occbin estimation, `smoother_redux`, `dyntable`) |
| occbin/filter/NKM | dynare-failed (timeout) | unchanged |
| estimation/univariate/bayesian*, pac/trend-component-28/example1-6, kalman_skewed/ireland2004_stoch_simul | excluded | excluded |

`ecb/backward-models/solow_forecast` is not in the acceptance manifest; run by hand it completes and `ws.figures()` gives one figure with
the three forecast lines. No Dynare test file uses `print`/`saveas`/`savefig`.

## Open points

* Octave has no graphics toolkit here, so nothing graphical could be compared with Octave's output; the semantics rest on the `.m` sources
  of Octave 8.4 and the data checks in the tests, not on images. Line widths are drawn twice as wide in points as Octave's units (0.5 default).
* Tick positions and automatic limits are matplotlib's. The dseries tick-label quirk above.
* `subplot` spacing is matplotlib's constrained layout, not Octave's margins; `axes('Position', ...)` and `subplot(..., 'Position')` are refused.
* Not done: `plotyy`, `yyaxis`, 3-D plots, `contour`, `errorbar`, images (`imagesc`), `findobj`/`findall`, `text` with a vector of positions,
  `axes(...)` creation with properties, `colorbar`/`annotation`, `gtext`, UI objects.
* The recorded state is per interpreter; a second `pydyn.dynare()` run has its own figures.
