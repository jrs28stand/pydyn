# Colours of the figures

pydyn's own addition: Dynare has no such option. It covers the figures that colour categories: shock decompositions (all
variants, also expanded and detail figures), the Markov-switching variance decomposition, OccBin/ppf regimes, `plot_contributions`,
the shock decomposition of backward-looking models, the report builder's graphs and `plot_trace`.
Impulse responses, forecasts and lines a `.mod` file draws itself with `plot` keep their colours.

![The main lists at 25 categories](palettes.png)

*`pydyn.palettes.show()` draws this picture; a list shorter than 25 ends early.*

## Choosing a list

For a whole run:

```matlab
options_.palette = 'okabe_ito';              // in the .mod file
```
```python
pydyn.dynare("model.mod", palette="okabe_ito")
```

For one figure: the `colormap` option of `plot_shock_decomposition` (and of the realtime, initial-condition and squeeze variants) takes
a list name, a variable of the workspace or an n x 3 matrix. From Python: `plot_shock_decomposition(..., palette=)`,
`plot_trace(..., palette=)`, `Report(palette=)`.

A list may be:

| list | colours | colour-blind safe |
|---|---|---|
| `okabe_ito` | 8 | yes, designed for it |
| `petroff6`, `petroff8`, `petroff10` | 6, 8, 10 | designed with accessibility in mind |
| `Dark2`, `Set2` | 8 | only for up to 3 categories (ColorBrewer's rating) |
| `Paired` | 12 | only for up to 4 categories (ColorBrewer's rating) |
| `pydyn` (first eight of the default) | 8 | neighbouring colours checked |
| `tab10`; `tab20`, `tab20b`, `tab20c` | 10; 20 | no |
| `Set1`, `Pastel1`; `Accent`, `Pastel2`; `Set3` | 9; 8; 12 | no |
| `lines`, `distinguishable` (Dynare's `distinguishable_colors`) | 7; any | no |
| `viridis`, `cividis` and other continuous maps, `parula`, `greyscale` | any (sampled) | `viridis` and `cividis` are built for it, but neighbours get close with many categories |

Also every name of `matplotlib.color_sequences` and `matplotlib.colormaps` (older matplotlib lacks `okabe_ito` and `petroff`; pydyn has
its own `okabe_ito`), and any sequence of colours or hex codes, e.g. the objects of `palettable`, `colorcet`, `cmcrameri` or `seaborn`
(none of them is needed).

In the decomposition figures, the greys of a named list (`tab10`, `tab20`, `Set1`, `Set2`, `Dark2`, `petroff` ...) are left to
"Initial values", "All shocks" and "Others": the list then counts as that much shorter. A matrix or a list of your own is taken as it is.

With more than 18 components the initial-condition decomposition shows, as in Dynare, the 16 largest of each variable, "Others" and
"All shocks"; `plot_shock_decomposition(screen_shocks)` does the same for shocks.

## Own lists and fixed colours

```matlab
options_.palettes.house = {'#003366', '#cc6600', '#339966'};
options_.palette = 'house';
options_.palette_pins.eps_m = 'red';         // this shock or group is always red
```
```python
pydyn.palettes.register("house", ["#003366", "#cc6600", "#339966"])
pydyn.palettes.pin("eps_m", "red")           # for the Python session; pydyn.palettes.unpin() removes pins
pydyn.dynare("model.mod", palette="house", palette_pins={"eps_m": "red"})
```

A list colour close to a pinned one is skipped.

## Which colour a shock gets

A colour belongs to the shock (or group, or variable), not to its place in a figure: the i-th shock of the model has the i-th colour of
the list, also when other shocks are left out.

## Too few colours

None of the figures listed at the top stops for want of colours or repeats them unnoticed.

- No list chosen: up to eight categories the figures look as before. With more, pydyn goes on with further colours of moderate
  strength (hatched from the 13th in its own figures). The Dynare-style decomposition figures of a `.mod` file keep Dynare's colours up to 20 components and
  get further, hatched colours beyond.
- A chosen list that is too short: the colours start again, hatched, and a `PaletteWarning` says once per run how many colours the
  list has and how many are needed. The report builder's lines are dashed or dotted instead of hatched.

Colours are hard to tell apart beyond about twelve categories; a `shock_groups` block with `use_shock_groups` reads better.
In the figures of a `.mod` file a group has the colour of its place in the block, as in Dynare; `options_.palette_pins.<group>` pins
one by its label (a label that can be a field name), and a chosen palette or `colormap` colours the groups as it colours shocks. `detail_plot` has two greys, as in Dynare.
