# Reports (LaTeX / PDF)

`pydyn.reporting` is a port of Dynare 7.2's reporting toolbox (`report` and its pages, sections, graphs, tables, series,
paragraphs and vertical space) and of `create_sur_report`. It writes LaTeX source (pgfplots/TikZ) and calls pdflatex.
It is an optional part, loaded only when used.

## In a .mod file

Dynare's syntax works as it is:

```
r = report();
r = r.addPage('title', {'Results'}, 'titleFormat', {'\large\bfseries'});
r.addSection('cols', 2);
r.addGraph('data', dseries(y, 2000Q1, 'y'), 'title', 'output');
r.addTable('range', 2000Q1:2004Q4);
r.addSeries('data', dseries(y, 2000Q1, 'y'));
r.write();
r.compile();
```

The object is a handle, as in Dynare: `r.addPage()` and `r = r.addPage()` are the same, and calls can be chained.
The function form (`write(r)`, `addPage(r, ...)`) is not available; use `r.write()`.

## From Python

```python
from pydyn.reporting import Report, dseries, date_range

y = dseries(values, "2000Q1", ["y"])
r = Report(title="Forecast", directory="out")
r.addPage(title="Output").addSection(cols=2)
r.addGraph(data=y, title="y", shade=date_range("2003Q1", "2004Q4"))
r.addTable(data=y, precision=2)
r.compile()
```

Methods and option names are Dynare's; options are keywords. Dates are strings (`'2000Q1'`), `dates(...)` or
`date_range(first, last)`. `create_sur_report(results.oo_['sur'])` builds the SUR report.

## What is supported

Every option of the manual's "Reporting" chapter, for `report`, `addPage`, `addSection`, `addGraph`, `addTable`,
`addSeries`, `addData`, `addParagraph`, `addVspace`, `write` and `compile`. Unknown options and wrong values stop with
Dynare's messages. `compile('showReport', ...)` is accepted and nothing is opened (Dynare under Octave opens nothing).

## Differences and refusals

The `.tex` files are those Dynare writes under Octave on the same system, apart from dates and times. As in Dynare they
depend on the operating system (on Windows and macOS pgfplots' `fillbetween` draws the fan charts). The Windows and
macOS text has not been compared with Dynare.

* `compile` needs LaTeX. Without pdflatex it says so; the `.tex` files stay.
* From a .mod file: files are written inside the model's folder only; a file that pydyn did not write is never
  overwritten; `compiler` must be pdflatex, lualatex or xelatex (on the PATH, or a full path outside the folder); shell
  escape is off. From Python there are no such limits.
* In Python, `Report(directory=...)` is relative to the current folder.
* A missing compiler is found before LaTeX runs; a compiler given by the .mod file runs with `-no-shell-escape
  -interaction=nonstopmode`, which Dynare does not pass.

## Dynare's bugs

pydyn corrects these and warns when a run reaches one; `replicate_dynare_bugs=True` (of `pydyn.dynare`, `Report` or
`create_sur_report`) gives Dynare's result. Each was checked in Octave. Details: [DYNARE_BUGS.md](DYNARE_BUGS.md).

| bug | Dynare 7.2 | pydyn |
|---|---|---|
| [`report-writecsv-file-name`](DYNARE_BUGS.md#dynare-bug-report-writecsv-file-name) | `writeCSV` writes to the current folder, as `dynare_series.csv` when no name is given | `<directory>/<graphDirName or tableDirName>/<name>.csv` |
| [`report-compile-errors-ignored`](DYNARE_BUGS.md#dynare-bug-report-compile-errors-ignored) | with `showOutput`, a failed LaTeX run is reported as a success | an error |
| [`report-vspace-ends-section`](DYNARE_BUGS.md#dynare-bug-report-vspace-ends-section) | `addVspace` in a section of several columns drops every later element | the section goes on |
| [`report-data-table-title-dropped`](DYNARE_BUGS.md#dynare-bug-report-data-table-title-dropped) | a table filled with `addData` has no title | the title is printed |
| [`report-latex-page-path`](DYNARE_BUGS.md#dynare-bug-report-latex-page-path) | a `latex` page does not compile unless `directory` is `.` | it compiles |
| [`report-graph-without-options`](DYNARE_BUGS.md#dynare-bug-report-graph-without-options) | a graph added without any option stops the run | written |
| [`report-fan-chart-renames-series`](DYNARE_BUGS.md#dynare-bug-report-fan-chart-renames-series) | a fan chart renames the caller's series to `1`, `2`, ... | names kept |
| [`report-sur-column-names`](DYNARE_BUGS.md#dynare-bug-report-sur-column-names) | `create_sur_report` always stops | the report is made |
