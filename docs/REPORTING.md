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

## Places where Dynare looks wrong

pydyn does as Dynare does in both modes. Removing a key from `pydyn.reporting.AS_DYNARE` gives the corrected behaviour.
Each was checked in Octave. They are not yet in the bug registry.

| key | Dynare 7.2 | corrected |
|---|---|---|
| `report_writecsv_file_name` | `writeCSV` writes to the current folder, as `dynare_series.csv` when no name is given, so files overwrite each other | `<graphDirName or tableDirName>/<name>.csv` |
| `report_compile_errors_ignored` | under Octave with `showOutput`, a failed LaTeX run prints "Your compiled report is located here" | an error |
| `report_vspace_ends_section` | `addVspace` in a section of two or more columns drops every later element | the section goes on |
| `report_data_table_title_dropped` | a table filled with `addData` has no title | the title is printed |
| `report_latex_page_path` | a `latex` page is `\input` with `directory` in front, so compiling fails unless `directory` is `.` | path relative to `directory` |
| `report_graph_without_options` | `addGraph()` with no option cannot be written (`'{' undefined ...`) | written |
| `report_fan_chart_renames_series` | a fan chart renames the caller's series to `1`, `2`, ... | names kept |
| `create_sur_report_column_names` | `create_sur_report` always stops: `column_names is not a recognized option` | the report is made |
