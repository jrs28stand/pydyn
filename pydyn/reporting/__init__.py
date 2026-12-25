"""pydyn's report builder: a port of Dynare 7.2's reporting toolbox (``report``, ``create_sur_report``).

It writes LaTeX source (pgfplots/TikZ) that is, under the same data and options, the source Dynare writes, and calls
pdflatex to make the PDF.  Loaded only when used.  See docs/REPORTING.md.

    from pydyn.reporting import Report, dseries, date_range
    r = Report(title="Forecast")
    r.addPage(title="Output").addSection().addGraph(title="y", data=dseries(y, "2000Q1", ["y"]))
    r.compile()
"""
from .common import AS_DYNARE, date_range
from .graph import Graph, Series
from .page import Page, Paragraph, Section, Vspace
from .report import Report
from .table import Data, Table
from .sur import create_sur_report


def dates(*args):
    """Dynare's ``dates(...)``: ``dates('2000Q1')``, ``dates('2000Q1', '2000Q4')``."""
    from ..matlab import _make_dates
    return _make_dates(list(args))


def dseries(data, first="1Y", names=None, tex=None):
    """A time series object: the columns of ``data`` from the date ``first``, with ``names`` and LaTeX ``tex`` names."""
    import numpy as np
    from ..dseries import DSeries
    data = np.asarray(data, float)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if isinstance(names, str):
        names = [names]
    out = DSeries(data, names or [f"Variable_{i + 1}" for i in range(data.shape[1])], first)
    if tex is not None:
        out.tex = [tex] if isinstance(tex, str) else list(tex)
        if len(out.tex) != out.vobs:
            raise ValueError("dseries: the number of tex names does not match the number of variables")
    return out


__all__ = ["AS_DYNARE", "Data", "Graph", "Page", "Paragraph", "Report", "Section", "Series", "Table", "Vspace",
           "create_sur_report", "date_range", "dates", "dseries"]
