"""``create_sur_report``: the report of the SUR estimations of a run.

Port of matlab/ols/create_sur_report.m (Dynare 7.2, Copyright (C) 2017-2025 Dynare Team, GPL-3.0-or-later).
"""
from __future__ import annotations

import numpy as np

from ..dynare_bugs import dynare_bug, scoped
from .report import Report


@scoped
def create_sur_report(results, report=None, compile=True, replicate_dynare_bugs=False):
    """``results``: ``oo_.sur`` as a mapping name -> {neqs, dof, pname, beta, tstat, stderr, R2, adjR2, s2, dw}.

    Dynare 7.2's function stops at its ``addTable`` call (``column_names`` is not an option of a table); pydyn gives the
    column names to ``addData`` and makes the report.  With ``replicate_dynare_bugs`` (here or in ``report``) it stops."""
    if not results:
        print("create_sur_report: to use this function you must have already estimated a SUR model")
        return None
    rep = report if report is not None else Report(replicate_dynare_bugs=replicate_dynare_bugs)
    replicate = replicate_dynare_bugs or rep._replicate
    for name, r in results.items():
        rep.addPage("title", "SUR model " + name.replace("_", "\\_"), "titleFormat", r"\large\bfseries")
        rep.addSection("cols", 1)
        preamble = (f"No. Equations: {int(np.asarray(r['neqs']).reshape(-1)[0])}\\newline Observations: "
                    f"{int(np.asarray(r['dof']).reshape(-1)[0])}\\newline")
        rep.addParagraph("indent", False, "text", preamble)
        rep.addSection("cols", 1)
        columns = ["", "Estimates", "t-statistic", "Std. Error"]
        if dynare_bug("report-sur-column-names", replicate):
            rep.addTable("precision", 5, "column_names", columns)
        rep.addTable("precision", 5)
        pname = list(r["pname"].items) if hasattr(r["pname"], "items") and not isinstance(r["pname"], dict) else list(r["pname"])
        rows = [[str(p).strip(), float(b), float(t), float(s)]
                for p, b, t, s in zip(pname, *(np.asarray(r[k], float).reshape(-1) for k in ("beta", "tstat", "stderr")))]
        rep.addData("data", rows, "column_names", columns)
        rep.addSection("cols", 1)
        num = {k: float(np.asarray(r[k], float).reshape(-1)[0]) for k in ("R2", "adjR2", "s2", "dw")}
        rep.addParagraph("indent", False, "text",
                         f"$R^2$: {num['R2']:f}\\newline $R^2$ Adjusted: {num['adjR2']:f}\\newline $s^2$: {num['s2']:f}\\newline "
                         f"Durbin-Watson: {num['dw']:f}\\newline ")
    rep.write()
    if compile:
        rep.compile()
    return rep
