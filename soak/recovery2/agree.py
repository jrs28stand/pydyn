"""Recorded likelihoods of an earlier pydyn (data/port_timing.jsonl: dataset 1, truth, 1% ME, native draws) recomputed with
the pydyn now checked out: agree.py -> data/agree.jsonl.  Also every finite one of failures.jsonl (ensemble, truth)."""
import json
from fit2 import *

rows = [json.loads(l) for l in open(DATA / "port_timing.jsonl")]
with open(DATA / "agree.jsonl", "a") as out:
    for r in rows:
        if r["port"] != "pydyn":
            continue
        P = Problem(r["model"], 1, r["method"], "me1-1")
        l = P(to_x(P.names, P.truth))
        new = None if l is None else float(l.sum())
        rec = dict(model=r["model"], method=r["method"], before=r["ll"], now=new, pydyn=PYDYN)
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
    # the pilot fits of pydyn, at their estimates
    for line in open(DATA / "pilot_fits.jsonl"):
        r = json.loads(line)
        P = Problem(r["model"], 1, r["method"], r["case"])
        if P.names != r["names"]:            # the pilot estimated every parameter; FIXED has since been set
            FIXED[r["model"]] = FIXED_A[r["model"]] = ()
            P = Problem(r["model"], 1, r["method"], r["case"])
        l = P(np.array(r["x"]))
        rec = dict(model=r["model"], method=r["method"] + " at " + r["variant"] + " estimate", before=r["ll"],
                   now=None if l is None else float(l.sum()), pydyn=PYDYN)
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
    # ensemble filter at the truth, every dataset of failures.jsonl
    for line in open(DATA / "failures.jsonl"):
        r = json.loads(line)
        name, share, k = r["key"].split("|")
        levels, var = observed(name, int(k), float(share))
        e = enkf_est(name, 2)
        tr, Q, rows, ys = problem(e, truth(e))
        try:
            new = en.enkf_filter(tr, (levels - ys).T, np.diag(var), Q, en.settings(dict(members=400), ""), obs_rows=rows).log_likelihood
        except Exception as x:
            new = None
        rec = dict(model=name, method=f"e truth me{share} ds{k}", before=r.get("ll"), now=new, pydyn=PYDYN)
        out.write(json.dumps(rec) + "\n")
        out.flush()
