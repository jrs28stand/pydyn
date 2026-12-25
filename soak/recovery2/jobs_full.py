"""Writes jobs_full.txt, the core of the run table in PLAN.md (one job per line, so one failure costs one job)."""
out = []
AB = ["me0-0", "me1-1", "me1-0", "me1-est", "me5-5", "me5-1", "me5-0", "me5-est"]     # methods a, b ("-0": told none)
E = {c: c.replace("-0", "-tiny") for c in AB}                                          # method e needs a positive size
N = dict(borrow=20, nkbase=16, sw=8)
MODELS = ("borrow", "nkbase", "sw")
STARTS = 5                                                      # datasets on which d also starts away from e's estimate


def abe(m, k, c):
    return [f"{m} {k} a {c}", f"{m} {k} b {c}", f"{m} {k} b {c} truth", f"{m} {k} e {E[c]}", f"{m} {k} b {c} from-e"]


for k in range(1, 21):                                          # first the main case, all methods, dataset by dataset
    for m in MODELS:
        if k <= N[m] or m == "nkbase":                          # nkbase: 20 datasets in the main case, as for d
            out += abe(m, k, "me1-1")
    out += [f"borrow {k} d me1-1 from-e-polish", f"borrow {k} c me1-1 from-e-polish", f"nkbase {k} d me1-1 from-e-polish"]
    if k <= STARTS:
        out += [f"borrow {k} d me1-1 polish", f"borrow {k} d me1-1 truth-polish"]
        if k <= 2:
            out.append(f"nkbase {k} d me1-1 truth-polish")
    if k == 5:                                                  # then a first look at the measurement error cases
        out += [j for q in range(1, 6) for m in MODELS for c in AB if c != "me1-1" for j in abe(m, q, c)]
for k in range(1, 21):                                          # the measurement error cases, other datasets
    for m in MODELS:
        if 5 < k <= N[m]:
            out += [j for c in AB if c != "me1-1" for j in abe(m, k, c)]
    out += [f"borrow {k} d {c} from-e-polish" for c in ("me5-5", "me5-1")]
for k in (1, 2, 3):                                             # part 4: MCMC
    for meth in ("b", "e", "d"):
        out.append(f"mcmc borrow {k} {meth} 10000")
open("jobs_full.txt", "w").write("\n".join(out) + "\n")
print(len(out), "jobs")

# 25 December: two faults were found in the particle filter (claude/jdyn-notes-for-pydyn-25dec-evening.md).  Its jobs (c, d and their
# MCMC) wait for the corrected code; a, b and e do not use it and go on.
pf = [j for j in out if j.split()[2] in ("c", "d") or (j.startswith("mcmc") and j.split()[3] == "d")]
open("jobs_later_pf.txt", "w").write("\n".join(pf) + "\n")
open("jobs_full.txt", "w").write("\n".join(j for j in out if j not in set(pf)) + "\n")
print(len(pf), "of them wait in jobs_later_pf.txt")
