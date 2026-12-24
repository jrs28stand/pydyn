"""Writes jobs_full.txt, the core of the run table in PLAN.md (one job per line, so one failure costs one job)."""
out = []
AB = ["me0-0", "me1-1", "me1-0", "me1-est", "me5-5", "me5-1", "me5-0", "me5-est"]     # methods a, b ("-0": told none)
E = {c: c.replace("-0", "-tiny") for c in AB}                                          # method e needs a positive size
N = dict(borrow=20, nkbase=16, sw=8)
for k in range(1, 21):
    for m in ("borrow", "nkbase", "sw"):                       # part 1, dataset by dataset so that a part run is usable
        if k > N[m]:
            continue
        for c in AB:
            out += [f"{m} {k} a {c}", f"{m} {k} b {c}", f"{m} {k} b {c} truth", f"{m} {k} e {E[c]}", f"{m} {k} b {c} from-e"]
for k in range(1, 21):                                          # part 2: particle filters, borrow
    for c in ("me1-1", "me5-5", "me5-1"):
        out.append(f"borrow {k} d {c} from-e-polish")
    out.append(f"borrow {k} c me1-1 from-e-polish")
for k in range(1, 21):                                          # part 3: particle filter order 2, nkbase
    out.append(f"nkbase {k} d me1-1 from-e-polish")
for k in (1, 2, 3):                                             # part 4: MCMC
    for meth in ("b", "e", "d"):
        out.append(f"mcmc borrow {k} {meth} 10000")
open("jobs_full.txt", "w").write("\n".join(out) + "\n")
print(len(out), "jobs")
