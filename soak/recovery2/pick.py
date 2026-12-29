"""The fit that counts for each model, method and dataset (as report2.collect), one case: pick.py CASE OUT"""
import json, sys
best = {}
for r in map(json.loads, open("data/fits.jsonl")):
    v, m = r["variant"], r["method"]
    if r["case"] != sys.argv[1] or r.get("estimate") is None or "single" in r["key"]:
        continue
    if m in "ae" and v != "base" or m == "d" and v != "from-e-polish" or m == "c" and v not in ("polish", "from-e-polish"):
        continue
    k = r["model"], m, r["dataset"]
    if k not in best or m in "bc" and r["ll"] > best[k]["ll"]:
        best[k] = r
open(sys.argv[2], "w").writelines(json.dumps(r) + "\n" for r in best.values())
print(len(best))
