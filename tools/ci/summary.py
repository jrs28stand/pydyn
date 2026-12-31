"""A short summary of a run: counts, failures by test file, and the most frequent error lines."""
import collections
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out, name = Path(sys.argv[1]), sys.argv[2]
print(f"## {name}\n")
s = out / "smoke.txt"
print("```\n" + (s.read_text(encoding="utf-8", errors="replace")[-3000:] if s.exists() else "no first run") + "\n```\n")
j = out / "junit.xml"
if not j.exists():
    print("The tests did not finish.")
    sys.exit(0)
n = collections.Counter()
files, errors, failed = collections.Counter(), collections.Counter(), []
for c in ET.parse(j).getroot().iter("testcase"):
    bad = [x for x in c if x.tag in ("failure", "error")]
    kind = "failed" if bad else "skipped" if any(x.tag == "skipped" for x in c) else "passed"
    n[kind] += 1
    if bad:
        files[c.get("classname")] += 1
        first = (bad[0].get("message") or "").strip().splitlines()
        errors[(first[0] if first else "?")[:160]] += 1
        failed.append(f"{c.get('classname')}::{c.get('name')} | {(first[0] if first else '?')[:200]}")
print(f"**{n['passed']} passed, {n['failed']} failed, {n['skipped']} skipped**\n")
if failed:
    print("| Test file | Failures |\n|---|---|")
    print("\n".join(f"| {k} | {v} |" for k, v in files.most_common(40)))
    print("\nMost frequent first lines:\n")
    print("\n".join(f"- {v} x `{k.replace('`', chr(39))}`" for k, v in errors.most_common(25)))
(out / "failed.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
