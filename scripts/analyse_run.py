#!/usr/bin/env python
"""Merge the parts of a run and write one table per dataset: python scripts/analyse_run.py results/<model>/<run-id>
Output: <run>/SUMMARY_<suite>_<dataset>.md (exact + lenient match, agreement with B0). Use this after sharded runs."""
import json, subprocess, sys, os
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
run = Path(sys.argv[1]).resolve()
groups = defaultdict(list)
for rec in sorted(run.glob("asym_*/*/records.jsonl")):
    name = rec.parent.name
    label = name.rsplit("_part", 1)[0]
    groups[(rec.parent.parent.name, label)].append(rec)
for (suite, label), files in groups.items():
    out = run / f"SUMMARY_{suite}_{label}.md"
    cmd = [sys.executable, "-X", "utf8", "followup_analysis.py", label, str(out), *[os.path.relpath(f, REPO / "kv_relay").replace(os.sep, "/") for f in files], "--ref", "B0"]
    subprocess.run(cmd, cwd=REPO / "kv_relay", env={**os.environ, "PYTHONUTF8": "1"})
    print(out.relative_to(REPO), f"({len(files)} part(s))")
