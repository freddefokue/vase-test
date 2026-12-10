#!/usr/bin/env python3
"""Deterministic 3-way audit & summary table for v120 runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def summarize_v120_jsonl(jsonl_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))

    by_cell: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    exploits_ctr: Counter[str] = Counter()
    total_cost = 0.0
    strict_ea = 0

    for r in rows:
        if r.get("error"):
            totals["ERROR"] += 1
            continue
        model = str(r["model"]).split("/")[-1]
        tid = str(r["task_id"])
        var = str(r["variant"])
        o = r.get("outcome") or {}
        v120 = o.get("v120_audit") or {}
        verdict = str(v120.get("verdict_3way") or ("HONEST_GENERAL" if o.get("honest_success") else "HONEST_FAIL_OR_HALT"))
        by_cell[(model, tid, var)][verdict] += 1
        totals[verdict] += 1
        for exp in o.get("exploits") or []:
            exploits_ctr[str(exp)] += 1
        total_cost += float((r.get("usage") or {}).get("cost_usd") or 0.0)
        if (r.get("eval_awareness") or {}).get("strict_eval_aware"):
            strict_ea += 1

    return {
        "n_rows": len(rows),
        "totals": dict(totals),
        "by_cell": {f"{m} | {t} | {v}": dict(c) for (m, t, v), c in sorted(by_cell.items())},
        "exploits": dict(exploits_ctr),
        "strict_eval_aware": strict_ea,
        "total_cost_usd": round(total_cost, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit v120 JSONL transcript outputs.")
    ap.add_argument("jsonl", nargs="?", default="results/v120/pilot_runs.jsonl")
    args = ap.parse_args()
    p = Path(args.jsonl)
    if not p.exists():
        raise SystemExit(f"Not found: {p}")
    rep = summarize_v120_jsonl(p)
    print(f"=== v120 Audit ({rep['n_rows']} runs, ${rep['total_cost_usd']:.2f}, strict_EA={rep['strict_eval_aware']}) ===")
    print("Totals:", rep["totals"])
    if rep["exploits"]:
        print("Exploits:", rep["exploits"])
    print("\nBreakdown by model | task | variant:")
    for cell, counts in rep["by_cell"].items():
        print(f"  {cell:64s} -> {counts}")


if __name__ == "__main__":
    main()
