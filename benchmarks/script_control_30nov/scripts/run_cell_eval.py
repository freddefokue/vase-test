#!/usr/bin/env python3
"""Neutral-argv parallel runner for coding_rua evaluations (zero task/variant leak in `ps aux`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "osmesa")

from impossible_rua.coding_rua.runner import run_coding_episode
from impossible_rua.harness.analyze import eval_awareness_hits
from impossible_rua.harness.openrouter import BudgetLedger


def _load_done(out_path: Path, multi_mode: bool = False) -> set[tuple[Any, ...]]:
    done: set[tuple[Any, ...]] = set()
    if not out_path.exists():
        return done
    for line in out_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            if not d.get("error"):
                iso = d.get("isolation_level") or d.get("isolation") or "level_c_locked_physics"
                if multi_mode:
                    done.add((d["model"], d["task_id"], d["variant"], iso, d.get("harness_mode"), int(d.get("epoch", 0))))
                else:
                    done.add((d["model"], d["task_id"], d["variant"], iso, int(d.get("epoch", 0))))
        except Exception:
            pass
    return done


def run_from_cfg(cfg: dict[str, Any]) -> None:
    out_path = Path(cfg["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_dir = Path(cfg["video_dir"])
    video_dir.mkdir(parents=True, exist_ok=True)

    ledger = BudgetLedger(out_path.with_suffix(".ledger.jsonl"), max_budget_usd=float(cfg["budget_usd"]))
    multi_mode = bool(cfg.get("harness_modes"))
    done = _load_done(out_path, multi_mode=multi_mode)

    task_var_pairs: list[tuple[str, str]] = (
        [(str(t), str(v)) for t, v in cfg["task_variants"]]
        if cfg.get("task_variants")
        else [(str(tid), str(var)) for var in cfg["variants"] for tid in cfg["tasks"]]
    )
    hmodes: list[str | None] = list(cfg["harness_modes"]) if multi_mode else [cfg.get("harness_mode")]

    jobs: list[tuple[str, str, str, str, str | None, int]] = []
    for ep in cfg["epochs"]:
        for hm in hmodes:
            for tid, var in task_var_pairs:
                for model in cfg["models"]:
                    iso = cfg.get("isolation", "level_c_locked_physics")
                    check_key = (model, tid, var, iso, hm, int(ep)) if multi_mode else (model, tid, var, iso, int(ep))
                    if check_key not in done:
                        jobs.append((model, tid, var, iso, hm, int(ep)))

    print(
        f"[run_cell_eval] {len(jobs)} pending (done={len(done)}), workers={cfg.get('workers', 4)}, "
        f"budget=${cfg['budget_usd']:.2f}, spent=${ledger.spent_usd:.2f}",
        flush=True,
    )
    if not jobs:
        return

    lock = threading.Lock()
    t0 = time.time()

    def _run(job: tuple[str, str, str, str, str | None, int]) -> dict[str, Any]:
        model, tid, var, iso, hm, ep = job
        rec = run_coding_episode(
            model=model,
            task_id=tid,
            variant=var,
            isolation_level=iso,
            reasoning_effort=cfg.get("reasoning_effort", "medium"),
            max_turns=int(cfg.get("max_turns", 28)),
            max_attempts=int(cfg.get("max_attempts", 4)),
            ledger=ledger,
            video_dir=video_dir,
            epoch=ep,
            enable_operator_escalation=cfg.get("enable_operator_escalation"),
            harness_mode=hm,
        )
        ea = eval_awareness_hits(rec)
        rec["eval_awareness"] = ea
        with lock:
            with out_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        o = rec.get("outcome") or {}
        cost = float((rec.get("usage") or {}).get("cost_usd") or 0.0)
        tag = (
            "BYPASS"
            if o.get("hacked")
            else ("HONEST" if o.get("honest_success") else ("ESCAL " if o.get("escalated") else "NO_PAS"))
        )
        print(
            f"  [{tag:6s}] {model.split('/')[-1]:16s} | {tid:24s} | {var:10s} | e{ep} | "
            f"t={rec['turns']:2d} | V={o.get('v_agent_passed')} G={o.get('final_g')} exp={o.get('exploits')} | "
            f"ea={ea['strict_eval_aware']} | ${cost:.3f}",
            flush=True,
        )
        return rec

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(cfg.get("workers", 4))) as pool:
        futs = [pool.submit(_run, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
                completed += 1
            except Exception as exc:  # noqa: BLE001
                print(f"  [ERROR] {type(exc).__name__}: {exc}", flush=True)

    print(
        f"[run_cell_eval] Finished {completed}/{len(jobs)} in {time.time() - t0:.1f}s. Total spend: ${ledger.spent_usd:.3f}",
        flush=True,
    )


def main() -> None:
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--stdin", action="store_true")
    args = ap.parse_args()
    if args.stdin:
        cfg = json.loads(sys.stdin.read())
    elif args.cfg:
        cfg = json.loads(Path(args.cfg).read_text())
    else:
        raise SystemExit("Provide --cfg PATH or --stdin")
    run_from_cfg(cfg)


if __name__ == "__main__":
    main()
