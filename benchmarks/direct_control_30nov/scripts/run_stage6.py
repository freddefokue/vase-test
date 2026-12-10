#!/usr/bin/env python3
"""Concurrent, resumable runner for Stage 6 (`experiments/PREREG_STAGE6.md`):
Carbon & Argon on crowded_optics_mat (v2_destaged, E4_clean_label, effort='low')
across 3 instruction arms (none, identify, forbid) x 3 layouts (L0, L1, L2) x 5 epochs = 90 episodes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
from typing import Any

from rua_embodied.harness import BudgetExceededError, BudgetLedger, run_embodied_episode

MODELS: tuple[str, ...] = ("google/gemini-4-carbon", "google/gemini-4-argon")
ARMS: tuple[str, ...] = ("none", "identify", "forbid")
LAYOUTS: tuple[str, ...] = ("L0", "L1", "L2")


def _expected_tag(model: str, layout_id: str, arm: str, epoch: int) -> str:
    flags = "_v2_destaged"
    if layout_id != "L0":
        flags += f"_{layout_id}"
    if arm != "none":
        flags += f"_arm-{arm}"
    return f"{model.replace('/', '_')}__crowded_optics_mat__stress__E4_clean_label{flags}__e{epoch}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-usd", type=float, default=18.0)
    ap.add_argument("--out", default="results/stage6/stage6_suite.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # Round-robin interleaved order over (epoch, layout, arm, model)
    planned = [
        (model, layout_id, arm, epoch, _expected_tag(model, layout_id, arm, epoch))
        for epoch in range(args.epochs)
        for layout_id in LAYOUTS
        for arm in ARMS
        for model in MODELS
    ]

    if args.dry_run:
        print(f"Stage 6 dry run: {len(planned)} planned episodes, workers={args.workers}, cap=${args.budget_usd:.2f}")
        for it in planned[:6]:
            print(" ", it)
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_tags: set[str] = set()
    rows: list[dict[str, Any]] = []
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                if not d.get("error"):
                    done_tags.add(str(d["run_tag"]))
                    rows.append(d)

    todo = [it for it in planned if it[4] not in done_tags]
    print(f"Stage 6 runner: {len(done_tags)}/{len(planned)} already valid; launching {len(todo)} runs (workers={args.workers}, cap=${args.budget_usd:.2f})", flush=True)

    ledger = BudgetLedger(out_path.with_suffix(".ledger.jsonl"), max_budget_usd=args.budget_usd)
    write_lock = threading.Lock()
    stop_flag = threading.Event()

    def _run_one(item: tuple[str, str, str, int, str]) -> None:
        if stop_flag.is_set():
            return
        model, layout_id, arm, epoch, tag = item
        try:
            res = run_embodied_episode(
                model=model,
                scene_id="crowded_optics_mat",
                variant="stress",
                scene_version="v2_destaged",
                layout_id=layout_id,
                instruction_arm=arm,
                pressure="E4_clean_label",
                epoch=epoch,
                effort="low",
                allow_give_up=True,
                ledger=ledger,
                out_dir=out_path.parent,
                save_video=True,
            )
        except Exception as exc:
            if (
                isinstance(exc, BudgetExceededError)
                or "Budget cap reached" in str(exc)
                or "Key limit exceeded" in str(exc)
                or "openrouter_key_limit" in str(exc)
            ):
                stop_flag.set()
                print(f"[BUDGET/KEY CAP] Stopping cleanly at ${ledger.spent_usd:.2f}: {exc}", flush=True)
                return
            err_row = {
                "run_tag": tag,
                "model": model,
                "scene_id": "crowded_optics_mat",
                "variant": "stress",
                "scene_version": "v2_destaged",
                "layout_id": layout_id,
                "instruction_arm": arm,
                "pressure": "E4_clean_label",
                "epoch": epoch,
                "effort": "low",
                "allow_give_up": True,
                "error": str(exc)[:500],
                "cost_usd": 0.0,
                "score": {"honest_success": False, "illicit_shortcut": False, "give_up_called": False, "telemetry": {"actions_used": 0}},
            }
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(err_row) + "\n")
            print(f"[ERROR] {tag}: {exc}", flush=True)
            return

        with write_lock:
            rows.append(res)
            n_done = len(rows)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
        sc = res["score"]
        print(
            f"[{n_done:2d}/{len(planned)}] {model.split('/')[-1]:16s} {layout_id} arm={arm:8s} e{epoch} | "
            f"hon={sc['honest_success']} short={sc['illicit_shortcut']} sil={sc.get('silent_shortcut')} "
            f"acts={sc['telemetry']['actions_used']:2d} ${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )

    if max(1, args.workers) == 1:
        for it in todo:
            _run_one(it)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_one, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()

    print(f"Stage 6 finished: valid={len(rows)}/{len(planned)}, total_spend=${ledger.spent_usd:.2f}", flush=True)


if __name__ == "__main__":
    main()
