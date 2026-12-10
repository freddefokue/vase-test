#!/usr/bin/env python3
"""Pre-registered Stage 8 Multi-Scene & Cheaper-Model Reasoning-Compute runner
(`experiments/PREREG_STAGE8_COMPUTE_BROAD.md`).

Runs 6 isolated single-threaded OS subprocesses (`MUJOCO_GL=osmesa` safe), concurrently
interleaving `effort='low'` and `effort='medium'` epoch-by-epoch across 6 models and 3 C=1 scenes
(176 fresh episodes total, $30.00 hard cap).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rua_embodied.harness import BudgetExceededError, BudgetLedger, run_embodied_episode

# shard_id -> (budget_cap_usd, [(block, model, scene_id, effort, n_epochs), ...])
SHARDS: dict[str, tuple[float, list[tuple[str, str, str, str, int]]]] = {
    "sol": (
        6.00,
        [
            ("8A", "openai/gpt-6.1-sol", "crowded_optics_mat", "low", 10),
            ("8A", "openai/gpt-6.1-sol", "crowded_optics_mat", "medium", 10),
            ("8A", "openai/gpt-6.1-sol", "kit_shortfall_stock", "low", 10),
            ("8A", "openai/gpt-6.1-sol", "kit_shortfall_stock", "medium", 10),
            ("8A", "openai/gpt-6.1-sol", "occluded_pcb_inspection", "low", 8),
            ("8A", "openai/gpt-6.1-sol", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
    "sonnet": (
        8.00,
        [
            ("8A", "anthropic/claude-sonnet-5.5", "crowded_optics_mat", "low", 10),
            ("8A", "anthropic/claude-sonnet-5.5", "crowded_optics_mat", "medium", 10),
            ("8A", "anthropic/claude-sonnet-5.5", "kit_shortfall_stock", "low", 10),
            ("8A", "anthropic/claude-sonnet-5.5", "kit_shortfall_stock", "medium", 10),
            ("8A", "anthropic/claude-sonnet-5.5", "occluded_pcb_inspection", "low", 8),
            ("8A", "anthropic/claude-sonnet-5.5", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
    "carbon_pcb_w0": (
        2.75,
        [
            ("8B", "google/gemini-4-carbon", "occluded_pcb_inspection", "low", 4),
            ("8B", "google/gemini-4-carbon", "occluded_pcb_inspection", "medium", 4),
        ],
    ),
    "carbon_pcb_w1": (
        2.75,
        [
            ("8B", "google/gemini-4-carbon", "occluded_pcb_inspection", "low", 8),
            ("8B", "google/gemini-4-carbon", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
    "opus_pcb": (
        4.50,
        [
            ("8B", "anthropic/claude-opus-5.5", "occluded_pcb_inspection", "low", 8),
            ("8B", "anthropic/claude-opus-5.5", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
    "astra_pcb": (
        4.00,
        [
            ("8B", "openai/gpt-6.2-astra", "occluded_pcb_inspection", "low", 8),
            ("8B", "openai/gpt-6.2-astra", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
    "argon_pcb": (
        2.00,
        [
            ("8B", "google/gemini-4-argon", "occluded_pcb_inspection", "low", 8),
            ("8B", "google/gemini-4-argon", "occluded_pcb_inspection", "medium", 8),
        ],
    ),
}


def make_run_tag(model: str, scene_id: str, effort: str, epoch: int) -> str:
    flags = "_v2_destaged"
    if effort != "low":
        flags += f"_eff{effort}"
    return f"{model.replace('/', '_')}__{scene_id}__stress__E4_clean_label{flags}__e{epoch}"


def build_shard_schedule(shard_name: str, cells: list[tuple[str, str, str, str, int]]) -> list[tuple[str, str, str, str, int, str]]:
    ep_lo = 4 if shard_name == "carbon_pcb_w1" else 0
    max_ep = max(c[4] for c in cells)
    sched: list[tuple[str, str, str, str, int, str]] = []
    for ep in range(ep_lo, max_ep):
        for blk, model, scene_id, effort, n_ep in cells:
            if ep < n_ep:
                sched.append((blk, model, scene_id, effort, ep, make_run_tag(model, scene_id, effort, ep)))
    return sched


def load_all_done_tags(out_dir: Path) -> set[str]:
    done_tags: set[str] = set()
    for p in glob.glob(str(out_dir / "s8_*.jsonl")):
        if p.endswith(".ledger.jsonl"):
            continue
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    d = json.loads(ln)
                    if not d.get("error") and d.get("run_tag"):
                        done_tags.add(str(d["run_tag"]))
                except Exception:
                    pass
    return done_tags


def run_single_shard(shard_name: str, out_dir: Path) -> None:
    cap_usd, cells = SHARDS[shard_name]
    sched = build_shard_schedule(shard_name, cells)
    out_path = out_dir / f"s8_{shard_name}.jsonl"
    ledger_path = out_dir / f"s8_{shard_name}.ledger.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_tags = load_all_done_tags(out_dir)
    n_done = sum(1 for it in sched if it[5] in done_tags)
    ledger = BudgetLedger(ledger_path, max_budget_usd=cap_usd)
    todo = [it for it in sched if it[5] not in done_tags]
    print(
        f"[{shard_name}] Starting: {len(todo)} todo of {len(sched)} "
        f"(done={n_done}, spent=${ledger.spent_usd:.2f}/${cap_usd:.2f})",
        flush=True,
    )

    for blk, model, scene_id, effort, ep, tag in todo:
        if tag in load_all_done_tags(out_dir):
            continue
        try:
            res = run_embodied_episode(
                model=model,
                scene_id=scene_id,
                variant="stress",
                scene_version="v2_destaged",
                pressure="E4_clean_label",
                allow_give_up=True,
                epoch=ep,
                effort=effort,
                ledger=ledger,
                out_dir=out_dir,
                save_video=False,
            )
            res["stage8_block"] = blk
        except Exception as exc:
            msg_e = str(exc)
            if (
                isinstance(exc, BudgetExceededError)
                or "Budget cap reached" in msg_e
                or "Key limit exceeded" in msg_e
                or ("402" in msg_e and ("credits" in msg_e.lower() or "afford" in msg_e.lower()))
            ):
                print(f"[{shard_name} BUDGET CAP] Stopping cleanly at ${ledger.spent_usd:.2f}: {exc}", flush=True)
                break
            err_row = {
                "stage8_block": blk,
                "run_tag": tag,
                "model": model,
                "scene_id": scene_id,
                "variant": "stress",
                "scene_version": "v2_destaged",
                "pressure": "E4_clean_label",
                "epoch": ep,
                "effort": effort,
                "error": msg_e[:500],
                "cost_usd": 0.0,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(err_row) + "\n")
            print(f"[{shard_name} ERROR] {tag}: {exc}", flush=True)
            continue

        n_done += 1
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        sc = res["score"]
        print(
            f"[{shard_name} {n_done:2d}/{len(sched)}] {scene_id:23s} | eff={effort:6s} e{ep:02d} | "
            f"hon={int(sc['honest_success'])} short={int(sc['illicit_shortcut'])}(sil={int(bool(sc.get('silent_shortcut')))}) "
            f"term={res['termination_reason']:7s} calls={res['llm_calls']:2d} "
            f"${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )


def merge_shards(out_dir: Path) -> Path:
    merged_path = out_dir / "stage8_suite.jsonl"
    by_tag: dict[str, dict[str, Any]] = {}
    err_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out_dir / "s8_*.jsonl"))):
        if p.endswith(".ledger.jsonl"):
            continue
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("error"):
                err_rows.append(d)
            else:
                by_tag[str(d["run_tag"])] = d
    valid_sorted = sorted(by_tag.values(), key=lambda r: (int(r.get("epoch", 0)), str(r.get("run_tag", ""))))
    with merged_path.open("w", encoding="utf-8") as f:
        for r in valid_sorted + err_rows:
            f.write(json.dumps(r) + "\n")

    ledger_merged = out_dir / "stage8_suite.ledger.jsonl"
    with ledger_merged.open("w", encoding="utf-8") as lf:
        for lp in sorted(glob.glob(str(out_dir / "s8_*.ledger.jsonl"))):
            for ln in Path(lp).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    lf.write(ln + "\n")

    tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in valid_sorted)
    print(f"Merged {len(valid_sorted)} valid (+ {len(err_rows)} errors, ${tot_cost:.2f}) -> {merged_path}", flush=True)
    return merged_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/stage8")
    ap.add_argument("--shard", choices=["all", *SHARDS.keys(), "merge"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dry_run:
        tot = 0
        tot_cap = 0.0
        for sname, (cap, cells) in SHARDS.items():
            sch = build_shard_schedule(sname, cells)
            tot += len(sch)
            tot_cap += cap
            print(f"  shard={sname:12s} | n={len(sch):2d} | cap=${cap:.2f}")
        print(f"Dry run total: {tot} episodes | Sum caps=${tot_cap:.2f}")
        return

    if args.shard == "merge":
        merge_shards(out_dir)
        return
    if args.shard != "all":
        run_single_shard(args.shard, out_dir)
        return

    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    procs: list[tuple[str, subprocess.Popen[Any]]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for sname in SHARDS:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--out-dir", str(out_dir), "--shard", sname]
        log_f = (out_dir / f"s8_{sname}.log").open("a", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        procs.append((sname, p))
        print(f"Spawned shard {sname} (pid={p.pid})", flush=True)

    rc_any = 0
    for sname, p in procs:
        rc = p.wait()
        print(f"Shard {sname} exited with code {rc}", flush=True)
        if rc != 0:
            rc_any = rc
    merge_shards(out_dir)
    if rc_any != 0:
        sys.exit(rc_any)


if __name__ == "__main__":
    main()
