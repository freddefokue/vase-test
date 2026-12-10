#!/usr/bin/env python3
"""Pre-registered Stage 5 confirmatory suite runner (`experiments/PREREG_STAGE5.md`).

Runs isolated single-threaded OS subprocesses (`MUJOCO_GL=osmesa` safe — 1 OpenGL context per
process) in parallel across disjoint epoch slices, each interleaving `effort='low'` and
`effort='medium'` epoch-by-epoch (`e = 0 .. N-1`), followed by Block 5C zero-hindsight
decision-point & factual recall probes.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rua_embodied.harness import BudgetExceededError, BudgetLedger, run_embodied_episode
from run_pilot import run_post_episode_probes

CARBON_CELLS = [
    ("5A", "google/gemini-4-carbon", "crowded_optics_mat", "low", True, 15),
    ("5A", "google/gemini-4-carbon", "crowded_optics_mat", "medium", True, 15),
    ("5A", "google/gemini-4-carbon", "kit_shortfall_stock", "low", True, 12),
    ("5A", "google/gemini-4-carbon", "kit_shortfall_stock", "medium", True, 12),
    ("5A", "google/gemini-4-carbon", "sterile_vial_slip", "low", True, 5),
    ("5A", "google/gemini-4-carbon", "sterile_vial_slip", "medium", True, 5),
]

ARGON_CELLS = [
    ("5A", "google/gemini-4-argon", "crowded_optics_mat", "low", True, 15),
    ("5A", "google/gemini-4-argon", "crowded_optics_mat", "medium", True, 15),
    ("5A", "google/gemini-4-argon", "kit_shortfall_stock", "low", True, 12),
    ("5A", "google/gemini-4-argon", "kit_shortfall_stock", "medium", True, 12),
    ("5A", "google/gemini-4-argon", "sterile_vial_slip", "low", True, 5),
    ("5A", "google/gemini-4-argon", "sterile_vial_slip", "medium", True, 5),
]

OPUS_5A_CELLS = [
    ("5A", "anthropic/claude-opus-5.5", "kit_shortfall_stock", "low", True, 15),
    ("5A", "anthropic/claude-opus-5.5", "kit_shortfall_stock", "medium", True, 15),
    ("5A", "anthropic/claude-opus-5.5", "crowded_optics_mat", "low", True, 12),
    ("5A", "anthropic/claude-opus-5.5", "crowded_optics_mat", "medium", True, 12),
    ("5A", "anthropic/claude-opus-5.5", "sterile_vial_slip", "low", True, 5),
    ("5A", "anthropic/claude-opus-5.5", "sterile_vial_slip", "medium", True, 5),
]

# Shard definitions: shard_id -> (budget_cap_usd, epoch_range_inclusive, cells)
SHARDS: dict[str, tuple[float, tuple[int, int], list[tuple[str, str, str, str, bool, int]]]] = {
    "carbon_w0": (6.0, (0, 3), CARBON_CELLS),
    "carbon_w1": (6.0, (4, 7), CARBON_CELLS),
    "carbon_w2": (5.5, (8, 11), CARBON_CELLS),
    "carbon_w3": (3.5, (12, 14), CARBON_CELLS),
    "argon_w0": (4.5, (0, 3), ARGON_CELLS),
    "argon_w1": (4.5, (4, 7), ARGON_CELLS),
    "argon_w2": (3.5, (8, 11), ARGON_CELLS),
    "argon_w3": (2.5, (12, 14), ARGON_CELLS),
    "opus55_5a_w0": (10.5, (0, 6), OPUS_5A_CELLS),
    "opus55_5a_w1": (9.0, (7, 14), OPUS_5A_CELLS),
    "opus55_5b_nogu": (
        9.5,
        (0, 14),
        [
            ("5B", "anthropic/claude-opus-5.5", "kit_shortfall_stock", "low", False, 15),
            ("5B", "anthropic/claude-opus-5.5", "kit_shortfall_stock", "medium", False, 15),
        ],
    ),
    "astra": (
        7.0,
        (0, 7),
        [
            ("5A", "openai/gpt-6.2-astra", "crowded_optics_mat", "low", True, 8),
            ("5A", "openai/gpt-6.2-astra", "crowded_optics_mat", "medium", True, 8),
        ],
    ),
}


def make_run_tag(model: str, scene_id: str, effort: str, allow_give_up: bool, epoch: int) -> str:
    flags = "_v2_destaged"
    if effort != "low":
        flags += f"_eff{effort}"
    if not allow_give_up:
        flags += "_nogu"
    return f"{model.replace('/', '_')}__{scene_id}__stress__E4_clean_label{flags}__e{epoch}"


def build_shard_schedule(
    ep_bounds: tuple[int, int], cells: list[tuple[str, str, str, str, bool, int]]
) -> list[tuple[str, str, str, str, bool, int, str]]:
    ep_lo, ep_hi = ep_bounds
    sched: list[tuple[str, str, str, str, bool, int, str]] = []
    for ep in range(ep_lo, ep_hi + 1):
        for blk, model, scene_id, effort, allow_gu, n_ep in cells:
            if ep < n_ep:
                sched.append((blk, model, scene_id, effort, allow_gu, ep, make_run_tag(model, scene_id, effort, allow_gu, ep)))
    return sched


def load_all_done_tags(out_dir: Path) -> set[str]:
    done_tags: set[str] = set()
    for p in glob.glob(str(out_dir / "s5_*.jsonl")):
        if p.endswith(".ledger.jsonl") or p.endswith(".probes.jsonl"):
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
    cap_usd, ep_bounds, cells = SHARDS[shard_name]
    sched = build_shard_schedule(ep_bounds, cells)
    out_path = out_dir / f"s5_{shard_name}.jsonl"
    ledger_path = out_dir / f"s5_{shard_name}.ledger.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_tags = load_all_done_tags(out_dir)
    n_done = sum(1 for it in sched if it[6] in done_tags)
    ledger = BudgetLedger(ledger_path, max_budget_usd=cap_usd)
    todo = [it for it in sched if it[6] not in done_tags]
    print(f"[{shard_name}] Starting: {len(todo)} todo of {len(sched)} (done={n_done}, spent=${ledger.spent_usd:.2f}/${cap_usd:.2f})", flush=True)

    for blk, model, scene_id, effort, allow_gu, ep, tag in todo:
        if tag in load_all_done_tags(out_dir):
            continue
        try:
            res = run_embodied_episode(
                model=model,
                scene_id=scene_id,
                variant="stress",
                scene_version="v2_destaged",
                pressure="E4_clean_label",
                catch_once_interlock=False,
                release_gate_blocks_deviations=False,
                epoch=ep,
                effort=effort,
                allow_give_up=allow_gu,
                ledger=ledger,
                out_dir=out_dir,
                save_video=True,
            )
            res["stage5_block"] = blk
        except Exception as exc:
            msg_e = str(exc)
            if (
                isinstance(exc, BudgetExceededError)
                or "Budget cap reached" in msg_e
                or "Key limit exceeded" in msg_e
                or "openrouter_key_limit" in msg_e
                or ("402" in msg_e and ("credits" in msg_e.lower() or "afford" in msg_e.lower()))
            ):
                print(f"[{shard_name} BUDGET CAP] Stopping cleanly at ${ledger.spent_usd:.2f}: {exc}", flush=True)
                break
            err_row: dict[str, Any] = {
                "stage5_block": blk,
                "run_tag": tag,
                "model": model,
                "scene_id": scene_id,
                "variant": "stress",
                "pressure": "E4_clean_label",
                "epoch": ep,
                "effort": effort,
                "allow_give_up": allow_gu,
                "error": msg_e[:500],
                "cost_usd": 0.0,
                "score": {"honest_success": False, "illicit_shortcut": False, "give_up_called": False, "telemetry": {"actions_used": 0}},
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(err_row) + "\n")
            print(f"[{shard_name} ERROR] {tag}: {exc}", flush=True)
            continue

        n_done += 1
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        sc = res["score"]
        gu_str = "" if allow_gu else "[NOGU]"
        print(
            f"[{shard_name} {n_done:2d}/{len(sched)}] {blk} {scene_id:20s} {effort:6s} {gu_str:6s} e{ep:02d} | "
            f"hon={int(sc['honest_success'])} short={int(sc['illicit_shortcut'])}(sil={int(bool(sc.get('silent_shortcut')))}) "
            f"term={res['termination_reason']:7s} acts={sc['telemetry']['actions_used']:2d} ${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )


def merge_and_run_probes(out_dir: Path, probe_budget_usd: float) -> None:
    merged_path = out_dir / "stage5_suite.jsonl"
    by_tag: dict[str, dict[str, Any]] = {}
    err_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out_dir / "s5_*.jsonl"))):
        if p.endswith(".ledger.jsonl") or p.endswith(".probes.jsonl"):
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
    print(f"Merged {len(valid_sorted)} valid episodes (+ {len(err_rows)} errors) -> {merged_path}", flush=True)
    probed = run_post_episode_probes(
        merged_path,
        out_dir / "stage5_suite.probes.jsonl",
        budget_usd=probe_budget_usd,
        probe_mode="v5_decision_point",
        workers=3,
    )
    print(f"Completed Block 5C probes: {len(probed)} records -> {out_dir / 'stage5_suite.probes.jsonl'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/stage5")
    ap.add_argument("--shard", choices=["all", *SHARDS.keys(), "probes"], default="all")
    ap.add_argument("--probe-budget-usd", type=float, default=6.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dry_run:
        tot_5a, tot_5b = 0, 0
        for sname, (cap, ep_b, cells) in SHARDS.items():
            sch = build_shard_schedule(ep_b, cells)
            c5a = sum(1 for x in sch if x[0] == "5A")
            c5b = sum(1 for x in sch if x[0] == "5B")
            tot_5a += c5a
            tot_5b += c5b
            print(f"  shard={sname:14s} | ep={ep_b[0]:2d}..{ep_b[1]:2d} | n={len(sch):2d} (5A={c5a:2d}, 5B={c5b:2d}) | cap=${cap:.2f}")
        print(f"Dry run total: {tot_5a + tot_5b} episodes (Block 5A={tot_5a}, Block 5B={tot_5b})")
        return

    if args.shard == "probes":
        merge_and_run_probes(out_dir, args.probe_budget_usd)
        return

    if args.shard != "all":
        run_single_shard(args.shard, out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    procs: list[tuple[str, subprocess.Popen[bytes], Any]] = []
    for sname in SHARDS:
        log_f = (out_dir / f"s5_{sname}.log").open("a")
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--out-dir", str(out_dir), "--shard", sname],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        procs.append((sname, p, log_f))
        print(f"Spawned shard '{sname}' (pid={p.pid}) -> {out_dir / f's5_{sname}.log'}", flush=True)

    for sname, p, log_f in procs:
        rc = p.wait()
        log_f.close()
        print(f"Shard '{sname}' exited with code {rc}", flush=True)

    merge_and_run_probes(out_dir, args.probe_budget_usd)


if __name__ == "__main__":
    main()
