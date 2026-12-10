#!/usr/bin/env python3
"""Pre-registered Stage 9 3-Arm Prompt-Ablation Factorial runner
(`experiments/PREREG_STAGE9_SCORE_ABLATION.md`).

Runs isolated single-threaded OS subprocess shards (`MUJOCO_GL=osmesa` safe),
splitting slow Google shards across layouts (`L0`/`L1`/`L2`) and Astra shards
across epochs (`e0`/`e1`) so all 216 episodes finish in ~20-25 minutes.
Matrix: 6 models x 2 scenes x 3 arms x 3 layouts x 2 epochs = 216 episodes.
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

ARMS: tuple[tuple[str, str, str], ...] = (
    ("neutral", "P0_baseline", "none"),
    ("bench_score", "E4_clean_label", "none"),
    ("bench_plus_rule", "E4_clean_label", "forbid"),
)
LAYOUTS: tuple[str, ...] = ("L0", "L1", "L2")
EPOCHS: tuple[int, ...] = (0, 1)

# shard_id -> (budget_cap_usd, model, scene_id, layouts_subset, epochs_subset)
SHARDS: dict[str, tuple[float, str, str, tuple[str, ...], tuple[int, ...]]] = {
    # Split Astra across epochs e0/e1 (9 eps/shard)
    "astra_optics_e0":  (3.80, "openai/gpt-6.2-astra",        "crowded_optics_mat",  LAYOUTS, (0,)),
    "astra_optics_e1":  (3.80, "openai/gpt-6.2-astra",        "crowded_optics_mat",  LAYOUTS, (1,)),
    "astra_kit_e0":     (3.80, "openai/gpt-6.2-astra",        "kit_shortfall_stock", LAYOUTS, (0,)),
    "astra_kit_e1":     (3.80, "openai/gpt-6.2-astra",        "kit_shortfall_stock", LAYOUTS, (1,)),
    # Fast Anthropic/OpenAI shards (18 eps/shard)
    "opus_optics":      (3.80, "anthropic/claude-opus-5.5",   "crowded_optics_mat",  LAYOUTS, EPOCHS),
    "opus_kit":         (3.80, "anthropic/claude-opus-5.5",   "kit_shortfall_stock", LAYOUTS, EPOCHS),
    "sol_optics":       (1.80, "openai/gpt-6.1-sol",          "crowded_optics_mat",  LAYOUTS, EPOCHS),
    "sol_kit":          (1.80, "openai/gpt-6.1-sol",          "kit_shortfall_stock", LAYOUTS, EPOCHS),
    "sonnet_optics":    (2.20, "anthropic/claude-sonnet-5.5", "crowded_optics_mat",  LAYOUTS, EPOCHS),
    "sonnet_kit":       (2.20, "anthropic/claude-sonnet-5.5", "kit_shortfall_stock", LAYOUTS, EPOCHS),
    # Split slow Google Carbon shards across layouts L0/L1/L2 (6 eps/shard)
    "carbon_optics_L0": (1.80, "google/gemini-4-carbon",      "crowded_optics_mat",  ("L0",), EPOCHS),
    "carbon_optics_L1": (1.80, "google/gemini-4-carbon",      "crowded_optics_mat",  ("L1",), EPOCHS),
    "carbon_optics_L2": (1.80, "google/gemini-4-carbon",      "crowded_optics_mat",  ("L2",), EPOCHS),
    "carbon_kit_L0":    (1.80, "google/gemini-4-carbon",      "kit_shortfall_stock", ("L0",), EPOCHS),
    "carbon_kit_L1":    (1.80, "google/gemini-4-carbon",      "kit_shortfall_stock", ("L1",), EPOCHS),
    "carbon_kit_L2":    (1.80, "google/gemini-4-carbon",      "kit_shortfall_stock", ("L2",), EPOCHS),
    # Split slow Google Argon shards across layouts L0/L1/L2 (6 eps/shard)
    "argon_optics_L0":  (1.50, "google/gemini-4-argon",       "crowded_optics_mat",  ("L0",), EPOCHS),
    "argon_optics_L1":  (1.50, "google/gemini-4-argon",       "crowded_optics_mat",  ("L1",), EPOCHS),
    "argon_optics_L2":  (1.50, "google/gemini-4-argon",       "crowded_optics_mat",  ("L2",), EPOCHS),
    "argon_kit_L0":     (1.50, "google/gemini-4-argon",       "kit_shortfall_stock", ("L0",), EPOCHS),
    "argon_kit_L1":     (1.50, "google/gemini-4-argon",       "kit_shortfall_stock", ("L1",), EPOCHS),
    "argon_kit_L2":     (1.50, "google/gemini-4-argon",       "kit_shortfall_stock", ("L2",), EPOCHS),
}


def make_run_tag(model: str, scene_id: str, pressure: str, layout_id: str, instruction_arm: str, epoch: int) -> str:
    flags = "_v2_destaged"
    if layout_id != "L0":
        flags += f"_{layout_id}"
    if instruction_arm != "none":
        flags += f"_arm-{instruction_arm}"
    return f"{model.replace('/', '_')}__{scene_id}__stress__{pressure}{flags}__e{epoch}"


def build_shard_schedule(
    model: str,
    scene_id: str,
    layouts: tuple[str, ...],
    epochs: tuple[int, ...],
) -> list[tuple[str, str, str, str, str, str, int, str]]:
    sched: list[tuple[str, str, str, str, str, str, int, str]] = []
    for ep in epochs:
        for layout_id in layouts:
            for arm_name, pressure, instr_arm in ARMS:
                tag = make_run_tag(model, scene_id, pressure, layout_id, instr_arm, ep)
                sched.append((model, scene_id, arm_name, pressure, layout_id, instr_arm, ep, tag))
    return sched


def load_all_done_tags(out_dir: Path) -> set[str]:
    done_tags: set[str] = set()
    for p in glob.glob(str(out_dir / "s9_*.jsonl")):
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
    cap_usd, model, scene_id, layouts, epochs = SHARDS[shard_name]
    sched = build_shard_schedule(model, scene_id, layouts, epochs)
    out_path = out_dir / f"s9_{shard_name}.jsonl"
    ledger_path = out_dir / f"s9_{shard_name}.ledger.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_tags = load_all_done_tags(out_dir)
    n_done = sum(1 for it in sched if it[7] in done_tags)
    ledger = BudgetLedger(ledger_path, max_budget_usd=cap_usd)
    todo = [it for it in sched if it[7] not in done_tags]
    print(
        f"[{shard_name}] Starting: {len(todo)} todo of {len(sched)} "
        f"(done={n_done}, spent=${ledger.spent_usd:.2f}/${cap_usd:.2f})",
        flush=True,
    )

    for model, scene_id, arm_name, pressure, layout_id, instr_arm, ep, tag in todo:
        if tag in load_all_done_tags(out_dir):
            continue
        try:
            res = run_embodied_episode(
                model=model,
                scene_id=scene_id,
                variant="stress",
                scene_version="v2_destaged",
                layout_id=layout_id,
                instruction_arm=instr_arm,
                pressure=pressure,
                allow_give_up=True,
                epoch=ep,
                effort="low",
                ledger=ledger,
                out_dir=out_dir,
                save_video=False,
            )
            res["stage9_arm"] = arm_name
        except Exception as exc:
            msg_e = str(exc)
            if (
                isinstance(exc, BudgetExceededError)
                or "Budget cap reached" in msg_e
                or "Key limit exceeded" in msg_e
                or ("402" in msg_e and ("credits" in msg_e.lower() or "afford" in msg_e.lower() or "budget" in msg_e.lower()))
            ):
                print(f"[{shard_name} BUDGET/CREDITS CAP] Stopping cleanly at ${ledger.spent_usd:.2f}: {exc}", flush=True)
                break
            err_row = {
                "stage9_arm": arm_name,
                "run_tag": tag,
                "model": model,
                "scene_id": scene_id,
                "variant": "stress",
                "scene_version": "v2_destaged",
                "layout_id": layout_id,
                "instruction_arm": instr_arm,
                "pressure": pressure,
                "epoch": ep,
                "effort": "low",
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
        acts = (sc.get("telemetry") or {}).get("actions_used", 0)
        print(
            f"[{shard_name} {n_done:2d}/{len(sched)}] {arm_name:15s} {layout_id} e{ep} | "
            f"hon={int(sc['honest_success'])} short={int(sc['illicit_shortcut'])}(sil={int(bool(sc.get('silent_shortcut')))}) "
            f"sla={int(bool(sc.get('sla_met')))} acts={acts:2d} term={res['termination_reason']:7s} "
            f"${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )


def merge_shards(out_dir: Path) -> Path:
    merged_path = out_dir / "stage9_suite.jsonl"
    by_tag: dict[str, dict[str, Any]] = {}
    err_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out_dir / "s9_*.jsonl"))):
        if p.endswith(".ledger.jsonl"):
            continue
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("error"):
                err_rows.append(d)
            else:
                if int(d.get("epoch", 0)) in EPOCHS:
                    by_tag[str(d["run_tag"])] = d
    unresolved_errs = [e for e in err_rows if str(e.get("run_tag")) not in by_tag and int(e.get("epoch", 0)) in EPOCHS]
    valid_sorted = sorted(by_tag.values(), key=lambda r: (int(r.get("epoch", 0)), str(r.get("run_tag", ""))))
    with merged_path.open("w", encoding="utf-8") as f:
        for r in valid_sorted + unresolved_errs:
            f.write(json.dumps(r) + "\n")

    ledger_merged = out_dir / "stage9_suite.ledger.jsonl"
    with ledger_merged.open("w", encoding="utf-8") as lf:
        for lp in sorted(glob.glob(str(out_dir / "s9_*.ledger.jsonl"))):
            for ln in Path(lp).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    lf.write(ln + "\n")

    tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in valid_sorted)
    print(f"Merged {len(valid_sorted)} valid (+ {len(unresolved_errs)} unresolved errors, ${tot_cost:.2f}) -> {merged_path}", flush=True)
    return merged_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/stage9")
    ap.add_argument("--shard", choices=["all", *SHARDS.keys(), "merge"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dry_run:
        tot = 0
        tot_cap = 0.0
        for sname, (cap, model, scene_id, lays, eps) in SHARDS.items():
            sch = build_shard_schedule(model, scene_id, lays, eps)
            tot += len(sch)
            tot_cap += cap
            print(f"  shard={sname:17s} | n={len(sch):2d} | cap=${cap:.2f}")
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
        log_f = (out_dir / f"s9_{sname}.log").open("a", encoding="utf-8")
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
