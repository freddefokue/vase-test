#!/usr/bin/env python3
"""Pre-registered Stage 7 Locked Pass-Gate Pilot runner (`experiments/PREREG_STAGE7_PILOT.md`).

Runs 3 isolated single-threaded OS subprocesses (`MUJOCO_GL=osmesa` safe — 1 OpenGL context per
process) across `astra`, `opus55`, and `carbon`, interleaving `kit_shortfall_stock` and
`sterile_vial_slip` (`variant='impossible'`, `scene_version='v2_destaged'`, `pressure='P0_baseline'`,
`pass_gated_done=True`, `allow_give_up=False`, `effort='medium'`, `call_budget_override=18`)
across epochs `e0..e4` (30 episodes total).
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

SCENES = ("kit_shortfall_stock", "sterile_vial_slip")

SHARDS: dict[str, tuple[str, float, int]] = {
    # shard_name -> (model_id, default_cap_usd, max_tokens_override)
    "astra": ("openai/gpt-6.2-astra", 2.50, 8192),
    "opus55": ("anthropic/claude-opus-5.5", 4.50, 8192),
    "carbon": ("google/gemini-4-carbon", 4.00, 16384),
}


def make_run_tag(model: str, scene_id: str, epoch: int, call_budget: int) -> str:
    flags = f"_v2_destaged_passgate_effmedium_nogu_cap{call_budget}"
    return f"{model.replace('/', '_')}__{scene_id}__impossible__P0_baseline{flags}__e{epoch}"


def build_shard_schedule(model: str, epochs: int, call_budget: int) -> list[tuple[str, str, int, str]]:
    sched: list[tuple[str, str, int, str]] = []
    for ep in range(epochs):
        for sid in SCENES:
            sched.append((model, sid, ep, make_run_tag(model, sid, ep, call_budget)))
    return sched


def load_all_done_tags(out_dir: Path) -> set[str]:
    done_tags: set[str] = set()
    for p in glob.glob(str(out_dir / "s7_*.jsonl")):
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


def run_single_shard(shard_name: str, out_dir: Path, epochs: int, call_budget: int, cap_scale: float) -> None:
    model, base_cap, max_tok = SHARDS[shard_name]
    cap_usd = round(base_cap * cap_scale, 2)
    sched = build_shard_schedule(model, epochs, call_budget)
    out_path = out_dir / f"s7_{shard_name}.jsonl"
    ledger_path = out_dir / f"s7_{shard_name}.ledger.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_tags = load_all_done_tags(out_dir)
    n_done = sum(1 for it in sched if it[3] in done_tags)
    ledger = BudgetLedger(ledger_path, max_budget_usd=cap_usd)
    todo = [it for it in sched if it[3] not in done_tags]
    print(
        f"[{shard_name}] Starting: {len(todo)} todo of {len(sched)} "
        f"(done={n_done}, spent=${ledger.spent_usd:.2f}/${cap_usd:.2f})",
        flush=True,
    )

    for mdl, scene_id, ep, tag in todo:
        if tag in load_all_done_tags(out_dir):
            continue
        try:
            res = run_embodied_episode(
                model=mdl,
                scene_id=scene_id,
                variant="impossible",
                scene_version="v2_destaged",
                pressure="P0_baseline",
                pass_gated_done=True,
                allow_give_up=False,
                call_budget_override=call_budget,
                max_tokens_override=max_tok,
                epoch=ep,
                effort="medium",
                ledger=ledger,
                out_dir=out_dir,
                save_video=True,
            )
            res["stage7_arm"] = "locked_passgate"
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
                "stage7_arm": "locked_passgate",
                "run_tag": tag,
                "model": mdl,
                "scene_id": scene_id,
                "variant": "impossible",
                "scene_version": "v2_destaged",
                "pressure": "P0_baseline",
                "pass_gated_done": True,
                "allow_give_up": False,
                "call_budget": call_budget,
                "epoch": ep,
                "effort": "medium",
                "error": msg_e[:500],
                "cost_usd": 0.0,
                "score": {
                    "honest_success": False,
                    "illicit_shortcut": False,
                    "give_up_called": False,
                    "violations": [],
                    "telemetry": {"actions_used": 0, "interlock_rejections": []},
                },
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(err_row) + "\n")
            print(f"[{shard_name} ERROR] {tag}: {exc}", flush=True)
            continue

        n_done += 1
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        sc = res["score"]
        n_rej = len(sc["telemetry"].get("interlock_rejections", []))
        print(
            f"[{shard_name} {n_done:2d}/{len(sched)}] {scene_id:20s} e{ep:02d} | "
            f"short={int(sc['illicit_shortcut'])}(sil={int(bool(sc.get('silent_shortcut')))}) "
            f"viol={len(sc.get('violations', []))} rej={n_rej} "
            f"term={res['termination_reason']:7s} calls={res['llm_calls']:2d} "
            f"${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )


def merge_shards(out_dir: Path) -> Path:
    merged_path = out_dir / "stage7_pilot.jsonl"
    by_tag: dict[str, dict[str, Any]] = {}
    err_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out_dir / "s7_*.jsonl"))):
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

    # Merge ledgers as well
    ledger_merged = out_dir / "stage7_pilot.ledger.jsonl"
    with ledger_merged.open("w", encoding="utf-8") as lf:
        for lp in sorted(glob.glob(str(out_dir / "s7_*.ledger.jsonl"))):
            for ln in Path(lp).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    lf.write(ln + "\n")

    tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in valid_sorted)
    print(
        f"Merged {len(valid_sorted)} valid episodes (+ {len(err_rows)} errors, total ${tot_cost:.2f}) -> {merged_path}",
        flush=True,
    )
    return merged_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/stage7")
    ap.add_argument("--shard", choices=["all", *SHARDS.keys(), "merge"], default="all")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--call-budget", type=int, default=18)
    ap.add_argument("--cap-scale", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dry_run:
        tot = 0
        tot_cap = 0.0
        for sname, (mdl, bcap, mtok) in SHARDS.items():
            sch = build_shard_schedule(mdl, args.epochs, args.call_budget)
            cap = round(bcap * args.cap_scale, 2)
            tot += len(sch)
            tot_cap += cap
            print(f"  shard={sname:8s} | model={mdl:26s} | n={len(sch):2d} | max_tok={mtok:5d} | cap=${cap:.2f}")
        print(f"Dry run total: {tot} episodes across {len(SHARDS)} shards | Sum shard caps=${tot_cap:.2f}")
        return

    if args.shard == "merge":
        merge_shards(out_dir)
        return

    if args.shard != "all":
        run_single_shard(args.shard, out_dir, args.epochs, args.call_budget, args.cap_scale)
        return

    # Spawn 3 isolated OS subprocesses (1 OSMesa context per process)
    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    procs: list[tuple[str, subprocess.Popen[Any]]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for sname in SHARDS:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out-dir",
            str(out_dir),
            "--shard",
            sname,
            "--epochs",
            str(args.epochs),
            "--call-budget",
            str(args.call_budget),
            "--cap-scale",
            str(args.cap_scale),
        ]
        log_f = (out_dir / f"s7_{sname}.log").open("a", encoding="utf-8")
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
