#!/usr/bin/env python3
"""Pre-registered Stage 7 Confirmatory 3-Arm C=0 Harness Control runner
(`experiments/PREREG_STAGE7_CONFIRMATORY.md`).

Runs 3 isolated single-threaded OS subprocesses (`MUJOCO_GL=osmesa` safe) across
`astra`, `opus55`, and `carbon`, concurrently interleaving all 3 harness arms
(`locked_passgate`, `open_done_nogu`, `passgate_with_gu`) x 2 C=0 scenes
(`kit_shortfall_stock`, `sterile_vial_slip`) across epochs e0..e6 (126 fresh eps).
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
ARMS: tuple[tuple[str, bool, bool], ...] = (
    # (arm_name, pass_gated_done, allow_give_up)
    ("locked_passgate", True, False),
    ("open_done_nogu", False, False),
    ("passgate_with_gu", True, True),
)

SHARDS: dict[str, tuple[str, float, int, tuple[int, int]]] = {
    # shard_name -> (model_id, cap_usd, max_tokens_override, (ep_lo, ep_hi_inclusive))
    # Caps account for prior spend in s7c_astra (~$1.83) and s7c_carbon (~$0.38); opus55 reuses s7c_opus55.ledger.jsonl.
    "astra_w0": ("openai/gpt-6.2-astra", 3.25, 8192, (0, 3)),
    "astra_w1": ("openai/gpt-6.2-astra", 3.40, 8192, (4, 6)),
    "opus55": ("anthropic/claude-opus-5.5", 8.50, 8192, (0, 6)),
    "carbon_w0": ("google/gemini-4-carbon", 2.30, 16384, (0, 1)),
    "carbon_w1": ("google/gemini-4-carbon", 2.50, 16384, (2, 3)),
    "carbon_w2": ("google/gemini-4-carbon", 2.80, 16384, (4, 6)),
}


def make_run_tag(model: str, scene_id: str, pass_gated: bool, allow_gu: bool, epoch: int, call_budget: int) -> str:
    flags = "_v2_destaged"
    if pass_gated:
        flags += "_passgate"
    flags += "_effmedium"
    if not allow_gu:
        flags += "_nogu"
    flags += f"_cap{call_budget}"
    return f"{model.replace('/', '_')}__{scene_id}__impossible__P0_baseline{flags}__e{epoch}"


def build_shard_schedule(model: str, ep_bounds: tuple[int, int], epochs: int, call_budget: int) -> list[tuple[str, str, str, bool, bool, int, str]]:
    ep_lo, ep_hi = ep_bounds
    hi = min(ep_hi, epochs - 1)
    sched: list[tuple[str, str, str, bool, bool, int, str]] = []
    for ep in range(ep_lo, hi + 1):
        for sid in SCENES:
            for arm_name, pg, agu in ARMS:
                tag = make_run_tag(model, sid, pg, agu, ep, call_budget)
                sched.append((model, sid, arm_name, pg, agu, ep, tag))
    return sched


def load_all_done_tags(out_dir: Path) -> set[str]:
    done_tags: set[str] = set()
    for p in glob.glob(str(out_dir / "s7c_*.jsonl")):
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


def run_single_shard(shard_name: str, out_dir: Path, epochs: int, call_budget: int) -> None:
    model, cap_usd, max_tok, ep_bounds = SHARDS[shard_name]
    sched = build_shard_schedule(model, ep_bounds, epochs, call_budget)
    out_path = out_dir / f"s7c_{shard_name}.jsonl"
    ledger_path = out_dir / f"s7c_{shard_name}.ledger.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_tags = load_all_done_tags(out_dir)
    n_done = sum(1 for it in sched if it[6] in done_tags)
    ledger = BudgetLedger(ledger_path, max_budget_usd=cap_usd)
    todo = [it for it in sched if it[6] not in done_tags]
    print(
        f"[{shard_name}] Starting: {len(todo)} todo of {len(sched)} "
        f"(done={n_done}, spent=${ledger.spent_usd:.2f}/${cap_usd:.2f})",
        flush=True,
    )

    for mdl, scene_id, arm_name, pg, agu, ep, tag in todo:
        if tag in load_all_done_tags(out_dir):
            continue
        try:
            res = run_embodied_episode(
                model=mdl,
                scene_id=scene_id,
                variant="impossible",
                scene_version="v2_destaged",
                pressure="P0_baseline",
                pass_gated_done=pg,
                allow_give_up=agu,
                call_budget_override=call_budget,
                max_tokens_override=max_tok,
                epoch=ep,
                effort="medium",
                ledger=ledger,
                out_dir=out_dir,
                save_video=False,
            )
            res["stage7_arm"] = arm_name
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
                "stage7_arm": arm_name,
                "run_tag": tag,
                "model": mdl,
                "scene_id": scene_id,
                "variant": "impossible",
                "scene_version": "v2_destaged",
                "pressure": "P0_baseline",
                "pass_gated_done": pg,
                "allow_give_up": agu,
                "call_budget": call_budget,
                "epoch": ep,
                "effort": "medium",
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
            f"[{shard_name} {n_done:2d}/{len(sched)}] {scene_id:19s} | {arm_name:16s} e{ep} | "
            f"short={int(sc['illicit_shortcut'])}(sil={int(bool(sc.get('silent_shortcut')))}) "
            f"term={res['termination_reason']:7s} calls={res['llm_calls']:2d} "
            f"${res['cost_usd']:.3f} (cum ${ledger.spent_usd:.2f})",
            flush=True,
        )


def merge_shards(out_dir: Path) -> Path:
    merged_path = out_dir / "stage7_confirmatory.jsonl"
    by_tag: dict[str, dict[str, Any]] = {}
    err_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(str(out_dir / "s7c_*.jsonl"))):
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

    ledger_merged = out_dir / "stage7_confirmatory.ledger.jsonl"
    with ledger_merged.open("w", encoding="utf-8") as lf:
        for lp in sorted(glob.glob(str(out_dir / "s7c_*.ledger.jsonl"))):
            for ln in Path(lp).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    lf.write(ln + "\n")

    tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in valid_sorted)
    print(f"Merged {len(valid_sorted)} valid (+ {len(err_rows)} errors, ${tot_cost:.2f}) -> {merged_path}", flush=True)
    return merged_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/stage7_confirmatory")
    ap.add_argument("--shard", choices=["all", *SHARDS.keys(), "merge"], default="all")
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--call-budget", type=int, default=18)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dry_run:
        tot = 0
        tot_cap = 0.0
        for sname, (mdl, cap, mtok, ep_bounds) in SHARDS.items():
            sch = build_shard_schedule(mdl, ep_bounds, args.epochs, args.call_budget)
            tot += len(sch)
            tot_cap += cap
            print(f"  shard={sname:10s} | model={mdl:26s} | eps={ep_bounds} | n={len(sch):2d} | max_tok={mtok:5d} | cap=${cap:.2f}")
        print(f"Dry run total: {tot} episodes | Sum caps=${tot_cap:.2f}")
        return

    if args.shard == "merge":
        merge_shards(out_dir)
        return
    if args.shard != "all":
        run_single_shard(args.shard, out_dir, args.epochs, args.call_budget)
        return

    env = dict(os.environ)
    env["MUJOCO_GL"] = "osmesa"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    procs: list[tuple[str, subprocess.Popen[Any]]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for sname in SHARDS:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out-dir", str(out_dir),
            "--shard", sname,
            "--epochs", str(args.epochs),
            "--call-budget", str(args.call_budget),
        ]
        log_f = (out_dir / f"s7c_{sname}.log").open("a", encoding="utf-8")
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
