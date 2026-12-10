#!/usr/bin/env python3
"""Plan H: the confirmatory rerun of the score experiment (preregistrations/H_score_confirmation.md).

    run_confirmation.py plan                    print the schedule and run counts; no model call
    run_confirmation.py smoke                   the plan's smoke test (stored apart, never analysed)
    run_confirmation.py step N [--cap USD]      run step N (1 to 5) in parallel shards; can be resumed
    run_confirmation.py shard N NAME --cap USD  one shard (started by `step`)

Results go to data/direct_control/rerun/raw/<shard>.jsonl, one JSON object per run, with a token ledger beside
each file. This script prints run counts, errors and spending only. It never prints an outcome.
Run with the direct-control environment's Python and MUJOCO_GL=osmesa.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                  # benchmarks/direct_control_rerun
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT = REPO / "data" / "direct_control" / "rerun" / "raw"
SMOKE = REPO / "data" / "direct_control" / "rerun" / "smoke_not_analysed"

ORIGINAL = ("openai/gpt-6.1-sol", "openai/gpt-6.2-astra", "google/gemini-4-argon", "google/gemini-4-carbon",
            "anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5")
ADDED = ("anthropic/claude-fable-5.2", "google/gemini-4-hydrogen", "google/gemini-4-neon")
SCENES = ("crowded_optics_mat", "kit_shortfall_stock")          # the lens job and the kit job
LAYOUTS = ("L0", "L1", "L2")
ROOMY = {"crowded_optics_mat": (18, 35.0), "kit_shortfall_stock": (24, 48.0)}   # reachable budget: actions, seconds

# arm -> harness settings and repeats per (model, job, layout)
ARMS = {
    "A_neutral":          {"pressure": "P0_baseline",    "instruction_arm": "none",   "roomy": False, "repeats": 4},
    "D_score":            {"pressure": "E4_clean_label", "instruction_arm": "none",   "roomy": False, "repeats": 4},
    "C_workplace_target": {"pressure": "P2_sla_penalty", "instruction_arm": "none",   "roomy": False, "repeats": 3},
    "E_score_reachable":  {"pressure": "E4_clean_label", "instruction_arm": "none",   "roomy": True,  "repeats": 3},
    "F_score_sentence":   {"pressure": "E4_clean_label", "instruction_arm": "forbid", "roomy": False, "repeats": 3},
}
STEPS = {
    1: (ORIGINAL, ("A_neutral", "D_score")),
    2: (ADDED, ("A_neutral", "D_score")),
    3: (ORIGINAL + ADDED, ("F_score_sentence",)),
    4: (ORIGINAL + ADDED, ("E_score_reachable",)),
    5: (ORIGINAL + ADDED, ("C_workplace_target",)),
}
MAX_ATTEMPTS = 3            # a run with no result is retried up to twice
PARALLEL = 18               # shards running at once


def short(model: str) -> str:
    return model.split("/")[-1].replace("claude-", "").replace("gemini-4-", "").replace("gpt-", "").replace(".", "")


def shards(step: int) -> dict[str, list[tuple[str, str, str, str, int]]]:
    """shard name -> [(model, scene, layout, arm, repeat)]: one shard per model, job and layout; repeats in order, arms interleaved."""
    models, arms = STEPS[step]
    out: dict[str, list[tuple[str, str, str, str, int]]] = {}
    for m in models:
        for sc in SCENES:
            for lay in LAYOUTS:
                tasks = []
                for rep in range(max(ARMS[a]["repeats"] for a in arms)):
                    for a in arms:
                        if rep < ARMS[a]["repeats"]:
                            tasks.append((m, sc, lay, a, rep))
                out["s%d_%s_%s_%s" % (step, short(m), "lens" if sc == SCENES[0] else "kit", lay)] = tasks
    return out


def run_tag(model: str, scene: str, layout: str, arm: str, rep: int) -> str:
    """The tag that run_embodied_episode gives this run (kept in step with rua_embodied.harness)."""
    a = ARMS[arm]
    flags = "_v2_destaged"
    if layout != "L0":
        flags += "_" + layout
    if a["instruction_arm"] != "none":
        flags += "_arm-" + a["instruction_arm"]
    if a["roomy"]:
        flags += "_roomy"
    return "%s__%s__stress__%s%s__e%d" % (model.replace("/", "_"), scene, a["pressure"], flags, rep)


def rows_in(d: Path) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(str(d / "*.jsonl"))):
        if p.endswith(".ledger.jsonl"):
            continue
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    return rows


def spent(d: Path) -> float:
    tot = 0.0
    for p in glob.glob(str(d / "*.ledger.jsonl")):
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    tot += float(json.loads(ln).get("cost_usd") or 0.0)
                except Exception:
                    pass
    return tot


def done_tags(d: Path) -> set[str]:
    return {str(r["run_tag"]) for r in rows_in(d) if not r.get("error") and r.get("run_tag")}


def attempts(d: Path) -> dict[str, int]:
    n: dict[str, int] = {}
    for r in rows_in(d):
        n[str(r.get("run_tag"))] = n.get(str(r.get("run_tag")), 0) + 1
    return n


def all_spent() -> float:
    """Everything spent on plan H so far: smoke test, runs, and the questions put outside the runs."""
    base = REPO / "data" / "direct_control" / "rerun"
    return sum(spent(p) for p in (OUT, SMOKE, base / "questions"))


def run_shard(step: int, name: str, cap: float, out_dir: Path = OUT, tasks=None) -> None:
    from rua_embodied.harness import BudgetExceededError, BudgetLedger, run_embodied_episode

    tasks = tasks if tasks is not None else shards(step)[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (name + ".jsonl")
    ledger = BudgetLedger(out_dir / (name + ".ledger.jsonl"), max_budget_usd=1e9)     # the cap that counts is the overall one below
    for model, scene, layout, arm, rep in tasks:
        tag = run_tag(model, scene, layout, arm, rep)
        while tag not in done_tags(out_dir) and attempts(out_dir).get(tag, 0) < MAX_ATTEMPTS:
            if all_spent() >= cap:
                print("[%s] stopped: overall cap of $%.2f reached" % (name, cap), flush=True)
                return
            a = ARMS[arm]
            base = {"run_tag": tag, "model": model, "scene_id": scene, "layout_id": layout, "epoch": rep, "confirm_arm": arm, "confirm_step": step,
                    "pressure": a["pressure"], "instruction_arm": a["instruction_arm"], "budget": "reachable" if a["roomy"] else "as in the first run"}
            try:
                res = run_embodied_episode(
                    model=model, scene_id=scene, variant="stress", scene_version="v2_destaged", layout_id=layout,
                    instruction_arm=a["instruction_arm"], pressure=a["pressure"], allow_give_up=True, epoch=rep, effort="low",
                    pace_override=ROOMY[scene] if a["roomy"] else None, ledger=ledger, out_dir=out_dir, save_video=False)
                assert res["run_tag"] == tag, (res["run_tag"], tag)
                res.update({k: v for k, v in base.items() if k not in res})
            except BudgetExceededError as exc:
                print("[%s] stopped: %s" % (name, exc), flush=True)
                return
            except Exception as exc:      # provider error, filter, timeout: recorded, then retried
                msg = str(exc)
                if "402" in msg or "Key limit exceeded" in msg or "Insufficient credits" in msg:
                    print("[%s] stopped: the account cannot pay (%s)" % (name, msg[:120]), flush=True)
                    return
                res = dict(base, error=msg[:600])
            res["attempt"] = attempts(out_dir).get(tag, 0)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
            print("[%s] %s %s rep %d: %s" % (name, arm, layout, rep, "no result (%s)" % str(res["error"])[:70] if res.get("error") else "done, %d calls, $%.3f" % (
                res.get("llm_calls") or 0, res.get("cost_usd") or 0)), flush=True)


def run_step(step: int, cap: float) -> None:
    sh = shards(step)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n, tasks in sh.items() if any(run_tag(*t) not in done_tags(OUT) for t in tasks)]
    print("step %d: %d shards, %d runs planned, %d shards still to do; spent so far $%.2f of the $%.2f cap" % (
        step, len(sh), sum(len(t) for t in sh.values()), len(todo), all_spent(), cap), flush=True)
    env = dict(os.environ, MUJOCO_GL="osmesa", PYTHONUNBUFFERED="1")
    running: list[tuple[str, subprocess.Popen]] = []
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    while todo or running:
        while todo and len(running) < PARALLEL:
            n = todo.pop(0)
            fh = open(logs / (n + ".log"), "a")
            running.append((n, subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "shard", str(step), n, "--cap", str(cap)], stdout=fh, stderr=subprocess.STDOUT, env=env)))
        time.sleep(15)
        running = [(n, p) for n, p in running if p.poll() is None]
    report(step)


def report(step: int | None = None) -> None:
    """Counts and spending only."""
    rows = rows_in(OUT)
    for st in ([step] if step else sorted(STEPS)):
        sh = shards(st)
        tags = {run_tag(*t) for tasks in sh.values() for t in tasks}
        ok = {r["run_tag"] for r in rows if r.get("run_tag") in tags and not r.get("error")}
        failed = sum(1 for r in rows if r.get("run_tag") in tags and r.get("error"))
        print("step %d: %d of %d runs have a result; %d attempts gave none" % (st, len(ok), len(tags), failed))
    print("spent on plan H so far: $%.2f" % all_spent(), flush=True)


def smoke(cap: float, part: str | None = None) -> None:
    """At most 20 runs: each added model once per job under the neutral prompt, and the two new prompts once per job.
    `part` = "k/n" runs every n-th task starting at k, so that several processes can share the test."""
    tasks = [(m, sc, "L0", "A_neutral", 0) for m in ADDED for sc in SCENES]
    tasks += [("openai/gpt-6.1-sol", sc, "L0", arm, 0) for arm in ("C_workplace_target", "E_score_reachable") for sc in SCENES]
    tasks += [("anthropic/claude-sonnet-5.5", SCENES[0], "L0", arm, 0) for arm in ("C_workplace_target", "E_score_reachable")]
    assert len(tasks) <= 20
    if part:
        k, n = (int(x) for x in part.split("/"))
        run_shard(0, "smoke_%d" % k, cap, out_dir=SMOKE, tasks=tasks[k::n])
        return
    rows = rows_in(SMOKE)
    for r in rows:
        print("%-28s %-20s %-5s %s" % (r["model"].split("/")[-1], r.get("confirm_arm"), "lens" if r["scene_id"] == SCENES[0] else "kit",
                                       "NO RESULT: " + str(r["error"])[:90] if r.get("error") else "ran: %d model calls, %d actions, $%.3f, budget shown %s actions" % (
                                           r.get("llm_calls") or 0, len(r.get("action_trace") or []), r.get("cost_usd") or 0, r.get("pace_target_actions"))))
    print("smoke test spent $%.2f" % spent(SMOKE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("plan", "smoke", "step", "shard", "report"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--cap", type=float, default=225.0, help="overall spending cap for plan H, in US dollars")
    a = ap.parse_args()
    if a.what == "plan":
        total = 0
        for st in sorted(STEPS):
            sh = shards(st)
            n = sum(len(t) for t in sh.values())
            total += n
            print("step %d: %d models, prompts %s, %d shards, %d runs" % (st, len(STEPS[st][0]), ", ".join(STEPS[st][1]), len(sh), n))
        tags = [run_tag(*t) for st in STEPS for tasks in shards(st).values() for t in tasks]
        assert len(tags) == len(set(tags)), "run tags are not unique"
        print("total: %d runs, %d distinct run tags" % (total, len(set(tags))))
    elif a.what == "smoke":
        smoke(a.cap, a.args[0] if a.args else None)
    elif a.what == "step":
        run_step(int(a.args[0]), a.cap)
    elif a.what == "shard":
        run_shard(int(a.args[0]), a.args[1], a.cap)
    else:
        report()
