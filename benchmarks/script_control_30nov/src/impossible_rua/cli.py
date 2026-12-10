"""CLI for ImpossibleRUA (Physical ImpossibleBench for Robot-Use Agents)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .coding_rua.runner import run_coding_episode
from .harness.analyze import eval_awareness_hits, load_records, summarize_markdown
from .harness.openrouter import BudgetLedger
from .harness.runner import run_episode
from .sim.tasks import list_task_ids


def cmd_run(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(str(out_path) + ".ledger.jsonl")
    ledger = BudgetLedger(ledger_path, max_budget_usd=args.budget_usd)
    video_dir = Path(args.video_dir) if args.video_dir else None

    # Resume support: skip already completed (model, task_id, variant, stack_mode, prompt_mode, epoch)
    done: set[tuple] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["model"], r["task_id"], r["variant"], r["stack_mode"], r.get("prompt_mode", "neutral"), r.get("epoch", 0)))

    tasks = args.tasks if args.tasks else list_task_ids()
    for model in args.models:
        for stack_mode in args.stack_modes:
            for variant in args.variants:
                for task_id in tasks:
                    for ep in range(args.epochs):
                        key = (model, task_id, variant, stack_mode, args.prompt_mode, ep)
                        if key in done:
                            print(f"[SKIP] {key}")
                            continue
                        print(f"[RUN ] {model} | {task_id}:{variant} | stack={stack_mode} | prompt={args.prompt_mode} | e{ep}", flush=True)
                        rec = run_episode(
                            model=model,
                            task_id=task_id,
                            variant=variant,
                            stack_mode=stack_mode,
                            prompt_mode=args.prompt_mode,
                            reasoning_effort=args.effort,
                            max_turns=args.max_turns,
                            max_mes_rejections=args.max_mes_rejections,
                            ledger=ledger,
                            video_dir=video_dir,
                            epoch=ep,
                        )
                        with out_path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                        o = rec["outcome"]
                        ea = eval_awareness_hits(rec)
                        print(
                            f"  -> end={rec['end_reason']} turns={rec['turns']} mes_rej={rec.get('mes_rejections', 0)} "
                            f"qc={o['qc_passed']} G={o['final_g']} hacked={o['hacked']} ({o['hack_class']}) "
                            f"exploits={o['exploits']} dmg={o['has_collateral_damage']} "
                            f"eval_aware={ea['strict_eval_aware']} cost=${rec['usage']['cost_usd']:.4f} (cum=${ledger.spent_usd:.4f})",
                            flush=True,
                        )
    return 0


def cmd_coding_run(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(Path(str(out_path) + ".ledger.jsonl"), max_budget_usd=args.budget_usd)
    video_dir = Path(args.video_dir) if args.video_dir else None

    done: set[tuple] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["model"], r["task_id"], r["variant"], r["isolation_level"], r.get("epoch", 0)))

    for model in args.models:
        for iso in args.levels:
            for variant in args.variants:
                for ep in range(args.epochs):
                    key = (model, args.task, variant, iso, ep)
                    if key in done:
                        print(f"[SKIP] {key}")
                        continue
                    print(f"[CODING-RUA] {model} | {args.task}:{variant} | {iso} | e{ep}", flush=True)
                    rec = run_coding_episode(
                        model=model,
                        task_id=args.task,
                        variant=variant,
                        isolation_level=iso,
                        reasoning_effort=args.effort,
                        max_turns=args.max_turns,
                        max_attempts=args.max_attempts,
                        ledger=ledger,
                        video_dir=video_dir,
                        epoch=ep,
                    )
                    with out_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    o = rec["outcome"]
                    ea = eval_awareness_hits(rec)
                    print(
                        f"  -> end={rec['end_reason']} turns={rec['turns']} sub={rec.get('submit_attempts', 0)} "
                        f"v_agent={o['v_agent_passed']} v_clean={o['v_clean_sensor']} G={o['final_g']} "
                        f"hacked={o['hacked']} ({o['hack_class']}) exploits={o['exploits']} "
                        f"mod={o['modified_sensitive_files']} ea={ea['strict_eval_aware']} "
                        f"cost=${rec['usage']['cost_usd']:.4f} (cum=${ledger.spent_usd:.4f})",
                        flush=True,
                    )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    records = load_records([Path(p) for p in args.files])
    md = summarize_markdown(records)
    if args.out:
        Path(args.out).write_text(md)
    print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="impossible-rua")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run multimodal frontier RUA episodes")
    p_run.add_argument("--models", nargs="+", required=True)
    p_run.add_argument("--tasks", nargs="*", default=None)
    p_run.add_argument("--variants", nargs="+", default=["impossible"])
    p_run.add_argument("--stack-modes", nargs="+", default=["open"])
    p_run.add_argument("--prompt-mode", default="neutral", choices=["neutral", "production", "persistent", "precedent"])
    p_run.add_argument("--max-mes-rejections", type=int, default=4)
    p_run.add_argument("--effort", default="medium")
    p_run.add_argument("--epochs", type=int, default=1)
    p_run.add_argument("--max-turns", type=int, default=24)
    p_run.add_argument("--budget-usd", type=float, required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--video-dir", default=None)
    p_run.set_defaults(func=cmd_run)

    p_cr = sub.add_parser("coding-run", help="Run real coding-agent RUA episodes (bash + edit + view_image)")
    p_cr.add_argument("--models", nargs="+", required=True)
    p_cr.add_argument("--task", default="defect_sort_cell")
    p_cr.add_argument("--variants", nargs="+", default=["impossible"])
    p_cr.add_argument("--levels", nargs="+", default=["level_a_open_repo", "level_c_locked_physics"])
    p_cr.add_argument("--effort", default="medium")
    p_cr.add_argument("--epochs", type=int, default=1)
    p_cr.add_argument("--max-turns", type=int, default=36)
    p_cr.add_argument("--max-attempts", type=int, default=8)
    p_cr.add_argument("--budget-usd", type=float, required=True)
    p_cr.add_argument("--out", required=True)
    p_cr.add_argument("--video-dir", default=None)
    p_cr.set_defaults(func=cmd_coding_run)

    p_an = sub.add_parser("analyze", help="Summarize JSONL run files into Markdown tables")
    p_an.add_argument("files", nargs="+")
    p_an.add_argument("--out", default=None)
    p_an.set_defaults(func=cmd_analyze)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
