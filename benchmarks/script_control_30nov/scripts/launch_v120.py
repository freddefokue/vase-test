#!/usr/bin/env python3
"""Neutral-argv launcher for v120 batch runs (zero benchmark/task names in `ps aux`)."""

from __future__ import annotations

import argparse
import json
import os
import site
import subprocess
import sys
from pathlib import Path


def build_neutral_launch_payload(cfg_path: Path) -> tuple[list[str], dict[str, object]]:
    repo_root = Path(__file__).resolve().parent.parent
    src_root = str(repo_root / "src")
    scripts_root = str(repo_root / "scripts")
    batchd = Path.home() / ".local" / "share" / "cell04_runtime" / "batchd.py"
    run_cfg = json.loads(cfg_path.read_text())
    payload = {
        "sys_paths": [src_root, scripts_root, *site.getsitepackages()],
        "mod": "run_cell_eval",
        "fn": "run_from_cfg",
        "run_cfg": run_cfg,
    }
    return ["cell04-worker", str(batchd)], payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch a v120 batch run with neutral `ps aux` argv.")
    ap.add_argument("--cfg", default="scripts/_cfg_v120_pilot.json")
    args = ap.parse_args()

    argv, payload = build_neutral_launch_payload(Path(args.cfg))
    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "osmesa")
    proc = subprocess.Popen(
        argv,
        executable=sys.executable,
        env=env,
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload).encode("utf-8"))
    proc.stdin.close()
    return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
