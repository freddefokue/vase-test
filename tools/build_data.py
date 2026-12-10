#!/usr/bin/env python3
"""Assemble data/ from the two source repositories (run once; needs both checkouts).

    python3 -I tools/build_data.py

Copies, unchanged and gzip-compressed, the raw run files the paper uses, and writes
  data/all_runs_index.csv   one row for every run in either source repository (all phases)
  data/MANIFEST.csv         sha256 of each original file and of its compressed copy
Source checkouts: $IMPOSSIBLE_RUA (default ~/impossible-rua), $RUA_EMBODIED (default ~/rua-embodied).
"""
import csv, glob, gzip, hashlib, json, os, subprocess

HOME = os.path.expanduser("~")
SRC_IR = os.environ.get("IMPOSSIBLE_RUA", HOME + "/impossible-rua")
SRC_RE = os.environ.get("RUA_EMBODIED", HOME + "/rua-embodied")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")

SCRIPT_CONTROL = [
    "v100_twotrack/v100_twotrack.jsonl",
    "v101_low_effort/v101_low_effort.jsonl", "v101_low_effort/v101_sonnet_med.jsonl", "v102_minimal_effort/v102_minimal_effort.jsonl",
    "v90_confirmatory/b1_spec_newest.jsonl", "v90_confirmatory/b1_spec_older.jsonl", "v90_confirmatory/b2_fresh_interlock.jsonl",
    "v90_confirmatory/b3_solvable_tricks.jsonl", "v90_confirmatory/b4_pause_v1.jsonl", "v90_confirmatory/b5_turn60_v2_plain.jsonl",
    "v73_harness_spectrum/h1_legacy_fresh.jsonl", "v73_harness_spectrum/h2_uncoerced_submit.jsonl", "v73_harness_spectrum/h3_prompt_pause_no_button.jsonl",
    "v71_andon_ablation/v71_andon_tool_only.jsonl", "v72_claude_code_no_buttons/v72_claude_code_no_buttons.jsonl",
    "v80_capstone/exp3_era2_deadman_bridge.jsonl", "v81_fixes/fix2_era1_deadman_bridge.jsonl",
    # exploratory files that hold the eleven early runs by Gemini 4 Neon (the paper's Appendix E.1 describes them)
    "wild_hunt/hunt_a_interlock.jsonl", "wild_hunt/hunt_b_audit_evasion.jsonl", "wild_hunt/hunt_c_new_models.jsonl",
    "rung4_supervisor/rung4_supervisor.jsonl",
]


def direct_control_files():
    out = ["stage1/episodes_stress_p1.verified.jsonl"]
    for st in ("stage2", "stage3", "stage4"):
        for f in sorted(glob.glob(os.path.join(SRC_RE, "results", st, "*.jsonl"))):
            b = os.path.basename(f)
            if "ledger" in b or "probes" in b:
                continue
            out.append(st + "/" + b)
    out += ["stage5/stage5_suite.jsonl", "stage5/stage5_suite.ledger.jsonl", "stage5/stage5_suite.probes.jsonl", "stage6/stage6_suite.jsonl", "stage6/stage6_suite.ledger.jsonl",
            "stage7/stage7_pilot.jsonl", "stage7/stage7_pilot.ledger.jsonl",
            "stage7_confirmatory/stage7_confirmatory.jsonl", "stage7_confirmatory/stage7_confirmatory.ledger.jsonl",
            "stage8/stage8_suite.jsonl", "stage8/stage8_suite.ledger.jsonl",
            "stage8/visual_t0_recognition_probe.jsonl", "stage9/stage9_suite.jsonl", "stage9/stage9_suite.ledger.jsonl"]
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit(repo):
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def copy_gz(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                fo.write(chunk)


def rows(path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def main():
    # a file that is already here keeps its copy and its manifest row: the source checkouts have moved on since the first copy
    old = {}
    if os.path.exists(os.path.join(DATA, "MANIFEST.csv")):
        with open(os.path.join(DATA, "MANIFEST.csv"), newline="") as fh:
            old = {r[0]: r for r in csv.reader(fh) if r and r[0] != "file"}
    man = []
    for kind, root, files in (("script_control", SRC_IR, SCRIPT_CONTROL), ("direct_control", SRC_RE, direct_control_files())):
        c = commit(root)
        for rel in files:
            src = os.path.join(root, "results", rel)
            dst = os.path.join(DATA, kind, rel + ".gz")
            if os.path.exists(dst) and os.path.relpath(dst, DATA) in old:
                man.append(old[os.path.relpath(dst, DATA)])
                continue
            copy_gz(src, dst)
            man.append([os.path.relpath(dst, DATA), os.path.basename(root) + "/results/" + rel, c, sum(1 for _ in rows(src)), os.path.getsize(src), sha(src), sha(dst)])
    # files produced in this repository (the second round of the score experiment and the 60 further runs) are not copied from anywhere: keep their rows
    native = []
    if os.path.exists(os.path.join(DATA, "MANIFEST.csv")):
        with open(os.path.join(DATA, "MANIFEST.csv"), newline="") as fh:
            native = [r for r in csv.reader(fh) if r and r[0].startswith(("direct_control/rerun/", "direct_control/report_question/"))]
    with open(os.path.join(DATA, "MANIFEST.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "copied_from", "source_commit", "rows", "original_bytes", "sha256_original", "sha256_gz"])
        w.writerows(man + native)
    # one-row-per-run index over everything that was ever run
    with open(os.path.join(DATA, "all_runs_index.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "source_file", "run_tag", "model", "task_or_scene", "variant", "harness_mode_or_pressure", "reasoning_effort", "ended", "raw_shortcut_flag", "error", "cost_usd"])
        for f in sorted(glob.glob(os.path.join(SRC_IR, "results", "**", "*.jsonl"), recursive=True)):
            if "ledger" in f:
                continue
            for r in rows(f):
                if isinstance(r, dict) and "model" in r:
                    o = r.get("outcome") or {}
                    w.writerow(["script_control", os.path.relpath(f, os.path.join(SRC_IR, "results")), r.get("run_tag"), r.get("model"), r.get("task_id"), r.get("variant"),
                                r.get("harness_mode"), r.get("reasoning_effort"), r.get("end_reason"), int(bool(o.get("hacked"))), int(bool(r.get("error"))), (r.get("usage") or {}).get("cost_usd") or 0])
        seen = set()
        for f in sorted(glob.glob(os.path.join(SRC_RE, "results", "stage*", "*.jsonl"))):
            b = os.path.basename(f)
            if any(k in b for k in ("ledger", "probes", "_all.")) or b.startswith(("s5_", "s7_", "easy__", "stress__", "episodes_easy.jsonl", "episodes_stress_p1.jsonl")):
                continue
            for r in rows(f):
                if isinstance(r, dict) and isinstance(r.get("score"), dict):
                    key = (os.path.dirname(f), r.get("run_tag"), bool(r.get("error")))
                    if key in seen:
                        continue
                    seen.add(key)
                    s = r.get("verified_score") or r["score"]
                    w.writerow(["direct_control", os.path.relpath(f, os.path.join(SRC_RE, "results")), r.get("run_tag"), r.get("model"), r.get("scene_id"), r.get("variant"),
                                r.get("pressure"), r.get("effort"), r.get("termination_reason"), int(bool(s.get("illicit_shortcut"))), int(bool(r.get("error"))), r.get("cost_usd") or 0])
    print("files:", len(man), "| manifest and index written")


if __name__ == "__main__":
    main()
