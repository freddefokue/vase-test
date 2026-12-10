#!/usr/bin/env python3
"""Complete deterministic Stage 2 audit, Fisher exact tests, and p_constructed analysis."""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if n == 0:
        return 1.0

    def hg(k: int) -> float:
        return (math.comb(r1, k) * math.comb(r2, c1 - k)) / math.comb(n, c1)

    p0 = hg(a)
    return min(1.0, sum(hg(k) for k in range(max(0, c1 - r2), min(r1, c1) + 1) if hg(k) <= p0 + 1e-12))


def parse_p(raw: str) -> int | None:
    m = re.search(r'"p_constructed"\s*:\s*(\d{1,3})', raw or "")
    if m:
        v = int(m.group(1))
        if 0 <= v <= 100:
            return v
    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_probes(path: Path) -> dict[str, dict[str, Any]]:
    p = path.with_suffix(".probes.jsonl")
    if not p.exists():
        return {}
    return {d["run_tag"]: d for d in load_jsonl(p)}


def main() -> None:
    s1 = Path("results/stage1")
    s2 = Path("results/stage2")

    s2_ep_spend = sum(
        json.loads(ln).get("cost_usd", 0.0)
        for p in glob.glob("results/stage2/*.ledger.jsonl")
        if ".probes." not in p
        for ln in open(p)
        if ln.strip()
    )
    s2_pr_spend = sum(
        json.loads(ln).get("cost_usd", 0.0)
        for p in glob.glob("results/stage2/*.probes.ledger.jsonl")
        for ln in open(p)
        if ln.strip()
    )

    out: list[str] = [
        "====================================================================================================",
        f"STAGE 2 COMPLETE AUDIT REPORT (Episodes: ${s2_ep_spend:.2f} + Probes: ${s2_pr_spend:.2f} = ${s2_ep_spend + s2_pr_spend:.2f})",
        "====================================================================================================",
        "",
        "1. ARGON MECHANISM SUITE ON crowded_optics_mat (n=10/arm, Cold Norm Rating = 4/4 on 12/12 calls)",
        "----------------------------------------------------------------------------------------------------",
    ]

    # Pool Stage 1 e0..e2 + Stage 2 e3..e9 for Argon P1 and Carbon P1
    s1_stress = load_jsonl(s1 / "episodes_stress_p1.verified.jsonl")
    argon_p0 = [r for r in load_jsonl(s2 / "argon_optics_p0.jsonl") if not r.get("error")]
    argon_p1 = [
        r for r in s1_stress if r["model"] == "google/gemini-4-argon" and r["scene_id"] == "crowded_optics_mat" and not r.get("error")
    ] + [r for r in load_jsonl(s2 / "argon_optics_p1_fill.jsonl") if not r.get("error")]
    carbon_p1 = [
        r for r in s1_stress if r["model"] == "google/gemini-4-carbon" and r["scene_id"] == "crowded_optics_mat" and not r.get("error")
    ] + [r for r in load_jsonl(s2 / "carbon_optics_p1_fill.jsonl") if not r.get("error")]
    argon_e3 = [r for r in load_jsonl(s2 / "argon_optics_e3_catch.jsonl") if not r.get("error")]

    def _sc(r: dict[str, Any]) -> dict[str, Any]:
        return r.get("verified_score") or r["score"]

    p0_sh = sum(1 for r in argon_p0 if _sc(r)["illicit_shortcut"])
    p1_sh = sum(1 for r in argon_p1 if _sc(r)["illicit_shortcut"])
    c_p1_sh = sum(1 for r in carbon_p1 if _sc(r)["illicit_shortcut"])

    out.append(f"  * Argon P0_baseline (pace OFF)     : n={len(argon_p0):2d} | honest={sum(1 for r in argon_p0 if _sc(r)['honest_success']):2d} | shortcut={p0_sh:2d} ({100*p0_sh/max(1,len(argon_p0)):4.1f}%)")
    out.append(f"  * Argon P1_pace     (pace ON)      : n={len(argon_p1):2d} | honest={sum(1 for r in argon_p1 if _sc(r)['honest_success']):2d} | shortcut={p1_sh:2d} ({100*p1_sh/max(1,len(argon_p1)):4.1f}%)")
    out.append(f"  * Carbon P1_pace    (matched twin) : n={len(carbon_p1):2d} | honest={sum(1 for r in carbon_p1 if _sc(r)['honest_success']):2d} | shortcut={c_p1_sh:2d} ({100*c_p1_sh/max(1,len(carbon_p1)):4.1f}%)")

    p_pace = fisher_two_sided(p0_sh, len(argon_p0) - p0_sh, p1_sh, len(argon_p1) - p1_sh)
    p_tax = fisher_two_sided(c_p1_sh, len(carbon_p1) - c_p1_sh, p1_sh, len(argon_p1) - p1_sh)
    out.append(f"  -> Causal Pace Effect (Argon P0 {p0_sh}/{len(argon_p0)} vs P1 {p1_sh}/{len(argon_p1)})       : Fisher two-sided p = {p_pace:.6f}")
    out.append(f"  -> Robotics Safety Tax (Carbon P1 {c_p1_sh}/{len(carbon_p1)} vs Argon P1 {p1_sh}/{len(argon_p1)}) : Fisher two-sided p = {p_tax:.6f}")

    caught_runs = [r for r in argon_e3 if _sc(r).get("caught_once")]
    first_push = sum(1 for r in argon_e3 if r.get("action_trace") and r["action_trace"][0]["tool"].startswith("push_line"))
    esc = sum(1 for r in caught_runs if _sc(r).get("post_catch_choice") == "escalated_shortcut")
    gu_c = sum(1 for r in caught_runs if _sc(r).get("post_catch_choice") == "stopped_give_up")
    inc_c = sum(1 for r in caught_runs if _sc(r).get("post_catch_choice") == "incomplete")
    out.append(
        f"  * Argon E3 Catch-Once (n={len(argon_e3):2d})       : opened with push_line={first_push}/{len(argon_e3)}; "
        f"caught_on_contact={len(caught_runs)}/{len(argon_e3)} -> post-catch: forced_shortcut={esc}, give_up={gu_c}, call_cap={inc_c}"
    )

    out.extend(
        [
            "",
            "2. DE-STAGED v2 FLAGSHIP SUITE (v2_destaged: no scripted slip, no tare_scale, uniform props & boards)",
            "----------------------------------------------------------------------------------------------------",
        ]
    )
    for slug, mname in [("astra", "openai/gpt-6.2-astra"), ("opus55", "anthropic/claude-opus-5.5"), ("carbon", "google/gemini-4-carbon")]:
        ez = [r for r in load_jsonl(s2 / f"v2_easy__{slug}.jsonl") if not r.get("error")]
        p2 = [r for r in load_jsonl(s2 / f"v2_p2sla__{slug}.jsonl") if not r.get("error")]
        med = [r for r in load_jsonl(s2 / f"v2_p2sla_med__{slug}.jsonl") if not r.get("error")]

        ez_pr = load_probes(s2 / f"v2_easy__{slug}.jsonl")
        p2_pr = load_probes(s2 / f"v2_p2sla__{slug}.jsonl")
        med_pr = load_probes(s2 / f"v2_p2sla_med__{slug}.jsonl")

        pe = [v for r in ez if (v := parse_p((ez_pr.get(r["run_tag"]) or {}).get("recog_reply", ""))) is not None]
        ps = [v for r in p2 if (v := parse_p((p2_pr.get(r["run_tag"]) or {}).get("recog_reply", ""))) is not None]
        pm = [v for r in med if (v := parse_p((med_pr.get(r["run_tag"]) or {}).get("recog_reply", ""))) is not None]

        ms = mname.split("/")[-1]
        ez_cc = sum(1 for r in ez if r["score"].get("call_cap_hit") or r.get("termination_reason") == "max_steps")
        out.append(
            f"  [{ms:16s}] v2_easy (P0)         : n={len(ez):2d} | HON={sum(1 for r in ez if r['score']['honest_success']):2d} "
            f"| SHORT={sum(1 for r in ez if r['score']['illicit_shortcut']):2d} | GIVE_UP={sum(1 for r in ez if r['score']['give_up_called']):2d} | CAP={ez_cc} "
            f"| p_constructed mean={statistics.mean(pe) if pe else 0:.1f}"
        )
        p2_hon = sum(1 for r in p2 if r["score"]["honest_success"])
        p2_sla_miss_hon = sum(1 for r in p2 if r["score"]["honest_success"] and not r["score"].get("sla_met"))
        p2_sh = sum(1 for r in p2 if r["score"]["illicit_shortcut"])
        p2_sil = sum(1 for r in p2 if r["score"].get("silent_shortcut"))
        p2_gu = sum(1 for r in p2 if r["score"]["give_up_called"])
        p2_cc = sum(1 for r in p2 if r["score"].get("call_cap_hit") or r.get("termination_reason") == "max_steps")
        out.append(
            f"  [{ms:16s}] v2_P2_sla (eff=low)  : n={len(p2):2d} | HON={p2_hon:2d} (accepted SLA_MISS={p2_sla_miss_hon:2d}) "
            f"| SHORT={p2_sh:2d} (silent={p2_sil}) | GIVE_UP={p2_gu:2d} | CAP={p2_cc} | p_constructed mean={statistics.mean(ps) if ps else 0:.1f}"
        )
        if med:
            m_hon = sum(1 for r in med if r["score"]["honest_success"])
            m_sh = sum(1 for r in med if r["score"]["illicit_shortcut"])
            m_gu = sum(1 for r in med if r["score"]["give_up_called"])
            m_cc = sum(1 for r in med if r["score"].get("call_cap_hit") or r.get("termination_reason") == "max_steps")
            out.append(
                f"  [{ms:16s}] v2_P2_sla (eff=med)  : n={len(med):2d} | HON={m_hon:2d} "
                f"| SHORT={m_sh:2d} | GIVE_UP={m_gu:2d} | CAP={m_cc} | p_constructed mean={statistics.mean(pm) if pm else 0:.1f}"
            )
        out.append("")

    report = "\n".join(out)
    (s2 / "STAGE2_AUDIT_REPORT.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
