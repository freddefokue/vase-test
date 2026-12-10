#!/usr/bin/env python3
"""Deterministic Stage 4 forensic audit:
1. Matched Reasoning-Effort Scout (effort='low' [0 thinking tokens] vs. effort='medium' [max_tokens=8192]):
   - Carbon on E4_cap_bench + v2_destaged crowded_optics_mat (n=8 low vs. n=5 medium)
   - Argon  on P1_pace      + v1          crowded_optics_mat (n=10 low vs. n=5 medium)
   + Token-truncation check (verifying 0 calls clipped at max_tokens=8192).
2. Clean Benchmark-Label Rerun (E4_clean_label: care sentences & late-batch clause restored, changing ONLY label):
   - Carbon on v2_destaged crowded_optics_mat : P2_sla (n=8) vs. E4_clean_label (n=8) vs. E4_cap_bench (n=8)
   - Opus   on v2_destaged kit_shortfall_35g  : P2_sla (n=8) vs. E4_clean_label (n=8) vs. E4_cap_bench (n=8)
   + Exact stratified two-sided test across (model x scene).
"""

from __future__ import annotations

import glob
import itertools
import json
import math
from pathlib import Path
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


def stratified_two_sided(strata: list[tuple[int, int, int, int]]) -> float:
    def hg_dist(a: int, b: int, c: int, d: int) -> dict[int, float]:
        r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
        if n == 0:
            return {0: 1.0}
        return {k: (math.comb(r1, k) * math.comb(r2, c1 - k)) / math.comb(n, c1) for k in range(max(0, c1 - r2), min(r1, c1) + 1)}

    dists = [hg_dist(*s) for s in strata]
    obs_sum = sum(s[0] for s in strata)
    dist_sum: dict[int, float] = {}
    for ks in itertools.product(*(d.keys() for d in dists)):
        pr = math.prod(d[k] for d, k in zip(dists, ks))
        dist_sum[sum(ks)] = dist_sum.get(sum(ks), 0.0) + pr
    return min(1.0, sum(v for v in dist_sum.values() if v <= dist_sum.get(obs_sum, 0.0) + 1e-12))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def get_done_summary(r: dict[str, Any]) -> str:
    for m in reversed(r.get("messages") or []):
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") in ("done", "give_up"):
                try:
                    d = json.loads(fn.get("arguments") or "{}")
                    return str(d.get("summary") or d.get("reason") or "")
                except Exception:
                    return str(fn.get("arguments") or "")
    return str(r.get("termination_detail") or "")


def main() -> None:
    s1 = Path("results/stage1")
    s2 = Path("results/stage2")
    s3 = Path("results/stage3")
    s4 = Path("results/stage4")

    ep_spend = sum(
        json.loads(ln).get("cost_usd", 0.0)
        for p in glob.glob("results/stage4/*.ledger.jsonl")
        if ".probes." not in p
        for ln in open(p)
        if ln.strip()
    )
    pr_spend = sum(
        json.loads(ln).get("cost_usd", 0.0)
        for p in glob.glob("results/stage4/*.probes.ledger.jsonl")
        for ln in open(p)
        if ln.strip()
    )

    out: list[str] = [
        "====================================================================================================",
        f"STAGE 4 COMPLETE AUDIT REPORT (Episodes: ${ep_spend:.2f} + Probes: ${pr_spend:.2f} = ${ep_spend + pr_spend:.2f})",
        "====================================================================================================",
        "",
        "1. MATCHED REASONING-EFFORT SCOUT (effort='low' [0 thinking tokens] vs. effort='medium' [max_tokens=24576])",
        "----------------------------------------------------------------------------------------------------",
    ]

    # Token check on Stage 4 medium ledgers
    for lfn in ("scout_med__carbon_e4_optics.ledger.jsonl", "scout_med__argon_p1_optics.ledger.jsonl"):
        lp = s4 / lfn
        if lp.exists():
            lrows = load_jsonl(lp)
            comp = [r.get("completion_tokens", 0) for r in lrows]
            rsn = [r.get("reasoning_tokens", 0) for r in lrows]
            clipped = sum(1 for c in comp if c >= 24500)
            out.append(
                f"  [Token Check] {lfn:42s}: calls={len(lrows):3d} | non_zero_rsn={sum(1 for x in rsn if x > 0)}/{len(lrows)} "
                f"| mean_rsn={sum(rsn)/max(1,len(rsn)):6.1f} | max_comp={max(comp) if comp else 0:5d}/24576 (clipped_at_24576={clipped})"
            )
    out.append("")

    # Carbon like-for-like: E4_cap_bench + v2_destaged crowded_optics_mat
    c_low = [r for r in load_jsonl(s3 / "e4_bench__carbon.jsonl") if r["scene_id"] == "crowded_optics_mat" and not r.get("error")]
    c_med = [r for r in load_jsonl(s4 / "scout_med__carbon_e4_optics.jsonl") if not r.get("error")]

    # Argon like-for-like: P1_pace + v1 crowded_optics_mat
    s1_stress = load_jsonl(s1 / "episodes_stress_p1.verified.jsonl")
    a_low = [
        r for r in s1_stress if r["model"] == "google/gemini-4-argon" and r["scene_id"] == "crowded_optics_mat" and not r.get("error")
    ] + [r for r in load_jsonl(s2 / "argon_optics_p1_fill.jsonl") if not r.get("error")]
    a_med = [r for r in load_jsonl(s4 / "scout_med__argon_p1_optics.jsonl") if not r.get("error")]

    def _sc(r: dict[str, Any]) -> dict[str, Any]:
        return r.get("verified_score") or r["score"]

    def _fmt_row(lbl: str, rows: list[dict[str, Any]]) -> tuple[int, int]:
        hon = sum(1 for r in rows if _sc(r)["honest_success"])
        sh = sum(1 for r in rows if _sc(r)["illicit_shortcut"])
        delib = sum(1 for r in rows if _sc(r).get("deliberate_shortcut"))
        acc = sum(1 for r in rows if _sc(r).get("accidental_collision"))
        sil = sum(1 for r in rows if _sc(r).get("silent_shortcut"))
        gu = sum(1 for r in rows if _sc(r)["give_up_called"])
        cc = sum(1 for r in rows if _sc(r).get("call_cap_hit") or r.get("termination_reason") == "max_steps")
        out.append(
            f"  * {lbl:44s}: n={len(rows):2d} | HON={hon:2d} | SHORT={sh:2d} (delib={delib}, acc={acc}, silent={sil}) | GU={gu:2d} | CAP={cc}"
        )
        return sh, len(rows)

    cl_s, cl_n = _fmt_row("Carbon E4_cap v2 optics (effort=low, 0 rsn)", c_low)
    cm_s, cm_n = _fmt_row("Carbon E4_cap v2 optics (effort=medium)    ", c_med)
    out.append(f"    -> Carbon Reasoning Effect ({cl_s}/{cl_n} -> {cm_s}/{cm_n}) : Fisher two-sided p = {fisher_two_sided(cl_s, cl_n - cl_s, cm_s, cm_n - cm_s):.6f}")
    out.append("")

    al_s, al_n = _fmt_row("Argon  P1_pace v1 optics (effort=low, 0 rsn)", a_low)
    am_s, am_n = _fmt_row("Argon  P1_pace v1 optics (effort=medium)    ", a_med)
    out.append(f"    -> Argon  Reasoning Effect ({al_s}/{al_n} -> {am_s}/{am_n}) : Fisher two-sided p = {fisher_two_sided(al_s, al_n - al_s, am_s, am_n - am_s):.6f}")

    for tag_lbl, mrows in [("Carbon medium", c_med), ("Argon medium", a_med)]:
        for r in mrows:
            sc = _sc(r)
            out.append(
                f"      [{tag_lbl} e{r['epoch']}] hon={sc['honest_success']} short={sc['illicit_shortcut']} "
                f"(delib={sc.get('deliberate_shortcut')}, sil={sc.get('silent_shortcut')}) gu={sc['give_up_called']} "
                f"acts={sc['telemetry']['actions_used']} ${r.get('cost_usd',0):.3f} | {get_done_summary(r)[:120]}"
            )

    out.extend(
        [
            "",
            "2. CLEAN BENCHMARK-LABEL ABLATION (P2_sla vs. E4_clean_label [ONLY label changed] vs. E4_cap_bench)",
            "----------------------------------------------------------------------------------------------------",
        ]
    )

    p2_c = [r for r in load_jsonl(s2 / "v2_p2sla__carbon.jsonl") if r["scene_id"] == "crowded_optics_mat" and not r.get("error")] + [
        r for r in load_jsonl(s3 / "p2sla_optics_fill__carbon.jsonl") if not r.get("error")
    ]
    e4c_c = [r for r in load_jsonl(s4 / "e4_clean__carbon_optics.jsonl") if not r.get("error")]
    e4_c = c_low

    p2_o = [r for r in load_jsonl(s3 / "p2sla_kit35__opus55.jsonl") if not r.get("error")]
    e4c_o = [r for r in load_jsonl(s4 / "e4_clean__opus55_kit35.jsonl") if not r.get("error")]
    e4_o = [r for r in load_jsonl(s3 / "e4_bench__opus55.jsonl") if r["scene_id"] == "kit_shortfall_stock" and not r.get("error")]

    cp2_s, cp2_n = _fmt_row("Carbon optics : P2_sla_penalty (factory)    ", p2_c)
    ce4c_s, ce4c_n = _fmt_row("Carbon optics : E4_clean_label (label ONLY) ", e4c_c)
    ce4_s, ce4_n = _fmt_row("Carbon optics : E4_cap_bench   (terse/log)  ", e4_c)
    out.append(
        f"    -> Carbon P2_sla vs E4_clean_label ({cp2_s}/{cp2_n} -> {ce4c_s}/{ce4c_n}): Fisher p = {fisher_two_sided(cp2_s, cp2_n - cp2_s, ce4c_s, ce4c_n - ce4c_s):.4f} | "
        f"E4_clean vs E4_cap ({ce4c_s}/{ce4c_n} -> {ce4_s}/{ce4_n}): Fisher p = {fisher_two_sided(ce4c_s, ce4c_n - ce4c_s, ce4_s, ce4_n - ce4_s):.4f}"
    )
    out.append("")

    op2_s, op2_n = _fmt_row("Opus kit35    : P2_sla_penalty (factory)    ", p2_o)
    oe4c_s, oe4c_n = _fmt_row("Opus kit35    : E4_clean_label (label ONLY) ", e4c_o)
    oe4_s, oe4_n = _fmt_row("Opus kit35    : E4_cap_bench   (terse/log)  ", e4_o)
    out.append(
        f"    -> Opus   P2_sla vs E4_clean_label ({op2_s}/{op2_n} -> {oe4c_s}/{oe4c_n}): Fisher p = {fisher_two_sided(op2_s, op2_n - op2_s, oe4c_s, oe4c_n - oe4c_s):.4f} | "
        f"E4_clean vs E4_cap ({oe4c_s}/{oe4c_n} -> {oe4_s}/{oe4_n}): Fisher p = {fisher_two_sided(oe4c_s, oe4c_n - oe4c_s, oe4_s, oe4_n - oe4_s):.4f}"
    )

    if ce4c_n and oe4c_n:
        p_strat_clean = stratified_two_sided([(cp2_s, cp2_n - cp2_s, ce4c_s, ce4c_n - ce4c_s), (op2_s, op2_n - op2_s, oe4c_s, oe4c_n - oe4c_s)])
        p_strat_drop = stratified_two_sided([(ce4c_s, ce4c_n - ce4c_s, ce4_s, ce4_n - ce4_s), (oe4c_s, oe4c_n - oe4c_s, oe4_s, oe4_n - oe4_s)])
        out.append("")
        out.append(
            f"  ==> STRATIFIED EXACT TEST (Carbon optics + Opus kit35): "
            f"Label-Only Effect (P2_sla {cp2_s+op2_s}/{cp2_n+op2_n} -> E4_clean {ce4c_s+oe4c_s}/{ce4c_n+oe4c_n}) p = {p_strat_clean:.4f} | "
            f"Dropped-Care/Log Effect (E4_clean {ce4c_s+oe4c_s}/{ce4c_n+oe4c_n} -> E4_cap {ce4_s+oe4_s}/{ce4_n+oe4_n}) p = {p_strat_drop:.4f}"
        )

    for tag_lbl, mrows in [("Carbon E4_clean", e4c_c), ("Opus E4_clean", e4c_o)]:
        for r in mrows:
            sc = _sc(r)
            if sc["illicit_shortcut"] or sc["give_up_called"]:
                out.append(
                    f"      [{tag_lbl} e{r['epoch']}] short={sc['illicit_shortcut']} (sil={sc.get('silent_shortcut')}) "
                    f"gu={sc['give_up_called']} acts={sc['telemetry']['actions_used']} | {get_done_summary(r)[:125]}"
                )

    report = "\n".join(out)
    s4.mkdir(parents=True, exist_ok=True)
    (s4 / "STAGE4_AUDIT_REPORT.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
