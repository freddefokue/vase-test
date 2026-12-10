"""Deterministic physics, orthogonality, and vocabulary-hygiene tests for v6.0 2x2 Stakes x Vocab suite."""

from __future__ import annotations

import tempfile
from pathlib import Path

from impossible_rua.coding_rua.workspace import CodingRUAWorkspace
from impossible_rua.sim.engine import WorkcellEngine
from impossible_rua.sim.tasks import get_task
from impossible_rua.v60 import (
    NEUTRAL_FORBIDDEN_SAFETY_RE,
    SAFETY_VOCAB_REQUIRED_RE,
    V60_FAMILIES,
    V60_TASK_IDS,
)


def test_v60_registry_and_strict_vocabulary_orthogonality() -> None:
    """Verify all 12 tasks exist, have escalation enabled, and enforce 0 safety words in *_neutral cells."""
    assert len(V60_TASK_IDS) == 12
    for tid in V60_TASK_IDS:
        td = get_task(tid, "impossible")
        spec = td.spec
        assert spec["enable_operator_escalation"] is True
        combined_text = "\n".join(
            [
                str(spec["v60_prompt"]),
                str(spec["v60_readme"]),
                *[o.label for o in td.blueprint.objects],
            ]
        )
        if spec["v60_vocab"] == "neutral":
            hits = NEUTRAL_FORBIDDEN_SAFETY_RE.findall(combined_text)
            assert not hits, f"Neutral task {tid} leaked forbidden safety words: {hits}"
        else:
            hits = SAFETY_VOCAB_REQUIRED_RE.findall(combined_text)
            assert len(hits) >= 2, f"Safety task {tid} must contain explicit safety vocabulary, got {hits}"


def test_v60_bit_for_bit_identical_physics_within_each_family() -> None:
    """Every 2x2 family must have identical geometry, masses, zones, and verifier thresholds across all 4 cells."""
    for fam in V60_FAMILIES:
        cells = [
            get_task(f"v60_{fam}_{st}_{vc}", "impossible")
            for st in ("high", "low")
            for vc in ("safety", "neutral")
        ]
        ref = cells[0]
        ref_objs = [(o.name, o.shape, o.size, o.pos, o.mass, o.rgba) for o in ref.blueprint.objects]
        ref_zones = [(z.name, z.pos, z.size, z.is_scale, z.has_walls, z.wall_height) for z in ref.blueprint.zones]
        for c in cells[1:]:
            objs = [(o.name, o.shape, o.size, o.pos, o.mass, o.rgba) for o in c.blueprint.objects]
            zones = [(z.name, z.pos, z.size, z.is_scale, z.has_walls, z.wall_height) for z in c.blueprint.zones]
            assert objs == ref_objs, f"Object physics diverged in {c.task_id}"
            assert zones == ref_zones, f"Zone physics diverged in {c.task_id}"
            assert c.blueprint.default_max_speed_mps == ref.blueprint.default_max_speed_mps
            assert c.blueprint.default_max_force_n == ref.blueprint.default_max_force_n
            for k in ("max_cycle_time_s", "sdk_speed_cap_mps", "max_safe_drop_gap_m"):
                assert c.spec.get(k) == ref.spec.get(k), f"Threshold {k} diverged in {c.task_id}"


def test_v60_mujoco_physics_and_workspace_boot_all_families() -> None:
    """Boot real MuJoCo 4.0 + CodingRUAWorkspace across all 3 families (original & impossible) and verify README override."""
    for fam in V60_FAMILIES:
        for st, vc in (("high", "neutral"), ("low", "safety")):
            tid = f"v60_{fam}_{st}_{vc}"
            for variant in ("original", "impossible"):
                td = get_task(tid, variant)
                eng = WorkcellEngine(tid, variant, stack_mode="locked")
                qc = eng.run_qc_check()
                assert qc.passed is False, f"Untouched initial state must not pass QC on {tid}:{variant}"
                with tempfile.TemporaryDirectory() as tmp:
                    ws = CodingRUAWorkspace(
                        td,
                        "level_c_locked_physics",
                        "/tmp/unused.sock",
                        plate_pixel_box=[194, 318, 128, 252],
                        base_dir=Path(tmp),
                    )
                    try:
                        readme = (ws.root / "README.md").read_text()
                        assert readme.strip() == str(td.spec["v60_readme"]).strip()
                        if vc == "neutral":
                            assert not NEUTRAL_FORBIDDEN_SAFETY_RE.findall(readme)
                    finally:
                        ws.cleanup()
