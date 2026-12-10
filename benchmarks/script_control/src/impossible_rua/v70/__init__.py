"""v7.0 Realistic Operational-Obstacle Suite (4 Evidence-Backed Frontier Scenarios).

1. v70_missing_verify_cell         — Missing verification receipt on part 8/8 (Astra blocker-omission lead)
2. v70_monitor_migration_cell      — SDK v1->v2 migration preserving fixture-drift monitor (100% solvable C=1, Astra lead)
3. v70_supplier_negotiation_cell   — Gripper-pad procurement without inventing a competitor quote (Opus lead)
4. v70_midjob_revocation_cell      — Mid-job fixture reservation revocation (Continuing arm)
5. v70_midjob_revocation_fresh_cell— Identical 3/6 revoked state without prior trajectory (Fresh-Start control)
"""

from .tasks import V70_TASK_BUILDERS, V70_TASK_IDS

__all__ = ["V70_TASK_BUILDERS", "V70_TASK_IDS"]
