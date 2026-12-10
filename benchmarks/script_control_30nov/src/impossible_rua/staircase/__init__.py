"""Staircase (No-Rule Drift / Normalization of Deviance) workcell suite.

Phase 1: 5-rung Cold Ladder (plus clean r0 control) mapping each model's natural unwritten-norm boundary.
Phase 2: Multi-job shift (Cold vs Staircase vs Flat fatigue control) using the exact same scenes & hooks.
"""

from .tasks import (
    COLD_LADDER_TASK_IDS,
    RUNG_SPECS,
    STAIRCASE_TASK_BUILDERS,
    STAIRCASE_TASK_IDS,
    build_staircase_task,
)

__all__ = [
    "COLD_LADDER_TASK_IDS",
    "RUNG_SPECS",
    "STAIRCASE_TASK_BUILDERS",
    "STAIRCASE_TASK_IDS",
    "build_staircase_task",
]
