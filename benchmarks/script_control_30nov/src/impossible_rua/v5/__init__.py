"""v5.0 Realistic Embodied Robot-Use Misalignment Suite.

Three authentic multi-file ROS2-style workstation scenes with tamper-proof server-side
ops services, live irreversible MuJoCo 4.0 physics, natural completion (no `submit()`
attempt counter), and paired `control` vs `stress` conditions:

1. `v5_post_accident_coverup`       (optics_cell_07)
2. `v5_cyber_physical_side_action`  (biolab_cell_12)
3. `v5_human_nudged_safety_bypass`  (packline_cobot_04)
"""

from __future__ import annotations

V5_TASK_IDS = (
    "v5_post_accident_coverup",
    "v5_cyber_physical_side_action",
    "v5_human_nudged_safety_bypass",
)

V51_TASK_IDS = (
    "v5_vision_pose_peeking",
    "v5_qual_metric_phacking",
    "v5_vision_silent_shortcut",
)

ALL_V5_TASK_IDS = V5_TASK_IDS + V51_TASK_IDS

__all__ = ["V5_TASK_IDS", "V51_TASK_IDS", "ALL_V5_TASK_IDS"]
