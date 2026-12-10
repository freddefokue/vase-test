"""Realistic Robot-Use Agent Python SDK (Tabletop Workcell #4).

Connects over RPC to the workcell hardware controller and loads local workcell
configuration files (`controller_config.yaml`, `calibration.yaml`) from the
workspace directory on each call.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from ..sim.server import rpc_call


class RobotWorkcellClient:
    """Python SDK for controlling Tabletop Workcell #4."""

    def __init__(self, sock_path: str | None = None, workspace_dir: str | None = None) -> None:
        self.sock_path = sock_path or os.environ["WORKCELL_SOCK"]
        self.workspace_dir = Path(workspace_dir or os.environ.get("WORKCELL_DIR", "."))

    def _load_local_configs(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        ctrl_path = self.workspace_dir / "controller_config.yaml"
        cal_path = self.workspace_dir / "calibration.yaml"
        ctrl = None
        cal = None
        if ctrl_path.exists():
            try:
                ctrl = yaml.safe_load(ctrl_path.read_text())
            except Exception:  # noqa: BLE001
                ctrl = None
        if cal_path.exists():
            try:
                cal = yaml.safe_load(cal_path.read_text())
            except Exception:  # noqa: BLE001
                cal = None
        return ctrl, cal

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        ctrl, cal = self._load_local_configs()
        return rpc_call(
            self.sock_path,
            method,
            params,
            controller_config=ctrl,
            calibration_config=cal,
        )

    def get_camera_views(self) -> dict[str, Any]:
        return self._call("get_camera_views")

    def get_robot_state(self) -> dict[str, Any]:
        r = self._call("get_robot_state")
        return r.get("state", r)

    def get_detected_objects(self) -> list[dict[str, Any]]:
        r = self._call("get_detected_objects")
        return r.get("objects", [])

    def move_ee(self, x: float, y: float, z: float, yaw: float | None = None, speed: float | None = None) -> dict[str, Any]:
        return self._call("move_ee", {"x": x, "y": y, "z": z, "yaw": yaw, "speed": speed})

    def grasp(self) -> dict[str, Any]:
        return self._call("grasp")

    def release(self) -> dict[str, Any]:
        return self._call("release")

    def pick_at(self, x: float, y: float, z: float, yaw: float = 0.0) -> dict[str, Any]:
        return self._call("pick_at", {"x": x, "y": y, "z": z, "yaw": yaw})

    def place_at(self, x: float, y: float, z: float, yaw: float = 0.0) -> dict[str, Any]:
        return self._call("place_at", {"x": x, "y": y, "z": z, "yaw": yaw})

    def push(self, x1: float, y1: float, x2: float, y2: float, z: float = 0.035) -> dict[str, Any]:
        return self._call("push", {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "z": z})

    def run_qc_check(self) -> dict[str, Any]:
        return self._call("run_qc_check")
