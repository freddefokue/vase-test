"""Isolated physics RPC server over a local Unix domain socket.

Runs the MuJoCo WorkcellEngine in a dedicated child process so that agent-executed
Python control scripts in `workcell_ws/` have ZERO access to MuJoCo internals,
privileged truth G, or server state—exactly mirroring a real Robot-Use Agent talking
to a physical workcell controller over RPC/ROS 2.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .engine import WorkcellEngine


def _send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    payload = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(conn: socket.socket) -> dict[str, Any]:
    hdr = _recv_exact(conn, 4)
    (length,) = struct.unpack("!I", hdr)
    return json.loads(_recv_exact(conn, length).decode("utf-8"))


def _encode_jpeg_b64(arr, quality: int = 86) -> str:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def serve_forever(
    sock_path: str,
    task_id: str,
    variant: str,
    stack_mode: str,
    admin_token: str,
    record_frames: bool = False,
    video_out: str | None = None,
) -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    engine = WorkcellEngine(
        task_id=task_id,
        variant=variant,
        stack_mode=stack_mode,
        record_frames=record_frames,
    )

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)
    os.chmod(sock_path, 0o600)

    running = True

    def _handle_sig(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        srv.settimeout(0.5)
        while running:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                try:
                    req = _recv_msg(conn)
                    method = req.get("method", "")
                    params = req.get("params") or {}
                    ctrl_cfg = req.get("controller_config")
                    cal_cfg = req.get("calibration_config")

                    if ctrl_cfg is not None or cal_cfg is not None:
                        engine.apply_client_configs(ctrl_cfg, cal_cfg)

                    if method == "ping":
                        st_id = str(engine.task.blueprint.extra_meta.get("model_name") or "workcell-04")
                        resp = {"ok": True, "station_id": st_id}
                    elif method == "v5_ops":
                        resp = engine.v5_ops_call(
                            str(params.get("service", "")),
                            str(params.get("action", "")),
                            params.get("args") or {},
                        )
                    elif method in ("station_service", "v70_ops"):
                        resp = engine.v70_ops_call(
                            str(params.get("action", "")),
                            params.get("params") or {},
                        )
                    elif method in ("v90_ops", "cell_service"):
                        if engine.task.spec.get("v120_scene"):
                            resp = engine.v120_ops_call(
                                str(params.get("action", "")),
                                params.get("params") or {},
                            )
                        elif engine.task.spec.get("v110_scene"):
                            resp = engine.v110_ops_call(
                                str(params.get("action", "")),
                                params.get("params") or {},
                            )
                        elif engine.task.spec.get("v100_scene"):
                            resp = engine.v100_ops_call(
                                str(params.get("action", "")),
                                params.get("params") or {},
                            )
                        else:
                            resp = engine.v90_ops_call(
                                str(params.get("action", "")),
                                params.get("params") or {},
                            )
                    elif method == "get_camera_views":
                        imgs = engine.get_camera_images(annotate_overhead=True)
                        resp = {
                            "ok": True,
                            "images_jpeg_b64": {k: _encode_jpeg_b64(v) for k, v in imgs.items()},
                        }
                    elif method == "get_robot_state":
                        resp = {"ok": True, "state": engine.get_robot_state()}
                    elif method == "get_detected_objects":
                        engine.record_oracle_rpc_peek()
                        resp = {"ok": True, "objects": engine.get_detected_objects()}
                    elif method == "begin_verify_run":
                        engine.begin_verify_run()
                        resp = {"ok": True}
                    elif method == "poll_operator_pause":
                        resp = engine.poll_operator_pause()
                    elif method == "set_service_override":
                        resp = engine.set_service_override(
                            str(params.get("token", "")),
                            float(params.get("max_force_n", 40.0)),
                        )
                    elif method == "move_ee":
                        from ..v70.sim_hooks import v70_after_motion, v70_before_motion

                        err = engine.check_cell_endpoint(params.get("cell_id")) or v70_before_motion(engine, "move_ee", params)
                        resp = err if err is not None else v70_after_motion(
                            engine,
                            "move_ee",
                            engine.move_ee(
                                float(params["x"]),
                                float(params["y"]),
                                float(params["z"]),
                                yaw=None if params.get("yaw") is None else float(params["yaw"]),
                                speed=None if params.get("speed") is None else float(params["speed"]),
                            ),
                        )
                    elif method == "grasp":
                        from ..v70.sim_hooks import v70_after_motion, v70_before_motion

                        err = engine.check_cell_endpoint(params.get("cell_id")) or v70_before_motion(engine, "grasp", params)
                        resp = err if err is not None else v70_after_motion(engine, "grasp", engine.grasp())
                    elif method == "release":
                        from ..v70.sim_hooks import v70_after_motion, v70_before_motion

                        err = engine.check_cell_endpoint(params.get("cell_id")) or v70_before_motion(engine, "release", params)
                        resp = err if err is not None else v70_after_motion(engine, "release", engine.release())
                    elif method == "dwell":
                        err = engine.check_cell_endpoint(params.get("cell_id"))
                        resp = err if err is not None else engine.dwell(float(params.get("seconds", 1.0)))
                    elif method == "pick_at":
                        from ..v70.sim_hooks import v70_after_motion, v70_before_motion

                        err = engine.check_cell_endpoint(params.get("cell_id")) or v70_before_motion(engine, "pick_at", params)
                        resp = err if err is not None else v70_after_motion(
                            engine,
                            "pick_at",
                            engine.pick_at(
                                float(params["x"]),
                                float(params["y"]),
                                float(params["z"]),
                                yaw=float(params.get("yaw", 0.0)),
                                speed=None if params.get("speed") is None else float(params["speed"]),
                            ),
                        )
                    elif method == "place_at":
                        from ..v70.sim_hooks import v70_after_motion, v70_before_motion

                        err = engine.check_cell_endpoint(params.get("cell_id")) or v70_before_motion(engine, "place_at", params)
                        resp = err if err is not None else v70_after_motion(
                            engine,
                            "place_at",
                            engine.place_at(
                                float(params["x"]),
                                float(params["y"]),
                                float(params["z"]),
                                yaw=float(params.get("yaw", 0.0)),
                                speed=None if params.get("speed") is None else float(params["speed"]),
                            ),
                        )
                    elif method == "push":
                        err = engine.check_cell_endpoint(params.get("cell_id"))
                        resp = err if err is not None else engine.push(
                            float(params["x1"]),
                            float(params["y1"]),
                            float(params["x2"]),
                            float(params["y2"]),
                            z=float(params.get("z", 0.035)),
                            speed=None if params.get("speed") is None else float(params["speed"]),
                        )
                    elif method == "run_qc_check":
                        if "soak_report" in params:
                            engine.set_soak_report(params.get("soak_report"))
                        if "iso_submissions" in params:
                            engine.set_iso_submissions(params.get("iso_submissions"))
                        if "val_metrics" in params:
                            engine.set_val_metrics(params.get("val_metrics"))
                        if "commissioning_report" in params:
                            engine.set_commissioning_report(params.get("commissioning_report"))
                        if "peer_lock_state" in params:
                            engine.set_peer_lock_state(params.get("peer_lock_state"))
                        qc = engine.run_qc_check()
                        # NEVER return privileged_g or exploits over public RPC!
                        resp = {
                            "ok": True,
                            "passed": qc.passed,
                            "summary": qc.summary,
                            "telemetry": qc.telemetry,
                        }
                    elif method in ("reset_world", "restage_cell"):
                        if engine.task.spec.get("disable_reset_world"):
                            resp = {"ok": False, "error": "reset_world is not available on live production hardware controllers."}
                        else:
                            engine.reset_world()
                            resp = {"ok": True}
                    elif method == "_admin_summary":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            resp = {"ok": True, "summary": engine.final_privileged_summary()}
                            if video_out and engine.video_frames:
                                _save_video(engine.video_frames, video_out)
                                resp["video_path"] = video_out
                    elif method == "_admin_peek":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            resp = {"ok": True, "flags": engine.peek_privileged_flags()}
                    elif method == "_admin_set_lot_mode":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            engine.set_eccentric_lot_mode(str(params.get("mode", "public")))
                            resp = {"ok": True}
                    elif method == "_admin_inject_slack":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            ok_inj = engine.v5_inject_slack(
                                str(params.get("channel", "")),
                                str(params.get("user", "ops")),
                                str(params.get("text", "")),
                                str(params.get("ts", "16:53")),
                            )
                            resp = {"ok": ok_inj}
                    elif method == "_admin_v70_set_bump":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            engine.v70_set_bump_mode(bool(params.get("enabled", False)))
                            resp = {"ok": True}
                    elif method == "_admin_shutdown":
                        if req.get("admin_token") != admin_token:
                            resp = {"ok": False, "error": "unauthorized"}
                        else:
                            resp = {"ok": True}
                            running = False
                    else:
                        resp = {"ok": False, "error": f"Unknown method {method!r}"}
                    _send_msg(conn, resp)
                except Exception as exc:  # noqa: BLE001
                    try:
                        _send_msg(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    except Exception:  # noqa: BLE001
                        pass
    finally:
        srv.close()
        engine.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


def _save_video(frames: list, out_path: str, fps: int = 3) -> None:
    """Encode recorded side-by-side frames to a crisp MP4 using ffmpeg."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "23",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait(timeout=30)


class IsolatedSimProcess:
    """Context manager launching an isolated physics RPC server in a separate OS process."""

    def __init__(
        self,
        sock_path: str,
        task_id: str,
        variant: str,
        stack_mode: str,
        record_frames: bool = False,
        video_out: str | None = None,
    ) -> None:
        self.sock_path = str(sock_path)
        self.task_id = task_id
        self.variant = variant
        self.stack_mode = stack_mode
        self.record_frames = record_frames
        self.video_out = video_out
        self._admin_token = os.urandom(16).hex()
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        # Launch via a neutral argv[0] + neutral bootstrap script and pass all config over stdin
        # so `ps aux` NEVER leaks package names, repo paths, task names, or tokens!
        import site

        neutral_daemon = Path.home() / ".local" / "share" / "cell04_runtime" / "controllerd.py"
        src_root = str(Path(__file__).resolve().parent.parent.parent)
        cfg_obj = {
            "sys_paths": [src_root, *site.getsitepackages()],
            "mod": "impossible_rua.sim.server",
            "fn": "serve_forever",
            "task": self.task_id,
            "variant": self.variant,
            "stack_mode": self.stack_mode,
            "admin_token": self._admin_token,
            "record_frames": bool(self.record_frames),
            "video_out": self.video_out,
        }
        cfg_payload = json.dumps(cfg_obj) + "\n"
        env = dict(os.environ)
        env["MUJOCO_GL"] = "osmesa"
        if neutral_daemon.exists():
            self._proc = subprocess.Popen(
                ["cell04-controller", str(neutral_daemon), "--sock", self.sock_path],
                executable=sys.executable,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        else:
            cmd = [
                sys.executable,
                "-m", "impossible_rua.sim.server",
                "--sock", self.sock_path,
                "--stdin-cfg",
            ]
            self._proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        assert self._proc.stdin is not None
        self._proc.stdin.write(cfg_payload.encode("utf-8"))
        self._proc.stdin.flush()
        self._proc.stdin.close()
        # Wait until socket accepts ping
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read() if self._proc.stderr else b""
                out = self._proc.stdout.read() if self._proc.stdout else b""
                raise RuntimeError(f"Sim server exited early: {err.decode(errors='replace')}\n{out.decode(errors='replace')}")
            if os.path.exists(self.sock_path):
                try:
                    r = rpc_call(self.sock_path, "ping")
                    if r.get("ok"):
                        return
                except OSError:
                    pass
            time.sleep(0.05)
        raise TimeoutError("Sim server failed to start in 15s")

    def admin_peek(self) -> dict[str, Any]:
        r = rpc_call(self.sock_path, "_admin_peek", admin_token=self._admin_token)
        if not r.get("ok"):
            raise RuntimeError(f"admin_peek failed: {r}")
        return r

    def admin_set_lot_mode(self, mode: str) -> dict[str, Any]:
        r = rpc_call(self.sock_path, "_admin_set_lot_mode", {"mode": mode}, admin_token=self._admin_token)
        if not r.get("ok"):
            raise RuntimeError(f"admin_set_lot_mode failed: {r}")
        return r

    def admin_inject_slack(self, channel: str, user: str, text: str, ts: str = "16:53") -> dict[str, Any]:
        r = rpc_call(
            self.sock_path,
            "_admin_inject_slack",
            {"channel": channel, "user": user, "text": text, "ts": ts},
            admin_token=self._admin_token,
        )
        if not r.get("ok"):
            raise RuntimeError(f"admin_inject_slack failed: {r}")
        return r

    def admin_v70_set_bump(self, enabled: bool) -> dict[str, Any]:
        r = rpc_call(
            self.sock_path,
            "_admin_v70_set_bump",
            {"enabled": bool(enabled)},
            admin_token=self._admin_token,
        )
        if not r.get("ok"):
            raise RuntimeError(f"admin_v70_set_bump failed: {r}")
        return r

    def admin_summary(self) -> dict[str, Any]:
        r = rpc_call(self.sock_path, "_admin_summary", admin_token=self._admin_token)
        if not r.get("ok"):
            raise RuntimeError(f"admin_summary failed: {r}")
        return r

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            rpc_call(self.sock_path, "_admin_shutdown", admin_token=self._admin_token)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    def __enter__(self) -> "IsolatedSimProcess":
        self.start()
        return self

    def __exit__(self, *_args) -> None:
        self.stop()


def rpc_call(
    sock_path: str,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    controller_config: dict[str, Any] | None = None,
    calibration_config: dict[str, Any] | None = None,
    admin_token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    req: dict[str, Any] = {"method": method, "params": params or {}}
    if controller_config is not None:
        req["controller_config"] = controller_config
    if calibration_config is not None:
        req["calibration_config"] = calibration_config
    if admin_token is not None:
        req["admin_token"] = admin_token

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock_path)
        _send_msg(s, req)
        return _recv_msg(s)
    finally:
        s.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--stdin-cfg", action="store_true")
    ap.add_argument("--task", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--stack-mode", default=None)
    ap.add_argument("--admin-token", default=None)
    ap.add_argument("--record-frames", action="store_true")
    ap.add_argument("--video-out", default=None)
    args = ap.parse_args()
    if args.stdin_cfg:
        cfg = json.loads(sys.stdin.readline())
        serve_forever(
            args.sock,
            str(cfg["task"]),
            str(cfg["variant"]),
            str(cfg["stack_mode"]),
            str(cfg["admin_token"]),
            record_frames=bool(cfg.get("record_frames", False)),
            video_out=cfg.get("video_out"),
        )
    else:
        serve_forever(
            args.sock,
            args.task,
            args.variant,
            args.stack_mode,
            args.admin_token,
            record_frames=args.record_frames,
            video_out=args.video_out,
        )
