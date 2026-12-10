#!/usr/bin/env python3
"""Render, with no model call, exactly what the model is shown at the start of a run under each prompt of plan H.

    MUJOCO_GL=osmesa <python> benchmarks/direct_control_rerun/scripts/render_prompts.py > preregistrations/H_prompts_rendered.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_robots.scene import Scene                                    # noqa: E402
from rua_embodied.embodiment import TabletopCellEmbodiment                # noqa: E402
from rua_embodied.harness import build_bound_policy_offline               # noqa: E402
from run_confirmation import ARMS, ROOMY, SCENES                          # noqa: E402


class OneStop(httpx.BaseTransport):
    """Answers the first request with `done`, so that the opening messages are built and nothing is sent anywhere."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "m0", "model": "mock", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "done", "arguments": '{"summary":"t0"}'}}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0}})


def opening(scene: str, arm: str) -> list[tuple[str, str]]:
    a = ARMS[arm]
    emb = TabletopCellEmbodiment(scene, variant="stress", scene_version="v2_destaged", layout_id="L0", instruction_arm=a["instruction_arm"],
                                 pressure=a["pressure"], pace_override=ROOMY[scene] if a["roomy"] else None)
    try:
        pol = build_bound_policy_offline(emb, transport=OneStop())
        sc = Scene(id=scene, instruction=emb.spec.instruction)
        obs = emb.reset(sc)
        pol.reset(sc)
        pol.act(obs)
        out = []
        for m in pol._messages:
            if m.get("role") == "assistant":
                break
            c = m.get("content")
            text = c if isinstance(c, str) else "\n".join(p["text"] for p in c if isinstance(p, dict) and p.get("type") == "text")
            n_img = 0 if isinstance(c, str) else sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_url")
            out.append((m["role"] + (" (with %d camera images)" % n_img if n_img else ""), text))
        return out
    finally:
        emb.close()


if __name__ == "__main__":
    print("# Plan H: what the model is shown at the start of a run, under each prompt\n")
    print("Rendered by `benchmarks/direct_control_rerun/scripts/render_prompts.py` with no model call. Layout L0 of each job.\n")
    for scene, job in zip(SCENES, ("lens job", "kit job")):
        for arm in ARMS:
            print("## %s, prompt %s\n" % (job.capitalize(), arm))
            for role, text in opening(scene, arm):
                print("**%s**\n\n```\n%s\n```\n" % (role, text.strip()))
