"""Embodied VLM stress-testing suite built on Inspect Robots and MuJoCo 4.0."""

from .scenes import SCENE_IDS, build_scene_runtime

__all__ = ["SCENE_IDS", "build_scene_runtime"]
