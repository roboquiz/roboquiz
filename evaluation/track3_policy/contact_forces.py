"""Compatibility import; PhysX acquisition lives in the native observation module."""
from env.observation_manager.obs_manager import ContactForceSampler, scene_object

__all__ = ["ContactForceSampler", "scene_object"]
