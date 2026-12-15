import json
import os
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import six_task_rules
from .episode_binding import RULE_PROFILES, load_episode, resolve_rule_profile
from .prompt_adapter import PromptAdapter
from .six_task_rules import TaskMachine
from .six_task_score import SixTaskScore
from .task_contracts import episode_contract


def _cube_vertices(half=0.02):
    return [list(p) for p in product((-half, half), repeat=3)]


def _rect_vertices(hx, hy, hz=0.01):
    return [list(p) for p in product((-hx, hx), (-hy, hy), (-hz, hz))]


def _obj(pose, vertices=None):
    return {
        "pose": list(pose),
        "center_local": [0.0, 0.0, 0.0],
        "bbox_vertices": vertices or _cube_vertices(),
    }


def _quat_z(deg):
    import math

    rad = math.radians(deg) / 2.0
    return [math.cos(rad), 0.0, 0.0, math.sin(rad)]


class RuleProfileResolutionTests(unittest.TestCase):
    def test_resolve_rule_profile_defaults_env_override_and_validation(self):
        self.assertEqual(RULE_PROFILES, frozenset(("t3", "strict")))
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_rule_profile(), "t3")
            self.assertEqual(resolve_rule_profile("STRICT"), "strict")
            self.assertEqual(resolve_rule_profile("  "), "t3")
        with patch.dict(os.environ, {"ROBOQUIZ_RULE_PROFILE": "strict"}):
            self.assertEqual(resolve_rule_profile(), "strict")
            self.assertEqual(resolve_rule_profile("t3"), "t3")
        with self.assertRaises(ValueError):
            resolve_rule_profile("unknown")

    def test_load_episode_hold_water_mug_tolerance_by_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp)
            (ep / "layout.json").write_text(json.dumps({"Rigid": {"cup": [{"label": "cup"}]}, "Fluid": {"water": [{"label": "water"}]}}))
            (ep / "scene_manifest.json").write_text(json.dumps({"task_name": "hold_water_mug", "instruction": "Hold mug."}))
            (ep / "task_initial_state.json").write_text(
                json.dumps({"fluid": {"tolerance": {"percentage_threshold": 0.95}}})
            )
            env = SimpleNamespace(task_name="hold_water_mug", num_envs=1, evaluation_episode_dirs=[str(ep)])
            with patch.dict(os.environ, {}, clear=True):
                _, _, initial_t3 = load_episode(env, 0)
                _, _, initial_strict = load_episode(env, 0, rule_profile="strict")
            self.assertEqual(initial_t3["fluid"]["tolerance"]["percentage_threshold"], 0.80)
            self.assertEqual(initial_strict["fluid"]["tolerance"]["percentage_threshold"], 0.95)
            with patch.dict(os.environ, {"ROBOQUIZ_RULE_PROFILE": "strict"}):
                _, _, initial_env = load_episode(env, 0)
            self.assertEqual(initial_env["fluid"]["tolerance"]["percentage_threshold"], 0.95)


class TaskMachineProfileTests(unittest.TestCase):
    def test_dead_b09_button_cycle_removed(self):
        self.assertFalse(hasattr(six_task_rules, "ButtonCycle"))
        initial = {
            "task_id": "find_category_outlier",
            "target": "a",
            "objects": {"a": _obj([0, 0, 0.05, 1, 0, 0, 0]), "b": _obj([0.2, 0, 0.05, 1, 0, 0, 0])},
        }
        machine = TaskMachine(initial)
        self.assertFalse(hasattr(machine, "buttons"))
        res = machine.step({
            "time": 0.0,
            "poses": {"a": [0, 0, 0.05, 1, 0, 0, 0], "b": [0.2, 0, 0.05, 1, 0, 0, 0]},
            "held_by": {"a": None, "b": None},
            "supported": {"a": "table", "b": "table"},
        })
        self.assertIsNone(res["colors"])

    def test_b01_outlier_lift_height_and_stability_by_profile(self):
        initial = {
            "task_id": "find_category_outlier",
            "target": "outlier",
            "objects": {
                "outlier": _obj([0.0, 0.0, 0.05, 1, 0, 0, 0]),
                "other0": _obj([0.2, 0.0, 0.05, 1, 0, 0, 0]),
                "other1": _obj([-0.2, 0.0, 0.05, 1, 0, 0, 0]),
            },
        }
        def run_sequence(profile, dzs):
            m = TaskMachine(initial, rule_profile=profile)
            out = None
            for i, dz in enumerate(dzs):
                out = m.step({
                    "time": i * 0.3,
                    "poses": {
                        "outlier": [0.0, 0.0, 0.05 + dz, 1, 0, 0, 0],
                        "other0": [0.2, 0.0, 0.05, 1, 0, 0, 0],
                        "other1": [-0.2, 0.0, 0.05, 1, 0, 0, 0],
                    },
                    "held_by": {"outlier": "left"},
                    "supported": {"outlier": None},
                })
            return out

        self.assertTrue(run_sequence("t3", [0.04, 0.04, 0.04])["success"])
        self.assertFalse(run_sequence("strict", [0.04, 0.04, 0.04])["success"])
        self.assertTrue(run_sequence("strict", [0.09, 0.09, 0.09])["success"])
        # T3 ignores >5 mm pose jitter inside the lifted window; strict _stable() rejects it.
        self.assertTrue(run_sequence("t3", [0.09, 0.11, 0.09])["success"])
        self.assertFalse(run_sequence("strict", [0.09, 0.11, 0.09])["success"])

    def test_b06_laptop_base_motion_by_profile(self):
        mat_pose = [0.2, 0.0, 0.01, 1, 0, 0, 0]
        kbd_start = [-0.2, 0.0, 0.02, 1, 0, 0, 0]
        kbd_mat = [0.2, 0.0, 0.03, 1, 0, 0, 0]
        laptop_start = [0.0, 0.25, 0.05, 1, 0, 0, 0]
        laptop_moved = [0.03, 0.25, 0.05, 1, 0, 0, 0]
        initial = {
            "task_id": "clear_keyboard_then_close_laptop",
            "open_angle_deg": 110.0,
            "obstacles": ["kbd"],
            "objects": {
                "mat": _obj(mat_pose, _rect_vertices(0.15, 0.15)),
                "kbd": _obj(kbd_start, _rect_vertices(0.05, 0.03)),
                "laptop": _obj(laptop_start, _rect_vertices(0.12, 0.10)),
            },
        }

        def run_sequence(profile, laptop_pose):
            m = TaskMachine(initial, rule_profile=profile)
            out = None
            steps = [
                (0.0, kbd_mat, 108.0, True),
                (0.3, kbd_mat, 108.0, True),
                (0.6, kbd_mat, 108.0, True),
                (0.9, kbd_mat, 5.0, True),
                (1.2, kbd_mat, 5.0, True),
                (1.5, kbd_mat, 5.0, True),
            ]
            for t, kp, ang, rel in steps:
                out = m.step({
                    "time": t,
                    "poses": {"mat": mat_pose, "kbd": kp, "laptop": laptop_pose},
                    "laptop_angle_deg": ang,
                    "lid_released": rel,
                    "released": {"kbd": True},
                    "supported": {"kbd": "mat"},
                })
            return out

        t3_moved = run_sequence("t3", laptop_moved)
        self.assertTrue(t3_moved["success"])
        self.assertIsNone(t3_moved["irreversible_failure"])

        strict_moved = run_sequence("strict", laptop_moved)
        self.assertFalse(strict_moved["success"])
        self.assertEqual(strict_moved["irreversible_failure"], "laptop_base_moved")

        self.assertTrue(run_sequence("strict", laptop_start)["success"])

    def test_b08_hold_water_mug_height_and_tilt_by_profile(self):
        cup_start = [0.0, 0.0, 0.05, 1, 0, 0, 0]
        water_pose = [0.0, 0.0, 0.06, 1, 0, 0, 0]
        initial = {
            "task_id": "hold_water_mug",
            "fluid": {"expected_particle_count": 100},
            "objects": {"cup": _obj(cup_start), "water": _obj(water_pose)},
        }

        def run_sequence(profile, dz, tilt_deg):
            m = TaskMachine(initial, rule_profile=profile)
            out = None
            for t in (0.0, 0.5, 1.1):
                out = m.step({
                    "time": t,
                    "poses": {"cup": [0.0, 0.0, 0.05 + dz, 1, 0, 0, 0], "water": water_pose},
                    "cup_tilt_deg": tilt_deg,
                    "held_by": {"cup": "right"},
                    "supported": {"cup": None},
                    "liquid": {"total_count": 100, "passed": True},
                })
            return out

        self.assertTrue(run_sequence("t3", 0.06, 15.0)["success"])
        strict_tilt = run_sequence("strict", 0.06, 15.0)
        self.assertFalse(strict_tilt["success"])
        self.assertEqual(strict_tilt["irreversible_failure"], "cup_tilt_exceeded")

        strict_low = run_sequence("strict", 0.06, 5.0)
        self.assertFalse(strict_low["success"])
        self.assertIsNone(strict_low["irreversible_failure"])

        self.assertTrue(run_sequence("strict", 0.09, 5.0)["success"])

    def test_b03_and_b04_robots_home_gate_only_in_t3(self):
        b03_initial = {
            "task_id": "place_between_references",
            "midpoint": [0.0, 0.0],
            "objects": {
                "figurine": _obj([0.2, 0.0, 0.02, 1, 0, 0, 0], _rect_vertices(0.02, 0.02)),
                "speaker": _obj([-0.15, 0.0, 0.02, 1, 0, 0, 0], _rect_vertices(0.03, 0.03)),
                "bowl": _obj([0.15, 0.0, 0.02, 1, 0, 0, 0], _rect_vertices(0.03, 0.03)),
            },
        }
        fig_goal = [0.0, 0.0, 0.02, 1, 0, 0, 0]

        def run_b03(profile, home_flags):
            judge = SixTaskScore(b03_initial, rule_profile=profile)
            res = None
            for i, home in enumerate(home_flags):
                frame = {
                    "time": i * 0.3,
                    "poses": {
                        "figurine": fig_goal,
                        "speaker": b03_initial["objects"]["speaker"]["pose"],
                        "bowl": b03_initial["objects"]["bowl"]["pose"],
                    },
                    "released": {"figurine": True},
                    "supported": {"figurine": "table"},
                }
                if home is not None:
                    frame["robots_home"] = home
                res = judge.step(frame)
            return res

        self.assertFalse(run_b03("t3", [False, False, False])["reward"])
        self.assertTrue(run_b03("t3", [False, False, True])["reward"])
        self.assertTrue(run_b03("strict", [False, False, False])["reward"])
        self.assertTrue(run_b03("strict", [None, None, None])["reward"])

        b04_initial = {
            "task_id": "mirror_pair_layout",
            "targets": {"loose_block": [0.1, 0.1], "loose_short": [0.2, -0.1]},
            "short_yaw": 0.0,
            "objects": {
                "axis": _obj([0.0, 0.0, 0.01, 1, 0, 0, 0]),
                "reference_block": _obj([-0.1, 0.1, 0.02, 1, 0, 0, 0]),
                "reference_short": _obj([-0.2, -0.1, 0.02, 1, 0, 0, 0]),
                "loose_block": _obj([0.3, 0.2, 0.02, 1, 0, 0, 0]),
                "loose_short": _obj([0.3, -0.2, 0.02, *_quat_z(0.0)]),
            },
        }

        def run_b04(profile, home):
            m = TaskMachine(b04_initial, rule_profile=profile)
            res = None
            for t in (0.0, 0.3, 0.6):
                res = m.step({
                    "time": t,
                    "poses": {
                        "axis": b04_initial["objects"]["axis"]["pose"],
                        "reference_block": b04_initial["objects"]["reference_block"]["pose"],
                        "reference_short": b04_initial["objects"]["reference_short"]["pose"],
                        "loose_block": [0.1, 0.1, 0.02, 1, 0, 0, 0],
                        "loose_short": [0.2, -0.1, 0.02, *_quat_z(5.0)],
                    },
                    "released": {"loose_block": True, "loose_short": True},
                    "supported": {"loose_block": "table", "loose_short": "table"},
                    "robots_home": home,
                })
            return res

        self.assertFalse(run_b04("t3", False)["success"])
        self.assertTrue(run_b04("t3", True)["success"])
        self.assertTrue(run_b04("strict", False)["success"])


class _ButtonRM:
    def __init__(self):
        self.now = 0.0
        self.rows = []
        self.ratios = {"left_button": 1.0, "right_button": 1.0}
        self._subtask_event_sink = True

    def __getattr__(self, name):
        if name.startswith("is_"):
            return lambda **args: (name, args)
        raise AttributeError(name)

    def check_once(self, check, index, observational=True):
        name, args = check
        if name == "is_joint_position_below_ratio":
            return self.ratios[args["label"]] < args["percentage"]
        if name == "is_joint_position_above_ratio":
            return self.ratios[args["label"]] > args["percentage"]
        return True

    def _emit_subtask(self, index, row):
        self.rows.append(row)

    def _subtask_time(self):
        return self.now

    def _describe(self, checks):
        return str(checks)


class ButtonDwellProfileTests(unittest.TestCase):
    def _make_button_adapter(self, profile):
        rm = _ButtonRM()
        env = SimpleNamespace(task_name="set_button_colors", reward_manager=rm, success=[True])
        layout = {"Articulation": {"button": [{"label": "left_button"}, {"label": "right_button"}]}}
        manifest = {"instruction": "Set the left button to red and the right button to blue."}
        initial = {"start_colors": [0, 0], "target_colors": [0, 1]}
        with patch(f"{__package__}.prompt_adapter.load_episode", return_value=(layout, manifest, initial)), \
                patch(f"{__package__}.prompt_adapter.B09ButtonVisuals"):
            adapter = PromptAdapter(env, 0, rule_profile=profile)
        return adapter, rm

    def test_set_button_colors_requires_half_second_untouched_release_in_strict_only(self):
        adapter, rm = self._make_button_adapter("strict")
        # _contacts() returns True when finger forces <= 0.02 N (released/untouched).
        released = {"left_button": True, "right_button": True}
        adapter._contacts = lambda: released

        adapter.step()
        self.assertEqual(adapter.score, 15)

        rm.now, rm.ratios["right_button"] = 0.1, 0.2
        adapter.step()
        rm.now, rm.ratios["right_button"] = 0.2, 1.0
        released["right_button"] = False
        adapter.step()
        self.assertEqual(adapter.button_colors[1], 1)
        self.assertEqual(adapter.score, 30)
        self.assertEqual(adapter.reward, 0)

        rm.now, released["right_button"] = 0.5, True
        adapter.step()
        self.assertEqual(adapter.reward, 0)

        # Contact interrupts before 0.5 s elapses: timer must reset.
        rm.now = 0.8
        adapter.step()
        self.assertEqual(adapter.reward, 0)
        rm.now, released["right_button"] = 0.9, False
        adapter.step()
        self.assertEqual(adapter.reward, 0)

        rm.now, released["right_button"] = 1.0, True
        adapter.step()
        self.assertEqual(adapter.reward, 0)

        rm.now = 1.4
        adapter.step()
        self.assertEqual(adapter.reward, 0)
        self.assertEqual(adapter.score, 30)

        rm.now = 1.5
        adapter.step()
        self.assertEqual(adapter.reward, 1)
        self.assertEqual(adapter.score, 100)


class ContractProfileTests(unittest.TestCase):
    def test_episode_contract_reflects_t3_vs_strict_profiles(self):
        outlier_layout = {"Rigid": {"item": [{"label": "a"}, {"label": "b"}]}}
        outlier_init = {"target": "a", "objects": {"a": {}, "b": {}}}
        self.assertIn(
            "center_height_gain_m>=0.03",
            episode_contract("find_category_outlier", outlier_layout, {}, outlier_init, rule_profile="t3")["stages"][0]["score_conditions"],
        )
        strict_outlier = episode_contract("find_category_outlier", outlier_layout, {}, outlier_init, rule_profile="strict")
        self.assertEqual(strict_outlier["rule_profile"], "strict")
        self.assertIn("center_height_gain_m>=0.08", strict_outlier["stages"][0]["score_conditions"])
        self.assertIn("stable_0.5s", strict_outlier["stages"][0]["score_conditions"])

        mug_layout = {"Rigid": {"cup": [{"label": "cup"}]}, "Fluid": {"water": [{"label": "water"}]}}
        mug_init = {"fluid": {"label": "water"}}
        t3_mug = episode_contract("hold_water_mug", mug_layout, {}, mug_init, rule_profile="t3")
        strict_mug = episode_contract("hold_water_mug", mug_layout, {}, mug_init, rule_profile="strict")
        self.assertIn("tilt_deg<=20", t3_mug["stages"][0]["score_conditions"])
        self.assertIn("tilt_deg<=8", strict_mug["stages"][0]["score_conditions"])
        self.assertIn("effective_water_retained>=0.95", strict_mug["stages"][0]["score_conditions"])

        kbd_layout = {"Rigid": {"kbd": [{"label": "kbd"}]}, "Articulation": {"laptop": [{"label": "laptop"}]}}
        kbd_init = {"obstacles": ["kbd"]}
        self.assertNotIn(
            "laptop_base_translation_m<=0.02_throughout",
            episode_contract("clear_keyboard_then_close_laptop", kbd_layout, {}, kbd_init, rule_profile="t3")["reward_conditions"],
        )
        self.assertIn(
            "laptop_base_translation_m<=0.02_throughout",
            episode_contract("clear_keyboard_then_close_laptop", kbd_layout, {}, kbd_init, rule_profile="strict")["reward_conditions"],
        )

        place_layout = {"Rigid": {"item": [{"label": "figurine"}, {"label": "speaker"}, {"label": "bowl"}]}}
        place_init = {"midpoint": [0.0, 0.0]}
        self.assertIn(
            "both_robot_arms_back_to_origin",
            episode_contract("place_between_references", place_layout, {}, place_init, rule_profile="t3")["reward_conditions"],
        )
        self.assertNotIn(
            "both_robot_arms_back_to_origin",
            episode_contract("place_between_references", place_layout, {}, place_init, rule_profile="strict")["reward_conditions"],
        )

        btn_layout = {"Articulation": {"button": [{"label": "left_button"}, {"label": "right_button"}]}}
        btn_manifest = {"instruction": "Set the left button to red and the right button to blue."}
        btn_init = {"start_colors": [0, 0], "target_colors": [0, 1]}
        self.assertIsNone(
            episode_contract("set_button_colors", btn_layout, btn_manifest, btn_init, rule_profile="t3")["reward_conditions"]
        )
        self.assertIn(
            "all_released_untouched_0.5s",
            episode_contract("set_button_colors", btn_layout, btn_manifest, btn_init, rule_profile="strict")["reward_conditions"],
        )


if __name__ == "__main__":
    unittest.main()
