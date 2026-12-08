"""Render fence regressions without importing or launching Isaac/Kit."""
import sys
import unittest
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from Metrics.button_visual import (B09ButtonVisuals, RESET_KEY, physics_configuration,
                                  require_same_physics_write)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(native_tick=100, physics_time=0.4,
                          button_joints={"left_button": [0.01]},
                          button_joint_velocities={"left_button": [0.011910278]},
                          robots=[[0.0] * 8])
        self.settings = {RESET_KEY: False}
        self.renders = self.resets = 0
        self.consume_reset = True
        self.move_physics = False
        self.change_button_speed = False
        self.rows = []
        settings = SimpleNamespace(get=self.settings.get,
                                   set=lambda k, v: self.settings.__setitem__(k, v))
        carb, carb_settings = ModuleType("carb"), ModuleType("carb.settings")
        carb.settings = carb_settings
        carb_settings.get_settings = lambda: settings
        omni, usd = ModuleType("omni"), ModuleType("omni.usd")
        omni.usd = usd
        usd.get_context = lambda: SimpleNamespace(reset_renderer_accumulation=self.reset)
        self.modules = {"carb": carb, "carb.settings": carb_settings,
                        "omni": omni, "omni.usd": usd}
        self.publisher = B09ButtonVisuals.__new__(B09ButtonVisuals)
        self.publisher.env = SimpleNamespace(render=self.render)
        self.publisher.index = 0
        self.publisher.objects = {}
        self.publisher.visuals = {"left_button": SimpleNamespace(assert_unchanged=lambda: None)}
        self.publisher.dirty = {"left_button"}
        self.publisher.event_sequence = 3
        self.publisher.emit = self.rows.append

    def reset(self):
        self.resets += 1

    def render(self):
        self.renders += 1
        if self.consume_reset:
            self.settings[RESET_KEY] = False
        if self.move_physics:
            self.state["native_tick"] += 1
        if self.change_button_speed:
            self.state["button_joint_velocities"]["left_button"][0] += 0.001

    def publish(self):
        with patch.dict(sys.modules, self.modules), \
                patch("Metrics.button_visual.physical_snapshot",
                      side_effect=lambda *a: deepcopy(self.state)):
            return self.publisher.publish_pending()

    def test_color_event_publishes_without_stepping_and_consumes_one_reset(self):
        before = deepcopy(self.state)
        receipt = self.publish()
        self.assertEqual(self.state, before)
        self.assertEqual((self.renders, self.resets), (8, 1))
        self.assertEqual(receipt["before"], receipt["after"])
        self.assertEqual(receipt["through_event_sequence"], 3)
        self.assertTrue(receipt["history_reset"]["consumed"])
        self.assertEqual(self.publisher.dirty, set())
        for _ in range(5):
            self.assertIsNone(self.publish())
        self.assertEqual((self.renders, self.resets), (8, 1))

    def test_physics_movement_rejected_and_pending_event_retained(self):
        self.move_physics = True
        with self.assertRaisesRegex(RuntimeError, "physical state"):
            self.publish()
        self.assertEqual(self.publisher.dirty, {"left_button"})
        self.assertEqual(self.rows, [])

    def test_unused_reset_flag_is_not_accepted_as_a_render_success(self):
        self.consume_reset = False
        with self.assertRaisesRegex(RuntimeError, "consume"):
            self.publish()
        self.assertEqual(self.publisher.dirty, {"left_button"})
        self.assertEqual(self.rows, [])

    def test_publication_rejects_speed_change_even_with_a_fixed_clock_and_position(self):
        self.change_button_speed = True
        with self.assertRaisesRegex(RuntimeError, "physical state"):
            self.publish()
        self.assertEqual(self.publisher.dirty, {"left_button"})

    def test_physics_steps_may_change_velocity_but_not_fixed_configuration(self):
        state = {"cap": {"attributes": {"physics:velocity": "(0, 0, 0)",
                 "physics:angularVelocity": "(0, 0, 0)", "physics:mass": "0.1"},
                 "schemas": ["PhysicsRigidBodyAPI"], "bindings": {}}}
        moving = deepcopy(state)
        moving["cap"]["attributes"]["physics:velocity"] = "(0, 0, 0.011910278)"
        self.assertEqual(physics_configuration(state), physics_configuration(moving))
        moving["cap"]["attributes"]["physics:mass"] = "0.2"
        self.assertNotEqual(physics_configuration(state), physics_configuration(moving))

    def test_color_write_itself_must_preserve_instantaneous_velocity(self):
        before = {"velocity": "(0, 0, 0.011910278)"}
        require_same_physics_write(before, deepcopy(before))
        with self.assertRaisesRegex(ValueError, "velocities"):
            require_same_physics_write(before, {"velocity": "(0, 0, 0)"})

    def test_same_color_does_not_schedule_a_publication(self):
        self.publisher.dirty.clear()
        self.publisher.visuals["left_button"].set_color = lambda color: False
        self.publisher.set_color("left_button", 1)
        self.assertEqual(self.publisher.event_sequence, 3)
        self.assertIsNone(self.publish())
        self.assertEqual((self.renders, self.resets), (0, 0))

    def test_invalid_color_fails_before_touching_any_material(self):
        for index in [-1, 3, True, 1.0]:
            with self.assertRaises(ValueError):
                self.publisher.set_color("left_button", index)


if __name__ == "__main__":
    unittest.main()
