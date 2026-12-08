"""Archived definitions are restored without replaying history side effects."""

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pyrualean_full.decision_replay.legacy.replay_policy_v1 import (
    context,
    invalidate_skipped_writes,
    restore_function,
    restore_import,
    target_forecast_name,
)


class DefinitionTests(unittest.TestCase):
    def test_successful_source_import_restores_library_without_replaying_the_cell(self):
        namespace = {"effects": []}
        messages = [dict(role="tool", tool_call_id="source", content=json.dumps(dict(cell=4, stdout="ok")))]
        with patch.dict(sys.modules, {"pyrualean.sandbox": SimpleNamespace(ALLOWED_MODULES={"PIL"})}):
            self.assertTrue(restore_import(ast.parse("from PIL import Image").body[0], "source", messages, namespace))
        self.assertEqual(namespace["Image"].new("RGB", (2, 2)).size, (2, 2))
        self.assertEqual(namespace["effects"], [])

    def test_failed_missing_or_forbidden_source_import_is_not_invented(self):
        success = dict(role="tool", tool_call_id="source", content=json.dumps(dict(cell=4, stdout="ok")))
        failed = dict(role="tool", tool_call_id="source", content=json.dumps(dict(cell=4, stdout="", exception="error")))
        with patch.dict(sys.modules, {"pyrualean.sandbox": SimpleNamespace(ALLOWED_MODULES={"math"})}):
            for code, replies in [("import math", []), ("import math", [failed]), ("import os", [success]),
                                  ("from math import *", [success]), ("import math", [success, success])]:
                namespace = {}
                self.assertFalse(restore_import(ast.parse(code).body[0], "source", replies, namespace))
                self.assertEqual(namespace, {})

    def test_historical_forecast_alias_and_reassignment_follow_source_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            code = "with robo.forecast() as f:\n pass\nalias=f\nf=None\nwith robo.forecast() as f2:\n pass"
            write_request = root / "request.json"
            write_request.write_text(
                json.dumps(
                    dict(
                        request=dict(
                            messages=[
                                dict(
                                    tool_calls=[
                                        dict(
                                            id="call-1",
                                            function=dict(name="python", arguments=json.dumps(dict(code=code))),
                                        )
                                    ]
                                )
                            ]
                        )
                    )
                )
            )
            bindings = [
                dict(call_id="call-1", line=1, name="f", target=False),
                dict(call_id="call-1", line=5, name="f2", target=True),
            ]
            case = dict(
                directory=str(root),
                forecast_id="f002",
                consumer=dict(request=dict(path=str(write_request))),
                historical_forecast_context=dict(references=[], bindings=bindings),
            )
            old, target = object(), object()
            toolkit = SimpleNamespace(_globals={})
            native = SimpleNamespace(Forecast=object, ForecastCall=object, ForecastRequest=object)
            with (
                patch.dict(sys.modules, {"pyrualean_forecast.native_forecast": native}),
                patch(
                    "pyrualean_full.decision_replay.legacy.replay_forecasts_v1.restore",
                    side_effect=[old, target],
                ),
            ):
                result = context(toolkit, case, root / "frames.npz")
            self.assertIs(toolkit._globals["alias"], old)
            self.assertIsNone(toolkit._globals["f"])
            self.assertIs(toolkit._globals["f2"], target)
            self.assertEqual(result["history_side_effects_executed"], 0)

    def test_reassigned_then_unavailable_value_cannot_survive_in_pure_context(self):
        @dataclass
        class Forecast:
            calls: tuple
            timestamps_s: tuple
            images: tuple

        module = SimpleNamespace(Forecast=Forecast, ForecastCall=SimpleNamespace, ForecastRequest=SimpleNamespace)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = "x=1\nx=2\nx=external_call()\ny=x\nwith robo.forecast(plan) as f:\n pass"
            request = root / "request.json"
            request.write_text(
                json.dumps(
                    {
                        "request": {
                            "messages": [
                                {
                                    "tool_calls": [
                                        {"function": {"name": "python", "arguments": json.dumps({"code": source})}}
                                    ]
                                }
                            ]
                        }
                    }
                )
            )
            (root / "result.json").write_text(json.dumps(dict(calls=[], timestamps_s=[], images=[])))
            np.savez(root / "frames.npz", cam_head=np.zeros((1, 2, 2, 3), dtype=np.uint8))
            toolkit = SimpleNamespace(_globals={})
            case = dict(directory=str(root), forecast_id="f001", consumer={"request": {"path": str(request)}})
            with patch.dict(sys.modules, {"pyrualean_forecast.native_forecast": module}):
                result = context(toolkit, case, root / "frames.npz")
            self.assertNotIn("x", toolkit._globals)
            self.assertNotIn("y", toolkit._globals)
            self.assertIn("x", result["unresolved_bindings"])
            self.assertIn("y", result["unresolved_bindings"])

    def test_skipped_loop_invalidates_prior_literal_and_loop_results(self):
        namespace = {"best": None, "constant": 7}
        bound = ["best", "constant"]
        missing = set()
        node = ast.parse("for i in range(3):\n best=(i,i+1)").body[0]
        invalidate_skipped_writes(node, namespace, bound, missing)
        self.assertEqual(namespace, {"constant": 7})
        self.assertEqual(bound, ["constant"])
        self.assertEqual(missing, {"best", "i"})

    def test_skipped_mutation_invalidates_container_without_executing_body(self):
        original = [1, 2]
        namespace = {"values": original}
        bound = ["values"]
        missing = set()
        node = ast.parse("if external_flag:\n values[0]=99").body[0]
        invalidate_skipped_writes(node, namespace, bound, missing)
        self.assertEqual(original, [1, 2])
        self.assertNotIn("values", namespace)
        self.assertIn("values", missing)

    def test_overwritten_forecast_keeps_only_latest_object(self):
        self.assertEqual(target_forecast_name(["f", "f", "f"], "f003"), "f")
        for names, target in [(["old", "new"], "f002"), (["f", "f"], "f001"), (["f"], "f002")]:
            with self.assertRaises(AssertionError):
                target_forecast_name(names, target)

    def test_definition_does_not_execute_body(self):
        namespace = {"effects": []}
        node = ast.parse("def helper(x=2):\n effects.append(x)\n return x").body[0]
        self.assertTrue(restore_function(node, namespace))
        self.assertEqual(namespace["effects"], [])
        self.assertEqual(namespace["helper"](), 2)
        self.assertEqual(namespace["effects"], [2])

    def test_effectful_defaults_and_decorators_are_rejected(self):
        namespace = {"effects": []}
        for code in ("def bad(x=effects.append(1)):\n return x", "@effects.append(2)\ndef bad():\n return 0"):
            self.assertFalse(restore_function(ast.parse(code).body[0], namespace))
        self.assertEqual(namespace["effects"], [])
        self.assertNotIn("bad", namespace)

    def test_missing_historical_globals_are_explicit(self):
        namespace = {}
        node = ast.parse("def proj(x):\n return missing_matrix @ x").body[0]
        self.assertFalse(restore_function(node, namespace))
        self.assertNotIn("proj", namespace)
