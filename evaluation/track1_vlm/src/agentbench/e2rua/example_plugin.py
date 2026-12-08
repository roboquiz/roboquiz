"""Example e²RUA harness plugin: shows every hook. Copy it and change what the diagnosis calls for.

A plugin module must define ``class Plugin``. All hooks are optional.
"""

import json
import math

import numpy as np

from agentbench.e2rua import sdk


class Plugin:
    def prompt(self, base_prompt, ctx):
        """Return the full system prompt (here: base prompt plus one section)."""
        return base_prompt + (
            "\n\n# Harness extensions\n"
            "Extra tools: run_python (your own analysis code on the latest images and calibration), "
            "view_grid (head image with a labelled pixel grid), pixel_to_point (pixel + assumed height -> "
            "environment point), pick_at (approach, descend, close and lift in one call). "
            "Each robodojo_act result now also reports position_residual_m (commanded vs measured).\n")

    def tools(self, ctx):
        return [
            dict(name="run_python",
                 description="Run Python (numpy, cv2, PIL) on the latest observation. Globals: OBS, IMAGES "
                             "(camera -> PNG path), CAMERAS (calibration), OUT (save images here to see them). "
                             "Prints are returned. Read-only evidence; no robot control.",
                 parameters=dict(type="object", properties=dict(code=dict(type="string")), required=["code"]),
                 handler=self.run_python,
                 examples=[dict(code="from PIL import Image\nimport numpy as np\n"
                                     "a=np.asarray(Image.open(IMAGES['cam_high']))\nprint(a.shape, a.mean())")]),
            dict(name="view_grid",
                 description="Return the latest head image with a labelled pixel grid (step pixels).",
                 parameters=dict(type="object", properties=dict(step=dict(type="integer", minimum=20, maximum=160))),
                 handler=self.view_grid, examples=[dict(step=80)]),
            dict(name="pixel_to_point",
                 description="Environment point (m) seen at pixel (u, v) of a camera if it lies at height z (m).",
                 parameters=dict(type="object", properties=dict(
                     camera=dict(type="string", enum=["cam_head", "cam_left_wrist", "cam_right_wrist"]),
                     u=dict(type="number"), v=dict(type="number"), z=dict(type="number")),
                     required=["camera", "u", "v", "z"]),
                 handler=self.pixel_to_point, examples=[dict(camera="cam_head", u=320, v=300, z=0.78)]),
            dict(name="pick_at", physical=True,
                 description="Top-down pick: reach above position, descend to it, close, lift. Stops at the first "
                             "rejected command and reports what executed.",
                 parameters=dict(type="object", properties=dict(
                     arm=dict(type="string", enum=["left", "right"]),
                     position=dict(type="array", items=dict(type="number"), minItems=3, maxItems=3),
                     approach_height=dict(type="number"), reason=dict(type="string")),
                     required=["arm", "position", "reason"]),
                 handler=self.pick_at,
                 examples=[dict(arm="left", position=[-0.2, -0.1, 0.80], reason="example")]),
        ]

    # -- handlers (each receives ctx first, then the tool arguments) -------------
    def run_python(self, ctx, code):
        return ctx.run_python(code)

    def view_grid(self, ctx, step=80):
        image = sdk.grid(ctx.image("cam_high"), step=step)
        path = sdk.save_image(image, ctx.scratch / "grid" / f"grid_{ctx.robot()['step_id']}.png")
        return dict(note="head image with pixel grid", images=[dict(path=path, camera="cam_high_grid")])

    def pixel_to_point(self, ctx, camera, u, v, z):
        point = sdk.pixel_to_height(ctx.cameras()[camera], u, v, z)
        return dict(point=None if point is None else [round(float(c), 4) for c in point])

    def pick_at(self, ctx, arm, position, reason, approach_height=0.10):
        down = [0.0, 0.70710678, 0.70710678, 0.0]  # example orientation only; read the embodiment card
        x, y, z = position
        steps = []
        plan = [dict(mode="reach", position=[x, y, z + approach_height], quaternion_wxyz=down, steps=120),
                dict(mode="reach", position=[x, y, z], steps=60),
                dict(mode="gripper", gripper_closed=True, steps=5),
                dict(mode="reach", position=[x, y, z + approach_height], steps=60)]
        for command in plan:
            outcome = ctx.act(arm=arm, reason=f"pick_at: {reason}", **command)
            if not outcome["ok"]:
                return dict(executed=steps, rejected=outcome["rejected"])
            packet = outcome["packet"]
            steps.append(dict(mode=command["mode"], stop=(packet.get("previous_result") or {}).get("goal_motion", {})
                              .get("stop_reason")))
            if packet.get("rollout_finished"):
                break
        return dict(packet, executed=steps)

    # -- result post-processing --------------------------------------------------
    def after_tool(self, ctx, name, arguments, result):
        if name != "robodojo_act" or not result.get("success"):
            return None
        packet = result.get("result") or {}
        motion = (packet.get("previous_result") or {}).get("goal_motion") or {}
        target = (motion.get("resolved_target") or {}).get(motion.get("arm"), {}).get("position")
        measured = (motion.get("actual_goal_pose") or {}).get(motion.get("arm"), {}).get("position")
        if target and measured:
            packet["position_residual_m"] = round(math.dist(target, measured), 4)
        return result
