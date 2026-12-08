"""Restore explicitly audited historical read values at an unchanged native anchor."""

import ast
import hashlib
import inspect
import json
from pathlib import Path
from PIL import Image

import numpy as np


def verify(ref):
    path = Path(ref["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    return path


def restore_successful_scipy_import(messages, item, namespace):
    """Restore the source-confirmed scipy import in a historical try block."""
    from pyrualean.sandbox import ALLOWED_MODULES

    call_id = item["source_call_id"]
    binding = item.get("binding", "ndimage")
    formats = {"ndimage": ("from scipy import ndimage", "scipy True\n"),
               "ndi": ("import scipy.ndimage as ndi", "scipy ok\n")}
    statement, success = formats[binding]
    expected = ast.parse(statement).body[0]
    found = False
    for message in messages:
        for call in message.get("tool_calls", []):
            if call["function"]["name"] != "python":
                continue
            code = json.loads(call["function"]["arguments"])["code"]
            if call["id"] == call_id:
                assert not found
                node, = [n for n in ast.parse(code).body if n.lineno == item["line"]]
                assert isinstance(node, ast.Try) and isinstance(node.body[0], type(expected))
                assert ast.get_source_segment(code, node) == item["statement"]
                assert ast.dump(node.body[0]) == ast.dump(expected)
                reply, = [json.loads(m["content"]) for m in messages if m.get("tool_call_id") == call_id]
                assert reply["stdout"].startswith(success) and not reply.get("exception") and not reply.get("error")
                found = True
            elif found:
                try:
                    tree = ast.parse(code)
                except SyntaxError:
                    continue
                assert not any(
                    (isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == binding)
                    or (isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) == binding)
                    for n in ast.walk(tree)
                ), "Historical scipy import was reassigned"
    assert found and "scipy" in ALLOWED_MODULES
    exec(compile(ast.Module(body=[expected], type_ignores=[]), "<source_successful_scipy_import>", "exec"), namespace)
    return binding


def restore(toolkit, case, out, context, plan_ref):
    plan = json.loads(verify(plan_ref).read_text())
    assert plan["case_id"] == case["case_id"]
    assert plan["anchor_step"] == case["anchor_step"]
    invariant = plan.get("time_invariant_head_camera", False)
    if invariant:
        assert all(item["camera"] == "cam_head" for item in plan["reads"])
        for ref in plan["source_implementation_refs"]:
            verify(ref)
        from pyrualean.hosts import robodojo_sight as sight

        actual_sources = [inspect.getsourcefile(toolkit._globals["robo"].camera_meta), sight.__file__]
        assert [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in actual_sources] == [
            ref["sha256"] for ref in plan["source_implementation_refs"]
        ], "Fixed camera implementation differs from audited source"
    else:
        assert plan["source_read_at_anchor_proven"] and plan["no_later_source_controls"]
    verify(plan["source_request"])
    verify(plan["source_events"])
    out = Path(out)
    state_path = out / "agent_state.json"
    before = json.loads(state_path.read_text())
    assert before["actions_executed"] == 0, "Historical reads must precede new motion"
    before_step = int(toolkit.env.get_status()["step"])
    assert before_step == plan["anchor_step"], "Historical camera read at wrong native step"
    cell = toolkit._cell_index
    values, records = {}, []
    for item in plan["reads"]:
        assert item["method"] == "camera_meta"
        meta = toolkit._globals["robo"].camera_meta(item["camera"])
        intrinsic, extrinsic = np.array(meta["intrinsic_matrix"]), np.array(meta["extrinsic_matrix"])
        assert intrinsic.shape == (3, 3) and extrinsic.shape == (4, 4)
        assert np.isfinite(intrinsic).all() and np.isfinite(extrinsic).all()
        values[item["metadata_binding"]] = meta
        values[item["intrinsic_binding"]] = intrinsic
        values[item["extrinsic_binding"]] = extrinsic
        records.append(dict(camera=item["camera"], metadata=meta, source_call_id=item["source_call_id"]))
    after_step = int(toolkit.env.get_status()["step"])
    after = json.loads(state_path.read_text())
    assert after_step == before_step and toolkit._cell_index == cell
    for key in ("actions_executed", "clock", "native_now"):
        assert after.get(key) == before.get(key), "Readonly reconstruction changed physical state"
    # Publish bindings only after actual readback proves no clock/control advance.
    toolkit._globals.update(values)
    restored = set(values)
    if any(plan.get(k) for k in (
        "source_definitions", "derived_bindings", "intrinsic_bindings", "inverse_intrinsics",
        "archived_images", "successful_scipy_import", "source_wrist_at_anchor",
    )):
        try:
            from .replay_policy_v1 import restore_function
        except ImportError:
            from replay_policy_v1 import restore_function
        request = json.loads(verify(plan["source_request"]).read_text())
        messages = request["request"]["messages"]

        if plan.get("successful_scipy_import"):
            restored.add(restore_successful_scipy_import(messages, plan["successful_scipy_import"], toolkit._globals))

        def source_node(item):
            calls = [
                call
                for message in messages
                for call in message.get("tool_calls", [])
                if call["id"] == item["source_call_id"]
            ]
            replies = [m for m in messages if m.get("tool_call_id") == item["source_call_id"]]
            assert len(calls) == len(replies) == 1
            reply = json.loads(replies[0]["content"])
            assert "stdout" in reply and not reply.get("exception") and not reply.get("error")
            code = json.loads(calls[0]["function"]["arguments"])["code"]
            nodes = [
                n
                for n in ast.parse(code).body
                if n.lineno == item["line"] and ast.get_source_segment(code, n) == item["statement"]
            ]
            assert len(nodes) == 1, "Frozen source statement does not match archive"
            return nodes[0]

        for item in plan.get("derived_bindings", []):
            node = source_node(item)
            assert isinstance(node, ast.Assign) and len(node.targets) == 1
            assert isinstance(node.targets[0], ast.Name) and node.targets[0].id == item["name"]
            binding = item["extrinsic_binding"]
            assert binding in values and values[binding].shape == (4, 4)
            kind = item["kind"]
            assert kind in {"rotation", "translation"}
            suffix = "[:3, :3]" if kind == "rotation" else "[:3, 3]"
            expression = binding + suffix
            if item.get("metadata_binding"):
                metadata = item["metadata_binding"]
                assert metadata in values and np.array_equal(
                    values[binding], np.asarray(values[metadata]["extrinsic_matrix"]))
                expression = f"np.array({metadata}['extrinsic_matrix'], dtype=float)" + suffix
            assert ast.dump(node.value) == ast.dump(ast.parse(expression, mode="eval").body)
            toolkit._globals[item["name"]] = values[binding][:3, :3] if kind == "rotation" else values[binding][:3, 3]
            restored.add(item["name"])
        for item in plan.get("inverse_intrinsics", []):
            node = source_node(item)
            name, binding = item["name"], item["intrinsic_binding"]
            assert name.isidentifier() and name not in {"np", "robo", binding}
            assert binding in values and values[binding].shape == (3, 3)
            assert ast.dump(node) == ast.dump(ast.parse(f"{name} = np.linalg.inv({binding})").body[0])
            toolkit._globals[name] = np.linalg.inv(values[binding])
            restored.add(name)
        for item in plan.get("intrinsic_bindings", []):
            node = source_node(item)
            name, binding = item["name"], item["intrinsic_binding"]
            row, col = item["index"]
            assert binding in values and values[binding].shape == (3, 3)
            assert isinstance(node, ast.Assign) and len(node.targets) == 1
            target, expression = node.targets[0], node.value
            if isinstance(target, ast.Tuple):
                assert isinstance(expression, ast.Tuple) and len(target.elts) == len(expression.elts)
                pairs = [(t.id, v) for t, v in zip(target.elts, expression.elts, strict=True) if isinstance(t, ast.Name)]
                expression, = [value for key, value in pairs if key == name]
            else:
                assert isinstance(target, ast.Name) and target.id == name
            subscript = f"{binding}[{row},{col}]"
            cast = item.get("cast_float", False)
            expected = ast.parse(f"float({subscript})" if cast else subscript, mode="eval").body
            assert ast.dump(expression) == ast.dump(expected)
            scalar = values[binding][row, col]
            toolkit._globals[name] = float(scalar) if cast else scalar
            restored.add(name)
        for item in plan.get("archived_images", []):
            node = source_node(item)
            name, camera = item["name"], item["camera"]
            digit_head_helper = item.get("source_head_helper")
            if digit_head_helper:
                assert case["case_id"] == "native_ds_v14_6repair_arrange_largest_number_S5_C_01_fbe8125__f016"
                assert name == "im" and camera == "cam_head" and item["source_call_id"] == "call_00_knwzs6ic74rupb3nj3hmqm3h"
                assert ast.dump(node) == ast.dump(ast.parse("im,bl = head_blue()").body[0])
                helper = source_node(digit_head_helper)
                expected = ast.parse("def head_blue():\n    im = robo.image('cam_head')\n"
                                     "    R_,G_,B_ = im[:,:,0].astype(int),im[:,:,1].astype(int),im[:,:,2].astype(int)\n"
                                     "    bl = (B_>110)&(B_-R_>60)&(B_-G_>50)\n    return im, bl").body[0]
                assert ast.dump(helper) == ast.dump(expected)
            else:
                assert ast.dump(node) == ast.dump(ast.parse(f"{name} = robo.image({camera!r})").body[0])
            path = verify(item["frame"])
            expected = Path(case["directory"]).parents[1] / "steps" / item["source_step_directory"] / f"{camera}.png"
            assert path == expected and path.stat().st_size == item["artifact_bytes"]
            events = [json.loads(line) for line in verify(plan["source_events"]).read_text().splitlines()]
            event, = [e for e in events if (e.get("policy_cell") or {}).get("call_id") == item["source_call_id"]
                      and e.get("type") == "native_tool"]
            if digit_head_helper:
                grip, move_near, move_aside, native = event["native_calls"]
                assert event["client_before"] == 812 and event["client_after"] == item["source_client_step"] == 848 < before_step
                assert (grip["tool"], move_near["tool"], move_aside["tool"]) == ("grip", "move_pose", "move_pose")
                assert all(x["ok"] and x["stateful"] for x in (grip, move_near, move_aside))
                assert [x["summary"]["steps_used"] for x in (grip, move_near, move_aside)] == [4, 2, 30]
            else:
                native, = event["native_calls"]
                assert event["client_before"] == event["client_after"] == item["source_client_step"] < before_step
            assert native["tool"] == "artifact" and native["ok"] and not native["stateful"]
            assert native["kwargs"] == {"name":f"{camera}.png","step":-1}
            assert native["summary"]["bytes"] == item["artifact_bytes"]
            frame = np.asarray(Image.open(path).convert("RGB"))
            shown = np.asarray(Image.open(verify(item["shown_crop"])).convert("RGB"))
            top,bottom,left,right = item["crop"]
            scale = item["display_scale"]
            assert frame.shape == (480,640,3) and np.array_equal(
                shown, np.repeat(np.repeat(frame[top:bottom,left:right],scale,axis=0),scale,axis=1))
            toolkit._globals[name] = frame.copy()
            restored.add(name)
        if plan.get("source_wrist_at_anchor"):
            item = plan["source_wrist_at_anchor"]
            assert plan["case_id"] == "native_ds_v14_5oodC_202_stack_bowls_S5_C_01_fbe8125__f002"
            node = source_node(item)
            assert ast.dump(node) == ast.dump(ast.parse("iw = robo.image('cam_left_wrist')").body[0])
            events = [json.loads(line) for line in verify(plan["source_events"]).read_text().splitlines()]
            selected, = [e for e in events if e.get("type") == "native_tool"
                         and (e.get("policy_cell") or {}).get("call_id") == item["source_call_id"]]
            motion, state, artifact, camera_state = selected["native_calls"]
            assert selected["client_before"] == 69 and selected["client_after"] == before_step == 73
            assert motion["tool"] == "move_pose" and motion["stateful"] and motion["ok"]
            assert motion["summary"]["steps_used"] == 4
            assert all(not x["stateful"] and x["ok"] for x in (state,artifact,camera_state))
            assert artifact["tool"] == "artifact" and artifact["kwargs"] == {"name":"cam_left_wrist.png","step":-1}
            assert state["tool"] == camera_state["tool"] == "view_env_state"
            assert state["summary"]["step"] == camera_state["summary"]["step"] == 6
            assert not any(e.get("type") == "actual_control" and e["client_after"] > before_step
                           and e.get("unix",0) <= item["forecast_unix"] for e in events)
            path = verify(item["frame"])
            assert path == Path(case["directory"]).parents[1]/"steps/0006/cam_left_wrist.png"
            assert path.stat().st_size == artifact["summary"]["bytes"]
            frame = np.asarray(Image.open(path).convert("RGB"))
            assert frame.shape == (480,640,3)
            toolkit._globals["iw"] = frame.copy()
            restored.add("iw")
        for item in plan.get("source_definitions", []):
            node = source_node(item)
            assert isinstance(node, ast.FunctionDef) and node.name == item["name"]
            assert restore_function(node, toolkit._globals, audited_defaults=restored), (
                "Archived function has unresolved dependencies"
            )
            restored.add(item["name"])
    context["unresolved_bindings"] = sorted(set(context["unresolved_bindings"]) - restored)
    context["anchor_readonly_bindings"] = sorted(restored)
    record = dict(
        plan=plan_ref,
        reads=records,
        archived_images=plan.get("archived_images", []),
        successful_scipy_import=plan.get("successful_scipy_import"),
        restored_bindings=sorted(restored),
        time_invariant_head_camera=invariant,
        native_step_before=before_step,
        native_step_after=after_step,
        actual_controls_before=0,
        actual_controls_after=after["actions_executed"],
        Python_cell_before=cell,
        Python_cell_after=toolkit._cell_index,
        historical_operations_reexecuted=0,
        native_readonly_calls=len(records),
        passed=True,
    )
    (out / "anchor_readonly_reconstruction.json").write_text(json.dumps(record, indent=2))
    return record
