"""Native policy tool execution from a restored anchor; no model calls here."""
import ast, builtins, dataclasses, hashlib, json, math, os, symtable
from pathlib import Path
import numpy as np
if __package__:
    from .replay_forecasts_v1 import parse_source_code, python_code, source_tool_reply
else:
    from replay_forecasts_v1 import parse_source_code, python_code, source_tool_reply

def target_forecast_name(names, forecast_id):
    """Repeated assignment to one name leaves only the latest Forecast live."""
    assert names and len(set(names)) == 1, 'distinct historical Forecast objects require individual binding'
    assert forecast_id == f'f{len(names):03d}', 'target is not the last sequential archived forecast'
    return names[-1]

def import_bindings(node):
    if isinstance(node, ast.Import):
        return [alias.asname or alias.name.split('.')[0] for alias in node.names]
    return [alias.asname or alias.name for alias in node.names if alias.name != '*']

def restore_import(node, call_id, messages, namespace):
    """Restore permitted imports proved to have run in the original cell."""
    from pyrualean.sandbox import ALLOWED_MODULES
    reply = source_tool_reply(call_id, messages)
    if reply is None or not isinstance(reply.get('cell'),int) or 'stdout' not in reply:
        return False
    if reply.get("error"):
        return False
    exception = reply.get("exception")
    if exception:
        import re
        frames = re.findall(r'^  File "<cell (\d+)>", line (\d+), in <module>$', exception, re.M)
        # A successful import prefix survives a later error in the native
        # Python namespace. Only straight-line import prefixes are admitted.
        if (not frames or int(frames[0][0]) != reply["cell"] or int(frames[0][1]) <= node.end_lineno):
            return False
        source_call, = [c for m in messages for c in m.get("tool_calls", []) if c["id"] == call_id]
        tree = ast.parse(python_code(source_call, messages))
        preceding = [n for n in tree.body if n.lineno <= node.lineno]
        if not all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in preceding):
            return False
    if isinstance(node,ast.Import):
        modules=[alias.name for alias in node.names]
    else:
        if node.level or any(alias.name=='*' for alias in node.names):return False
        modules=[node.module or '']
    if any(module.split('.')[0] not in ALLOWED_MODULES for module in modules):return False
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<source_successful_pure_import>','exec'),namespace)
    return True

def restore_function(node, namespace, audited_defaults=()):
    """Define archived functions without evaluating defaults or invoking bodies."""
    if node.decorator_list or node.returns is not None or any(
            a.annotation is not None for a in [*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs]):
        return False
    if (node.args.vararg and node.args.vararg.annotation) or (node.args.kwarg and node.args.kwarg.annotation):
        return False
    try:
        for value in [*node.args.defaults,*[v for v in node.args.kw_defaults if v is not None]]:
            if isinstance(value,ast.Name) and value.id in audited_defaults and value.id in namespace:
                continue
            ast.literal_eval(value)
    except (ValueError,TypeError):
        return False
    table=symtable.symtable(ast.unparse(node),'<archived_definition>','exec')
    globals_used=set()
    def visit(scope):
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced():globals_used.add(symbol.get_name())
        for child in scope.get_children():visit(child)
    for child in table.get_children():visit(child)
    if not globals_used <= set(namespace)|set(vars(builtins))|{node.name}:return False
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<archived_definition>','exec'),namespace)
    return True

def literal_keyword_dict(node, namespace):
    """Rebuild a dictionary constructor whose arguments were all source literals."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "dict" and not node.args
            and namespace.get("dict", dict) is dict and all(kw.arg is not None for kw in node.keywords)):
        return None
    try:
        return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    except (TypeError, ValueError):
        return None


def restore_colour_mask(node, reply, namespace):
    """Restore successful numeric pixel predicates with no captures or side effects."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Lambda)
            and reply and type(reply.get("cell")) is int and "stdout" in reply
            and not reply.get("exception") and not reply.get("error")
            and reply.get("commands_executed") is not False):
        return None
    value = node.value
    args = value.args
    if ([arg.arg for arg in args.args] != ["r", "g", "b"]
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults):
        return None
    for item in ast.walk(value.body):
        if isinstance(item, ast.Name) and item.id in {"r", "g", "b"}:
            continue
        if isinstance(item, ast.Constant) and type(item.value) in (int, float) and math.isfinite(item.value):
            continue
        if not isinstance(item, (ast.Load, ast.BinOp, ast.Compare, ast.BitAnd, ast.BitOr,
                                 ast.Sub, ast.Add, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)):
            return None
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<source_colour_mask>", "exec"), namespace)
    return node.targets[0].id


def invalidate_skipped_writes(node, namespace, bound, unavailable):
    """A skipped loop/branch must not leave an earlier literal value live."""
    assigned=set()
    for child in ast.walk(node):
        if isinstance(child,ast.Name) and isinstance(child.ctx,(ast.Store,ast.Del)):
            assigned.add(child.id)
        if isinstance(child,(ast.Subscript,ast.Attribute)) and isinstance(child.ctx,(ast.Store,ast.Del)):
            base=child.value
            while isinstance(base,(ast.Subscript,ast.Attribute)):base=base.value
            if isinstance(base,ast.Name):assigned.add(base.id)
    unavailable.update(assigned)
    bound[:]=[name for name in bound if name not in assigned]
    for name in assigned:namespace.pop(name,None)
    return sorted(assigned)

def restore_command_memory(toolkit,native,case,anchor):
    target=anchor['commanded_target'];target=target[0] if isinstance(target,list) else target
    assert anchor['action_step']==case['anchor_step']
    if target.get('source')=='recorded_REC_prefix':
        # REC observation/forecast cells have never issued a policy control.
        # Recreate the original empty command memory; native KEEP then uses
        # the restored measured state through its unchanged native fallback.
        assert case['anchor_step']==0 and target['post_takeover_action_step']==0
        episode=Path(case['directory']).parents[1]
        takeover=json.loads((episode/'rec24_takeover.json').read_text())
        assert takeover['passed'] and takeover['takeover_tick']==target['replay_tick_end']
        consumer=case.get('successful_consumer') or case['consumer']
        messages=json.loads(Path(consumer['request']['path']).read_text())['request']['messages']
        observed=[]
        for message in messages:
            for call in message.get('tool_calls',[]):
                assert call['function']['name']=='python'
                code=python_code(call,messages)
                if code is None:continue
                assert '_grip_commands' not in code and '_last_command_targets' not in code
                for node in ast.walk(ast.parse(code)):
                    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='robo':
                        assert node.func.attr in {'state','locate','image','camera_meta','forecast','show'}
                        observed.append(node.func.attr)
        assert int(toolkit.env.get_status()['step'])==0
        toolkit._last_command_targets=None
        native._primitives._grip_commands={}
        return dict(mode='REC_pre_first_policy_control_native_empty_memory',source_robo_calls=observed,
                    replay_tick_end=target['replay_tick_end'],physical_writes=0,measured_KEEP_fallback_unchanged=True)
    toolkit._last_command_targets=[v for arm in ['left','right'] for k in [arm+'_arm_joint_state',arm+'_ee_joint_state'] for v in target[k]]
    native._primitives._grip_commands={arm:float(target[arm+'_ee_joint_state'][0]) for arm in ['left','right']}
    return dict(mode='archived_policy_command_memory',physical_writes=0)

def printed_forecast_pose(case, messages):
    """Restore a pose proved by both the archived tool output and exact forecast plan."""
    proof=case['historical_printed_forecast_pose']
    name=proof['name']
    assert isinstance(name,str) and name.isidentifier() and name not in vars(builtins)
    consumer=case.get('successful_consumer') or case['consumer']
    assert proof['source_request']==consumer['request'] and proof['source_plan']==case['files']['plan.json']
    for ref in (proof['source_request'],proof['source_plan']):
        data=Path(ref['path']).read_bytes()
        assert len(data)==ref.get('bytes',ref.get('byte_size')) and hashlib.sha256(data).hexdigest()==ref['sha256']
    plan=json.loads(Path(proof['source_plan']['path']).read_text())
    assert plan['snapshot_hash']==case['snapshot_hash']
    first=plan['calls']['calls'][0]
    assert first['method']=='move_to'
    targets=[b for b in case['historical_forecast_context']['bindings'] if b['target']]
    target,=targets
    assert target['forecast_id']==case['forecast_id'] and target['name']
    seen=False
    parsed=None
    for message in messages:
        for call in message.get('tool_calls',[]):
            if call['function']['name']!='python':continue
            code=python_code(call,messages)
            if code is None:continue
            tree=parse_source_code(code,call['id'],messages)
            if tree is None:continue
            stores=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del))]
            assert not any(n.id=='print' for n in stores),'Source rebinds print'
            if seen:
                assert not any(n.id==name for n in stores),'Later source code overwrote the printed pose'
            if call['id']!=target['call_id']:continue
            assert not seen
            reply=source_tool_reply(call['id'],messages)
            assert isinstance(reply.get('cell'),int) and not reply.get('exception') and not reply.get('error')
            if name == "gp3b" and case["case_id"] == (
                "native_ds_v14_5oodC_027_imitate_sorting_sequence_S1_C_01_fbe8125__f007"
            ):
                assert (target["name"], target["line"], call["id"]) == (
                    "f7", 6, "call_00_8aqy87q6gpicuaf9j8rlxsh8"
                )
                assert hashlib.sha256(code.encode()).hexdigest() == (
                    "a1a7dc8bf517c172bdc74f31fe450e913ba6ff0a00825d2994d2da258bcc4210"
                )
                assert not reply.get("error")
                import re

                wrist, = re.findall(
                    r"^ObjectSight\(found=True, center_xyz=\(([^)]+)\),.*grasp_yaw=([^,]+),",
                    reply["stdout"], re.M,
                )
                x, y, z = map(float, wrist[0].split(","))
                yaw = float(wrist[1])
                assert all(math.isfinite(v) for v in (x, y, z, yaw))
                parsed = [x, y, .7815]
                lower, close, lift, *_ = plan["calls"]["calls"]
                assert [item["method"] for item in (lower, close, lift)] == ["move_to", "set_gripper", "move_to"]
                assert [item["kwargs"]["gripper"] for item in (lower, close, lift)] == [-1, 1, 1]
                assert all(item["kwargs"]["arm"] == "right" for item in (lower, close, lift))
                assert lower["kwargs"]["xyz"] == parsed and lower["kwargs"]["yaw"] == yaw
                assert lift["kwargs"]["xyz"] == [x, y, .88]
                seen = True
                continue
            label = name
            trailing = 0
            if name == "gpC" and case["case_id"] == "native_ds_REC1_build_tower_REC5_C_01_20261110__f003":
                label, trailing = "grasp C", 2
            prints=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                    and n.func.id=='print' and len(n.args)==2+trailing and not n.keywords
                    and isinstance(n.args[0],ast.Constant) and n.args[0].value==label
                    and isinstance(n.args[1],ast.Name) and n.args[1].id==name
                    and (not trailing or all(isinstance(arg, ast.Name) for arg in n.args[2:]))]
            printed,=prints
            forecast,=[n for n in ast.walk(tree) if isinstance(n,ast.With) and n.lineno==target['line']]
            operation=forecast.body[0]
            assert isinstance(operation,ast.Expr) and isinstance(operation.value,ast.Call)
            fn=operation.value.func
            assert isinstance(fn,ast.Attribute) and fn.attr=='move_to' and isinstance(fn.value,ast.Name)
            assert fn.value.id==target['name'] and isinstance(operation.value.args[0],ast.Name)
            assert operation.value.args[0].id==name
            if printed.lineno < forecast.lineno:
                # The observed value must flow unchanged from the printed
                # assignment to the actual first forecast call.
                assert forecast in tree.body and any(
                    isinstance(stmt, ast.Expr) and stmt.value is printed for stmt in tree.body
                )
                assert all(n.id != name or (n.lineno, n.col_offset) < (printed.lineno, printed.col_offset)
                           for n in stores)
            else:
                assert printed.lineno > forecast.end_lineno
                assert not any(n.id==name and n.lineno>forecast.lineno for n in stores)
            line,=[l for l in reply['stdout'].splitlines() if l.startswith(label+' ')]
            raw = line[len(label)+1:]
            if trailing:
                stop = raw.index("]") + 1
                yaw, condition = raw[stop:].split()
                assert float(yaw) == first["kwargs"]["yaw"] and condition in ("True", "False")
                raw = raw[:stop]
            parsed=ast.literal_eval(raw)
            assert isinstance(parsed,list) and len(parsed)==3 and all(
                type(v) in (int,float) and math.isfinite(v) for v in parsed
            ) and parsed==first['kwargs']['xyz'],'Printed pose differs from the original move'
            seen=True
    assert seen and parsed is not None,'Missing archived print and original forecast'
    return name,parsed


def archived_bowl_rim_bindings(case, messages):
    """Reconstruct two values from the reviewed source computation and original plan."""
    assert case['case_id'] == 'native_ds_v14_5oodC_016_stack_bowls_V2_C_01_fbe8125__f005'
    assert case['forecast_id'] == 'f005'
    proof = case['historical_bowl_rim_bindings']
    consumer = case.get('successful_consumer') or case['consumer']
    assert proof == dict(source_request=consumer['request'], source_plan=case['files']['plan.json'],
                         tool_call_id='call_00_aiojf24llkqfrxcny1udk8j2')
    for ref in (proof['source_request'], proof['source_plan']):
        data = Path(ref['path']).read_bytes()
        assert len(data) == ref.get('bytes', ref.get('byte_size'))
        assert hashlib.sha256(data).hexdigest() == ref['sha256']
    plan = json.loads(Path(proof['source_plan']['path']).read_text())
    assert plan['snapshot_hash'] == case['snapshot_hash']
    found = False
    for message in messages:
        for call in message.get('tool_calls', []):
            if call['function']['name'] != 'python':
                continue
            code = python_code(call, messages)
            tree = parse_source_code(code, call['id'], messages) if code is not None else None
            if found and tree is not None:
                writes = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                          and isinstance(node.ctx, (ast.Store, ast.Del))}
                assert not (writes & {'gp2', 'yaw2'})
            if call['id'] != proof['tool_call_id']:
                continue
            assert not found and tree is not None
            assert hashlib.sha256(code.encode()).hexdigest() == (
                '014a1fffb295bb3ef773c1e8f39a5436eb74bda847f9b5f9ee35625177561f1b')
            found = True
    assert found
    reply = source_tool_reply(proof['tool_call_id'], messages)
    assert isinstance(reply.get('cell'), int) and not reply.get('exception') and not reply.get('error')
    center = np.array([-0.230, 0.043])
    direction = np.array([-0.30, -0.45]) - center
    direction /= np.linalg.norm(direction)
    rim = center + 0.092 * direction
    yaw = math.degrees(math.atan2(direction[1], direction[0])) % 180.0
    pose = [rim[0], rim[1], 0.811 - 0.010]
    assert f"near {np.round(rim, 4)} yaw {yaw} gp {np.round(pose, 4)}" in reply['stdout'].splitlines()
    high, lower, close, lift, *_ = plan['calls']['calls']
    assert [v['method'] for v in (high, lower, close, lift)] == [
        'move_to', 'move_to', 'set_gripper', 'move_to']
    assert [v['kwargs']['xyz'] for v in (high, lower, lift)] == [
        [*pose[:2], 0.811 + 0.07], pose, [*pose[:2], pose[2] + 0.10]]
    assert all(v['kwargs']['yaw'] == yaw for v in (high, lower, lift))
    return dict(gp2=pose, yaw2=yaw)


def archived_pepper_grasp_bindings(case, messages):
    """Recover exact arguments from the original pepper observation and forecast."""
    assert case['case_id'] == 'native_ds_v14_7upgrade_classify_objects_by_language_ID2_C_01_20261110_a2__f005'
    proof = case['historical_pepper_grasp_bindings']
    consumer = case.get('successful_consumer') or case['consumer']
    assert proof == dict(source_request=consumer['request'], source_plan=case['files']['plan.json'],
                         tool_call_id='call_00_g0efbf2pbr5afbaed33ridui')
    for ref in (proof['source_request'], proof['source_plan']):
        data = Path(ref['path']).read_bytes()
        assert len(data) == ref.get('bytes', ref.get('byte_size'))
        assert hashlib.sha256(data).hexdigest() == ref['sha256']
    plan = json.loads(Path(proof['source_plan']['path']).read_text())
    assert plan['snapshot_hash'] == case['snapshot_hash'] and case['forecast_id'] == 'f005'
    binding, = [item for item in case['historical_forecast_context']['bindings']
                if item['call_id'] == proof['tool_call_id'] and item['target']]
    assert (binding['forecast_id'], binding['name'], binding['line']) == ('f005', 'f3', 15)
    found = False
    for message in messages:
        for call in message.get('tool_calls', []):
            if call['function']['name'] != 'python':
                continue
            code = python_code(call, messages)
            if call['id'] == proof['tool_call_id']:
                assert not found and code is not None
                assert hashlib.sha256(code.encode()).hexdigest() == (
                    '2b75d10a116d047c2f04e4a78d0fc115febec6cabfe2c468482a24648a64c4f5')
                found = True
            elif found and code is not None:
                tree = parse_source_code(code, call['id'], messages)
                if tree is not None:
                    writes = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                              and isinstance(node.ctx, (ast.Store, ast.Del))}
                    assert not (writes & {'gp2', 'gy2'})
    assert found
    reply = source_tool_reply(proof['tool_call_id'], messages)
    assert isinstance(reply.get('cell'), int) and not reply.get('exception') and not reply.get('error')
    observed = [line.split() for line in reply['stdout'].splitlines() if line.startswith('wrist pepper True (')]
    fields, = observed
    x, y, z = (float(v.strip('(),')) for v in fields[3:6])
    top, yaw = float(fields[6]), float(fields[8])
    assert all(math.isfinite(v) for v in (x,y,z,top,yaw))
    lower, close, lift, *_ = plan['calls']['calls']
    assert [v['method'] for v in (lower,close,lift)] == ['move_to','set_gripper','move_to']
    assert [v['kwargs']['gripper'] for v in (lower,close,lift)] == [-1,1,1]
    assert all(v['kwargs']['arm'] == 'left' for v in (lower,close,lift))
    pose = lower['kwargs']['xyz']
    assert pose[:2] == [x,y] and math.isclose(pose[2], max(.780,top-.018), rel_tol=0, abs_tol=1e-12)
    assert all(v['kwargs']['yaw'] == yaw for v in (lower,lift))
    assert lift['kwargs']['xyz'][:2] == pose[:2]
    assert math.isclose(lift['kwargs']['xyz'][2],pose[2]+.07,rel_tol=0,abs_tol=1e-12)
    assert f"gp2 {[round(v,4) for v in pose]} yaw {round(yaw,1)}" in reply['stdout'].splitlines()
    return dict(gp2=pose,gy2=yaw)


def restore_archived_digit_unprojection(case, messages, namespace):
    """Restore one source-proved pure camera helper without running its archived cell."""
    consumer = case.get("successful_consumer") or case["consumer"]
    request = Path(consumer["request"]["path"]).read_bytes()
    assert hashlib.sha256(request).hexdigest() == consumer["request"]["sha256"] == (
        "444c18a39e9ffb4030b2c7ca07178cb1f7d2b527bfea3e462a9dc60a05f6c2b3"
    )
    expected = {
        "campos": "b9acec26b6353a5a6e5fcf90801774e180580b41f644d0b747bd7a159a3dfcba",
        "Rw": "a008bfb858aa7b35bf35cb90e0273dcaf8dca9de32da099e65eceda47b6ef05b",
        "ax": "6d32bf2af899a47806b84ad7c1ed6cedd2a32a2296b40e7baa394dedea325d98",
        "ay": "82f29273dc9424566a74d2b1aa17a989887d367a76e985b44b89a8451ffa7eee",
        "az": "96c1acd4caa12e3ff7e7ef47157cc0f8cada55b96edf086b2a44392f4a97a0e4",
        "FOC": "45497baed8f9fe7ea2e6ba8b6fd76b044f561f39587b17e869e17dbe5e4e8ce0",
        "unproj": "fd07a345b93283fc5c4db90efa9e2384b636fd3ac6fbb6a51ba98c02b5ada076",
    }
    definitions = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            if call["id"] not in {"call_00_192sknlh91pcfbknup67bc1l",
                                  "call_00_2pax2cmu6wws997kqbvf3r9z", "call_00_v5iqs5n0fqwloy0hf7365xs8"}:
                continue
            code = python_code(call, messages)
            reply = source_tool_reply(call["id"], messages)
            assert reply and "stdout" in reply and not reply.get("exception") and not reply.get("error")
            for node in parse_source_code(code, call["id"], messages).body:
                digest = hashlib.sha256(ast.get_source_segment(code, node).encode()).hexdigest()
                for name, fingerprint in expected.items():
                    if digest == fingerprint:
                        assert name not in definitions
                        definitions[name] = node
    assert set(definitions) == set(expected)
    for name in ("campos", "Rw"):
        node = definitions[name]
        namespace[name] = np.array(ast.literal_eval(node.value.args[0]))
    for i, name in enumerate(("ax", "ay", "az")):
        namespace[name] = namespace["Rw"][:, i]
    namespace["FOC"] = ast.literal_eval(definitions["FOC"].value)
    assert restore_function(definitions["unproj"], namespace)
    return set(expected)


def restore_archived_toolbox_move(case, messages, namespace):
    """Restore a source-defined callable whose default used the SDK's closed-gripper constant."""
    if case.get("case_id") != "native_ds_REC1_store_tools_in_toolbox_REC1_C_01_20261110_eng2__f004":
        return False
    consumer = case.get("successful_consumer") or case["consumer"]
    assert case["forecast_id"] == "f004"
    ref = consumer["request"]
    assert hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() == ref["sha256"] == (
        "5ed551b28db7e172d377d5da0e5e05a2cc6df167975761e62c7451737440515a")
    source = Path("./runs/caches"
                  "PyRUA-Lean-REC-7c36065-20261110/src/pyrualean/robodojo.py")
    sdk = source.read_bytes()
    assert hashlib.sha256(sdk).hexdigest() == "6de869dab5a4caa8a8c40dcf35bf145e02eb2756b2d45cb36ad55cff452ec0d8"
    close, = [ast.literal_eval(n.value) for n in ast.walk(ast.parse(sdk))
              if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "CLOSE"]
    assert type(close) is int and close == 1
    robo = namespace["robo"]
    assert robo is None or robo.CLOSE == close
    call_id = "call_00_rpxugt5fg0qp0jt1r7i7fzuw"
    call, = [c for message in messages for c in message.get("tool_calls", []) if c["id"] == call_id]
    code = python_code(call, messages)
    assert hashlib.sha256(code.encode()).hexdigest() == "d8f0932e535ff303ff7dda050532c167b2f309d851dd10d2638c1d3ea7709ec9"
    reply = source_tool_reply(call_id, messages)
    assert reply["cell"] == 31 and not reply.get("exception") and not reply.get("error")
    node, = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "mv"]
    default = node.args.defaults[1]
    assert ast.dump(default) == ast.dump(ast.parse("robo.CLOSE", mode="eval").body)
    node.args.defaults[1] = ast.copy_location(ast.Constant(close), default)
    assert restore_function(node, namespace)
    return True


def restore_archived_blue_button(case, messages, namespace):
    """Restore the blue button's original wrist-bound descent variables."""
    if case.get("case_id") != "native_ds_v14_7upgrade_press_by_number_ID2_C_01_20261110__f002":
        return set()
    import re

    consumer = case.get("successful_consumer") or case["consumer"]
    plan_ref = case["files"]["plan.json"]
    for ref, expected in (
        (consumer["request"], "ad93dc387f94f2800dae600d03783eb12c5091605b48617ca9a1d11f11ab074c"),
        (plan_ref, "632819fd3c852b2dfc29c39a75277aa34a9071d41bed4fe5c6668b2d2fea6f6d"),
    ):
        data = Path(ref["path"]).read_bytes()
        assert len(data) == ref.get("bytes", ref.get("byte_size"))
        assert hashlib.sha256(data).hexdigest() == ref["sha256"] == expected
    plan = json.loads(Path(plan_ref["path"]).read_text())
    assert case["forecast_id"] == "f002" and plan["snapshot_hash"] == case["snapshot_hash"]
    call_id = "call_00_5k9pchgy9zkoviqjftub0h08"
    call, = [c for m in messages for c in m.get("tool_calls", []) if c["id"] == call_id]
    code = python_code(call, messages)
    assert hashlib.sha256(code.encode()).hexdigest() == (
        "ddd10fe15113fb0ba6ef74b990693125924ca5c75318918295649485c82e57db"
    )
    reply = source_tool_reply(call_id, messages)
    assert reply["cell"] == 6 and not reply.get("exception") and not reply.get("error")
    assert "cam_head_SYNTHETIC_f002" in reply["images"]
    observed, printed = reply["stdout"].splitlines()[1:3]
    match = re.fullmatch(r"blue from wrist True (\([^)]*\)) (\S+) .*", observed)
    assert match
    center, top = match.groups()
    x, y, _ = ast.literal_eval(center)
    z = float(top) - 0.021 + 0.013 - 1e-9
    assert printed == f"blue_xy {(x, y)} blue_down {z}"
    lower, retreat, hold = plan["calls"]["calls"]
    assert [c["method"] for c in (lower, retreat, hold)] == ["move_to", "move_to", "hold_last_target"]
    assert all(c["kwargs"]["arm"] == "right" and c["kwargs"]["gripper"] == 1 for c in (lower, retreat))
    assert lower["kwargs"]["xyz"] == [x, y, z] and retreat["kwargs"]["xyz"] == [x, y, z + .055]
    namespace.update(blue_xy=(x, y), blue_down=z)
    return {"blue_xy", "blue_down"}


def restore_archived_star_grasp(case, messages, namespace):
    """Rebind the archived purple-star wrist observation and approach."""
    if case.get("case_id") != "native_ds_v14_5oodC_049_play_stacking_toy_B1_C_01_fbe8125_nr2__f006":
        return set()
    import re
    from types import SimpleNamespace

    consumer = case.get("successful_consumer") or case["consumer"]
    plan_ref = case["files"]["plan.json"]
    for ref, expected in (
        (consumer["request"], "4076b3ce35d1ec6705cadc701153995621e368b10edcee74ed3e47faa2691aa1"),
        (plan_ref, "09d79ed183203fcd170f7ce6c78b8c41f94cd61a2492e5c4a9bc8e26b04f4cb1"),
    ):
        data = Path(ref["path"]).read_bytes()
        assert len(data) == ref.get("bytes", ref.get("byte_size"))
        assert hashlib.sha256(data).hexdigest() == ref["sha256"] == expected
    plan = json.loads(Path(plan_ref["path"]).read_text())
    assert case["forecast_id"] == "f006" and plan["snapshot_hash"] == case["snapshot_hash"]
    call_id = "call_00_u8fKMN71MrnzwEmVqHs56145"
    call, = [c for m in messages for c in m.get("tool_calls", []) if c["id"] == call_id]
    code = python_code(call, messages)
    assert hashlib.sha256(code.encode()).hexdigest() == (
        "271160270e847ba8e119729791192ec050183d3fd7b94cfa132a55696de38b46"
    )
    reply = source_tool_reply(call_id, messages)
    assert reply["cell"] == 66 and not reply.get("exception") and not reply.get("error")
    assert "cam_head_SYNTHETIC_f006" in reply["images"]
    observed, = [line for line in reply["stdout"].splitlines() if line.startswith("loc ")]
    match = re.fullmatch(r"loc \(array\((\[[^]]+\])\), (\S+), (\S+), (\d+), None\)", observed)
    assert match
    center, top, yaw, views = match.groups()
    xyz = tuple(ast.literal_eval(center))
    top_z = float(top)
    assert len(xyz) == 3 and top_z - .016 < .7815
    approach = [xyz[0], xyz[1], max(top_z - .016, .7815)]
    lower, close, lift, *_ = plan["calls"]["calls"]
    assert [entry["method"] for entry in (lower, close, lift)] == ["move_to", "set_gripper", "move_to"]
    assert all(entry["kwargs"]["arm"] == "right" for entry in (lower, close, lift))
    assert lower["kwargs"]["xyz"] == approach and lift["kwargs"]["xyz"] == [*approach[:2], .865]
    namespace.update(gpx=approach, o=SimpleNamespace(found=True, center_xyz=xyz, top_z=top_z,
                                                     grasp_yaw=float(yaw), views=int(views), note=None))
    return {"gpx", "o"}


def restore_archived_push_t_pad(case, messages, namespace):
    """Recover the pad point cloud state from the original REC wrist image."""
    if case.get("case_id") != "native_ds_REC1_push_T_REC4_C_01_20261110__f007":
        return set()
    from PIL import Image
    from scipy.spatial import cKDTree

    consumer = case.get("successful_consumer") or case["consumer"]
    for ref, expected in (
        (consumer["request"], "1aedd0bd0043643841066fc631bd7c082767ce771d69dbd361fd1f4f687e417e"),
        (case["files"]["plan.json"], "db83a75d3dba8c27f7a305b851cbace01a6b0209a2b766b2e1dd64a1bc1bdd20"),
    ):
        raw = Path(ref["path"]).read_bytes()
        assert len(raw) == ref.get("bytes", ref.get("byte_size"))
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"] == expected
    assert case["forecast_id"] == "f007"
    assert case["snapshot_hash"] == "ffb5fd6b372a61fe9090b9654563f240c3b47a0b49c3ede9ff577c273fe3ad18"
    source_image = messages[38]["content"]
    assert source_image[0]["text"].startswith("Images returned by tool call call_00_18xb4ivwkrdp82zaxhs0omv9 ")
    ref = source_image[2]
    raw = Path(ref["path"]).read_bytes()
    assert ref["type"] == "image_ref" and len(raw) == ref["bytes"]
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"] == (
        "f1f3142a0b7127d4a11d7074f2d8c61d79c27feb2bc02529c0193ec5950e13a6"
    )
    from io import BytesIO
    with Image.open(BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=float)
    assert rgb.shape == (480, 640, 3)
    meta_reply = source_tool_reply("call_00_kmo8io2i91hec84isj0q65s5", messages)
    assert not meta_reply.get("exception") and not meta_reply.get("error")
    meta = ast.literal_eval(meta_reply["stdout"])
    extrinsic = np.array(meta["extrinsic_matrix"])
    local = dict(np=np, K=np.array(meta["intrinsic_matrix"]), Rw=extrinsic[:3,:3], C=extrinsic[:3,3])
    for index, name, expected in (
        (47, "largest_cc", "99ef55b0551d395f27163149a8406b45d95aca5e66bfc87dd2bf4088f7bb3aa8"),
        (51, "project2", "0a34f1dc5320c66fad749b3f1d993bb0ac7871cc9f37772eab793c3490e5adcd"),
    ):
        call, = messages[index]["tool_calls"]
        code = python_code(call, messages)
        assert hashlib.sha256(code.encode()).hexdigest() == expected
        node, = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == name]
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<archived_pad_projection>", "exec"), local)
    intensity = rgb.mean(axis=2)
    mask = (np.ptp(rgb, axis=2) < 20) & (intensity > 110) & (intensity < 205)
    pixels = np.array(local["largest_cc"](mask)[1])
    assert pixels.shape == (10651, 2)
    assert np.array_equal(pixels.min(axis=0), [23, 280]) and np.array_equal(pixels.max(axis=0), [165, 470])
    pad = local["project2"](pixels, .765, True)[:, :2]
    assert np.array_equal([*pad.min(axis=0), *pad.max(axis=0)],
                          [-.44668778388881797, -.29013247190584024, -.35364323601459835, -.21967165465571978])
    center = pad.mean(axis=0)
    assert np.array_equal(np.round(center, 8), [-.39459602, -.24606516])
    indices = np.random.RandomState(0).choice(len(pad), 4000, replace=False)
    namespace.update(Cp=center, tree=cKDTree(pad[indices]))
    return {"Cp", "tree"}


def restore_archived_grasp_arguments(case, messages, namespace):
    """Recover the measured or literal approach arguments for archived grasps."""
    records = {
        "native_ds_REC1_build_tower_REC4_C_01_20261110_eng1__f005": (
            "f005", "7360e1ee8c56272cc80e8304efdef4e767b9037ad41d2011e4056d9e0cb0502e",
            "e97d9e492c7457f6ee8dadcefd4f01a02a643ff20cf2eab55f01f109484a48ff",
            "call_00_jd9t024x7bw16tvzv7bgnx3c", "09c6f8a688d34179bd01e93d7313fae44d5fa082eb4bad5ca313b6581dbd24f5",
            45, "gp",
        ),
        "native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f009": (
            "f009", "5b281b4448ef99fe449edc545d7a6bfe1bccf27613ce0492e57da6db07047272",
            "9c9a88ecb56a6d47530c8025861e58c4463d1c29544ee3cbd1c2ce0da60c2410",
            "call_00_ihr0siwdgrzam84lrwr0hcei", "6d9d15b441e232167fea0d1348f4ff1c7d4c72230ec68ce58709a676573e7e05",
            36, "gpR",
        ),
    }
    records["native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f006"] = (
        "f006", "7efea3eae0af649d86671e4b48b7370997491639646daf1dbdf22b54865b563f",
        "ade33cc302c08d78aad484e002653c1d6d3ea782965eea0195ae19cb98123c8d",
        "call_00_x60uhnr2zyvqf4c32e7pprqu", "58c50011fe5d15f575cf2ac12d4d4fe1606b527a8993b4942f51204773c5f511",
        21, "gpP",
    )
    records["native_ds_v14_6repair_arrange_largest_number_S5_C_01_fbe8125__f016"] = (
        "f016", "ade33a74acade746ce555e1dc83bfb7afcd1593ffb7933429db83b58e0191138",
        "377bee04f1e9c2d3090c21fe205649996688b351f83a14a8dad92799ff1fd6e2",
        "call_00_78jelya0p0l2wkjcev8b5ho6", "1f17a6886b1bdfaedd881872ddc1c2fa71d835ff0230413855b32c9b12cda998",
        78, "o5b",
    )
    records["native_ds_v14_5oodC_202_stack_bowls_S5_C_01_fbe8125__f002"] = (
        "f002", "571fd7b14f1419007bbd3ef13de0b1d5f628c261b55f72ea19c1a36cd316a63f",
        "bc8cb38f93be9f82cbfffee98b09627ace6cdb03f132b0f819e01946627edff7",
        "call_00_dldnqpm6muvofysjxt5ic59j", "e885bde3d1488a333ab6bd60563c39a4a23089d64bad42e4c2110c41ceb9b041",
        18, "grip2",
    )
    point_records = {
        "native_ds_v14_5b07_114_stack_bowls_ID5_C_01_fbe8125_a2__f001": (
            "f001", "5541b936c2c3c123ba39fa7bd2e0acd6e314f37188a13a689383a0473bfb4530",
            "e0b255aa26bd274bc7b654b1764224990bf6d9f1ed8b5cbdf2798a976eb1f661",
            "call_00_jlcpxr546n072nze9lmzhavx", "186f5d4954a0100f3eb01d1e312dd55533e8c14a0c396035580315f8884d7fe4",
            12, "bowl_center", "left",
        ),
        "native_ds_v14_5oodC_147_build_tower_S4_C_01_fbe8125_nr3__f003": (
            "f003", "101d6c3f96765a6648a4fd142b43f4eaecaf40c03615b2f864982be631440b6e",
            "3ec1d4083dd43e15f296ac696487e943a2c3929670beba42ee6ddbaf33cd91c0",
            "call_00_cxo5bvflg3e2jjlwhnkhfmrr", "27dce35595194d281c2de014d34cb2a9fe2c1cd0b1dea2ed0462a0d578fc70fc",
            15, "tower_wrist", "left",
        ),
        "native_ds_v14_5oodC_150_cover_blocks_S4_C_01_fbe8125__f001": (
            "f001", "66e89cff7b4e4f20dd3725261658d6b71a77c39252787e66c6a3607117759cb9",
            "5ca40ba8155a9a8aab8b5d07a7a209d6d2822feef40675850bed71d21ac19d25",
            "call_00_r2eqnvu99qonz5obf1had1oq", "c44518dfed875c7b6dd34827df597fa17f6cefb4ec26a8e156d23681c4340ffb",
            4, "cup_wrist", "left",
        ),
        "native_ds_v14_6repair_mirror_pair_layout_B1_C_01_fbe8125__f001": (
            "f001", "abc25029fe1007ac1619c018342cbd3b314ed234982c232b5b01c1ad60816ba9",
            "4de6bc9153411a4a7f406122e2fdd32a4aa3080ebc1db45193382302fe9430a9",
            "call_00_h4w1sa2plitumhzi4040cnnq", "95aa326bd52f5827d9139418e627ff186afdcf82b358386222107dda58e60926",
            21, "mirror_literal", "right",
        ),
        "native_ds_v14_5oodC_039_stack_bowls_S1_C_01_fbe8125__f010": (
            "f010", "64fd952043522b1c83fc09c12489f9515f68d0d7f9b5d602653fcf6f7b3d0674",
            "f264e150552c857ace017106a26c893d15e40bf0690577b3aa5c7c8b7a95411f",
            "call_00_9uof1tz60gaexe6s6uidw5s8", "6b60db8ce6fba60849ff26086edf50d7e25db0b97efbd2b3f1a250282dab7964",
            65, "bowl_literal", "left",
        ),
    }
    point_record = point_records.get(case.get("case_id"))
    record = point_record or records.get(case.get("case_id"))
    if record is None:
        return set()
    forecast, request_sha, plan_sha, call_id, code_sha, cell, pose_name, *arms = record
    consumer = case.get("successful_consumer") or case["consumer"]
    for ref, expected in ((consumer["request"], request_sha), (case["files"]["plan.json"], plan_sha)):
        data = Path(ref["path"]).read_bytes()
        assert len(data) == ref.get("bytes", ref.get("byte_size"))
        assert hashlib.sha256(data).hexdigest() == ref["sha256"] == expected
    plan = json.loads(Path(case["files"]["plan.json"]["path"]).read_text())
    assert plan["snapshot_hash"] == case["snapshot_hash"] and case["forecast_id"] == forecast
    lower, close, lift, *_ = plan["calls"]["calls"]
    assert [entry["method"] for entry in (lower, close, lift)] == ["move_to", "set_gripper", "move_to"]
    assert [entry["kwargs"]["gripper"] for entry in (lower, close, lift)] == [-1, 1, 1]
    arm = arms[0] if arms else ("left" if pose_name == "grip2" else "right")
    assert all(entry["kwargs"]["arm"] == arm for entry in (lower, close, lift))
    call, = [call for msg in messages for call in msg.get("tool_calls", []) if call["id"] == call_id]
    code = python_code(call, messages)
    assert hashlib.sha256(code.encode()).hexdigest() == code_sha
    reply = source_tool_reply(call_id, messages)
    assert reply["cell"] == cell and not reply.get("exception") and not reply.get("error")
    assert f"cam_head_SYNTHETIC_{forecast}" in reply["images"]
    pose, yaw = lower["kwargs"]["xyz"], lower["kwargs"].get("yaw")
    assert lift["kwargs"]["xyz"][:2] == pose[:2]
    if point_record:
        import re

        lines = reply["stdout"].splitlines()
        extra = {}
        if pose_name == "bowl_center":
            _, measurement, printed, *_ = lines
            match = re.fullmatch(r"True (\([^)]*\)) (\S+) (\S+) .*", measurement)
            center, _, height = match.groups()
            expected = [*ast.literal_eval(center)[:2], .765+float(height)*.5]
            assert printed == f"gp {expected}"
            rise = .10
        elif pose_name == "tower_wrist":
            measured, = [line for line in lines if line.startswith("using ")]
            gx, gy, topz = map(float, measured.split()[1:])
            expected = [gx, gy, topz-.017]
            extra = dict(gx=gx, gy=gy, topz=topz)
            rise = .07
        elif pose_name == "cup_wrist":
            measured, = [line for line in lines if line.startswith("ObjectSight(")]
            match = re.match(r"ObjectSight\(found=True, center_xyz=(\([^)]*\)), top_z=(\S+?),", measured)
            center, topz = match.groups()
            expected = [*ast.literal_eval(center)[:2], float(topz)-.022]
            assert f"gp {[round(v,4) for v in expected]}" in lines
            rise = .07
        elif pose_name == "mirror_literal":
            expected = [.4374,-.1935,.783]
            assert lines[0] == "rotate True 64.9 None"
            rise = .07
        else:
            assert pose_name == "bowl_literal"
            expected = [-.3324-.0715,-.0414,.818]
            assert f"gp {np.round(expected,4)}" in lines
            rise = .06
        assert pose == expected and lift["kwargs"]["xyz"][2] == expected[2]+rise
        values = dict(gp=expected, **extra)
    elif pose_name == "gp":
        assert pose == [.1868, -.1021, .8051-.018] and yaw == 17.4
        assert lift["kwargs"]["xyz"][2] == pose[2]+.10 and lift["kwargs"]["yaw"] == yaw
        # Native Python executes the import on line 1 before the recorded error on line 19.
        numpy_call = "call_00_ff6rb397d4fonuurq39ehmmx"
        imp, = [c for msg in messages for c in msg.get("tool_calls", []) if c["id"] == numpy_call]
        prefix = python_code(imp, messages)
        assert hashlib.sha256(prefix.encode()).hexdigest() == (
            "34bc348a928c8874cf933bcb2d03d3a8a79dc7d30bc17cabb999e41155b1d8a9")
        before_error = source_tool_reply(numpy_call, messages)
        assert before_error["cell"] == 4 and 'File "<cell 4>", line 19, in <module>' in before_error["exception"]
        assert "np" not in namespace or namespace["np"] is np
        values = {"gp": pose, "np": np}
    elif pose_name == "o5b":
        import re
        from types import SimpleNamespace

        line, = [line for line in reply["stdout"].splitlines() if line.startswith("locate True [")]
        match = re.fullmatch(
            r"locate True (\[[^\]]+\]) top (\S+) L (\S+) W (\S+) gyaw (\S+) v (\d+) (.+) (\(\d+, \d+\))",
            line,
        )
        center, top, length, width, observed_yaw, views, note, centroid = match.groups()
        center = tuple(ast.literal_eval(center))
        assert pose == [*center[:2], .7815] and yaw == float(observed_yaw)
        assert lift["kwargs"]["xyz"][2] == .870 and lift["kwargs"]["yaw"] == yaw
        values = {"o5b": SimpleNamespace(found=True, center_xyz=center, top_z=float(top),
                   length_m=float(length), width_m=float(width), grasp_yaw=yaw, views=int(views),
                   note=note, centroid=ast.literal_eval(centroid))}
    elif pose_name == "grip2":
        definitions = (
            ("call_00_d0vv7zleikty8dz24ibbna12", 13,
             "a879dd6958e73acce2a950d5c55488be80fc982bb4d39ccf5f9fb71388117751"),
            ("call_00_mue5rxeunluegqmmp3zrfhku", 15,
             "b937d3d65bf736d7d0d6d25c55f243594f2727c85b52065a48825945cc34bec9"),
        )
        evidence = {}
        for key, expected_cell, digest in definitions:
            origin, = [c for m in messages for c in m.get("tool_calls", []) if c["id"] == key]
            original_code = python_code(origin, messages)
            assert hashlib.sha256(original_code.encode()).hexdigest() == digest
            source_reply = source_tool_reply(key, messages)
            assert source_reply["cell"] == expected_cell and not source_reply.get("exception") and not source_reply.get("error")
            evidence[key] = source_reply
        direction = np.array([-.358,-.933])
        direction /= np.linalg.norm(direction)
        grip = np.array([-.1762,-.1267]) + .0815*direction
        assert yaw == float(np.degrees(np.arctan2(direction[1],direction[0])))
        assert pose == [*grip,.818] and lift["kwargs"]["xyz"][2] == .818+.06
        assert "yaw" not in lift["kwargs"]
        assert f"grip2 {np.round(grip,4)} yaw {yaw}" in evidence[definitions[0][0]]["stdout"].splitlines()
        values = {"grip2": grip, "yaw2": yaw, "u2": direction}
    elif pose_name == "gpP":
        from types import SimpleNamespace

        line, = [line for line in reply["stdout"].splitlines() if line.startswith("wrist purple True (")]
        fields = line.split()
        center = tuple(float(value.strip("(),")) for value in fields[3:6])
        top, observed_yaw = float(fields[6]), float(fields[8])
        assert pose == [*center[:2], top-.016] and yaw == observed_yaw
        assert lift["kwargs"]["xyz"][2] == pose[2]+.07 and "yaw" not in lift["kwargs"]
        assert f"gpP {np.round(pose,4)}" in reply["stdout"].splitlines()
        # Use only the recorded wrist fields. The original sealed first reply reads grasp_yaw.
        sight = SimpleNamespace(found=True, center_xyz=center, top_z=top, height_m=float(fields[7]),
                                grasp_yaw=yaw, views=int(fields[9]), score=float(fields[12]), note=None,
                                centroid=tuple(int(value.strip("(),")) for value in fields[10:12]))
        values = {"gpP": pose, "oPw": sight}
    else:
        line, = [line for line in reply["stdout"].splitlines() if line.startswith("wrist red True (")]
        fields = line.split()
        assert pose == [float(fields[3].strip("(,")), float(fields[4].strip(",")), .783]
        assert yaw == float(fields[8]) and lift["kwargs"]["xyz"][2] == pose[2]+.07
        assert "yaw" not in lift["kwargs"]
        assert f"gpR {np.round(pose,4)} yaw {yaw}" in reply["stdout"].splitlines()
        values = {"gpR": pose, "yawR": yaw}
    seen = False
    for message in messages:
        for other in message.get("tool_calls", []):
            if other["id"] == call_id:
                seen = True
                continue
            if not seen or other["function"]["name"] != "python":
                continue
            later = python_code(other, messages)
            tree = parse_source_code(later, other["id"], messages) if later is not None else None
            if tree is not None:
                writes = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                          and isinstance(node.ctx, (ast.Store, ast.Del))}
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        writes.update(import_bindings(node))
                assert not writes.intersection(values)
    namespace.update(values)
    return set(values)


def context(toolkit,case,condition_frames):
    from pyrualean_forecast.native_forecast import Forecast,ForecastCall,ForecastRequest
    c=case;consumer=c.get('successful_consumer')or c['consumer']
    messages=json.loads(Path(consumer['request']['path']).read_text())['request']['messages']
    bound=[];unavailable=set(); forecast_names=[];source_cells=0;skipped_writes=[];rejected_arguments=[];restored_imports=[]
    archive=case.get('historical_forecast_context')
    archive_used=[]; shadowed_calls=[]; syntax_rejections=[]; restored_masks=[]
    if archive:
        try:
            from .replay_forecasts_v1 import restore as restore_forecast,verify as verify_forecast
        except ImportError:
            from replay_forecasts_v1 import restore as restore_forecast,verify as verify_forecast
        for item in archive['references']:verify_forecast(item)
    for mi,m in enumerate(messages):
        for call in m.get('tool_calls',[]):
            if call['function']['name']!='python':continue
            code=python_code(call,messages)
            if code is None:
                rejected_arguments.append(call['id']);continue
            source_cells+=1
            if case.get('stratum') == 'REC':
                reply = source_tool_reply(call.get('id'), messages)
                if reply is not None and reply.get('commands_executed') is False:
                    from pyrualean_forecast.rec_protocol import OBSERVATION_TEXT, TAKEOVER_TEXT
                    prefix = OBSERVATION_TEXT.split('{done}', 1)[0]
                    text = reply.get('text')
                    if isinstance(text, str) and (text.startswith(prefix) or text == TAKEOVER_TEXT):
                        # A frozen protocol already binds the historical message count.
                        # The REC observation dispatcher ran no Python from this message.
                        shadowed_calls.append(call.get('id'))
                        continue
            tree = parse_source_code(code, call.get('id'), messages)
            if tree is None:
                syntax_rejections.append(call.get('id'))
                continue
            for node in tree.body:
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    names=import_bindings(node)
                    if restore_import(node,call.get('id'),messages,toolkit._globals):
                        bound[:]=sorted(set(bound)|set(names));unavailable-=set(names)
                        restored_imports.append(dict(call_id=call.get('id'),line=node.lineno,
                                                     statement=ast.unparse(node),bindings=names))
                    else:
                        for name in names:toolkit._globals.pop(name,None)
                        unavailable.update(names);bound[:]=[n for n in bound if n not in names]
                    continue
                if isinstance(node,ast.With):
                    for item in node.items:
                        if isinstance(item.context_expr,ast.Call) and isinstance(item.context_expr.func,ast.Attribute) and item.context_expr.func.attr=='forecast' and isinstance(item.optional_vars,ast.Name):forecast_names.append(item.optional_vars.id)
                if isinstance(node,ast.FunctionDef):
                    if restore_function(node,toolkit._globals):
                        if node.name not in bound:bound.append(node.name)
                        unavailable.discard(node.name)
                    else:
                        unavailable.add(node.name);toolkit._globals.pop(node.name,None)
                    continue
                if not isinstance(node,(ast.Assign,ast.AnnAssign)):
                    invalidated=invalidate_skipped_writes(node,toolkit._globals,bound,unavailable)
                    if invalidated:skipped_writes.append(dict(cell=source_cells,line=node.lineno,kind=type(node).__name__,names=invalidated))
                    if archive:
                        matches=[x for x in archive['bindings'] if x['call_id']==call['id']
                                 and x.get('host_line',x['line'])==node.lineno]
                        for item in matches:
                            obj=restore_forecast(item,condition_frames)
                            if item['name'] is not None:
                                toolkit._globals[item['name']]=obj
                                unavailable.discard(item['name'])
                                if item['name'] not in bound:bound.append(item['name'])
                            archive_used.append(item)
                    continue
                if isinstance(node.value, ast.Lambda):
                    reply = source_tool_reply(call.get("id"), messages) if call.get("id") else None
                    name = restore_colour_mask(node, reply, toolkit._globals)
                    if name is not None:
                        bound[:] = sorted(set(bound) | {name})
                        unavailable.discard(name)
                        restored_masks.append(dict(name=name, call_id=call["id"], line=node.lineno,
                                                   statement=ast.unparse(node)))
                        continue
                assigned={n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
                # Preserve only source expressions whose value is independent of
                # simulator/tool side effects; unresolved bindings are explicit.
                safe=not any(isinstance(n,(ast.Call,ast.Attribute,ast.Subscript,ast.NamedExpr,ast.Lambda,ast.ListComp,ast.DictComp,ast.GeneratorExp)) for n in ast.walk(node.value))
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                safe=safe and all(isinstance(n,(ast.Name,ast.Store,ast.Tuple,ast.List)) for target in targets for n in ast.walk(target))
                if safe:
                    loads={n.id for n in ast.walk(node.value) if isinstance(n,ast.Name)}
                    safe=loads<=set(bound)&set(toolkit._globals)
                if (not safe and len(targets) == 1 and isinstance(targets[0], ast.Name)
                        and "dict" not in unavailable and "dict" not in toolkit._globals):
                    literal = literal_keyword_dict(node.value, toolkit._globals)
                    reply = source_tool_reply(call.get('id'), messages) if literal is not None and call.get('id') else None
                    if (literal is not None and reply and type(reply.get("cell")) is int
                            and "stdout" in reply and not reply.get("exception") and not reply.get("error")
                            and reply.get("commands_executed") is not False):
                        toolkit._globals[targets[0].id] = literal
                        bound[:]=sorted(set(bound)|assigned);unavailable-=assigned
                        continue
                if safe:
                    exec(compile(ast.Module(body=[node],type_ignores=[]),'<source_pure_assignment>','exec'),toolkit._globals)
                    bound[:]=sorted(set(bound)|assigned);unavailable-=assigned
                else:
                    invalidate_skipped_writes(node,toolkit._globals,bound,unavailable)
    if archive:
        assert archive_used==archive['bindings'],'Not every frozen forecast binding matched the source program'
    else:
        result=json.loads((Path(c['directory'])/'result.json').read_text())
        obj=ForecastRequest.__new__(ForecastRequest)
        attrs={f.name:result[f.name] for f in dataclasses.fields(Forecast)}
        attrs['calls']=tuple(ForecastCall(**v) for v in attrs['calls'])
        attrs['timestamps_s']=tuple(attrs['timestamps_s']);attrs['images']=tuple(attrs['images'])
        obj.result=Forecast(**attrs);obj._frames=dict(np.load(condition_frames))
        # An earlier object assigned to the same name was overwritten in the
        # original Python session. Distinct surviving names remain a hard gap.
        forecast_name=target_forecast_name(forecast_names,c['forecast_id'])
        toolkit._globals[forecast_name]=obj
    if case.get("case_id") == "native_ds_v14_6repair_arrange_largest_number_S2_C_01_fbe8125_ir1__f014":
        recovered = restore_archived_digit_unprojection(case, messages, toolkit._globals)
        bound = sorted(set(bound) | recovered)
        unavailable -= recovered
    if restore_archived_toolbox_move(case, messages, toolkit._globals):
        bound = sorted(set(bound) | {"mv"})
        unavailable.discard("mv")
    recovered_grasp_arguments = restore_archived_grasp_arguments(case, messages, toolkit._globals)
    recovered_grasp_arguments |= restore_archived_blue_button(case, messages, toolkit._globals)
    recovered_grasp_arguments |= restore_archived_star_grasp(case, messages, toolkit._globals)
    recovered_grasp_arguments |= restore_archived_push_t_pad(case, messages, toolkit._globals)
    if recovered_grasp_arguments:
        bound = sorted(set(bound) | recovered_grasp_arguments)
        unavailable -= recovered_grasp_arguments
    if case.get('historical_printed_forecast_pose'):
        name,value=printed_forecast_pose(case,messages)
        toolkit._globals[name]=value
        unavailable.discard(name)
        if name not in bound:bound.append(name)
    if case.get('historical_bowl_rim_bindings'):
        recovered = archived_bowl_rim_bindings(case, messages)
        toolkit._globals.update(recovered)
        unavailable.difference_update(recovered)
        bound.extend(recovered)
    if case.get('historical_pepper_grasp_bindings'):
        recovered = archived_pepper_grasp_bindings(case, messages)
        toolkit._globals.update(recovered)
        unavailable.difference_update(recovered)
        bound.extend(recovered)
    toolkit._cell_index=source_cells
    return dict(**({'restored_colour_masks': restored_masks} if restored_masks else {}),
restored_pure_bindings=sorted(set(bound)),forecast_bindings=forecast_names,source_cells=source_cells,unresolved_bindings=sorted(unavailable),skipped_statement_writes=skipped_writes,
        historical_forecast_context=archive,history_side_effects_executed=0,rec_shadowed_python_calls=shadowed_calls,archived_syntax_rejections=syntax_rejections,rejected_before_python_execution=rejected_arguments,source_consumer=consumer['request'],restored_source_imports=restored_imports,source_context_scope='successful-cell native-allowed pure-library imports; pure assignments, definitions with resolved globals and literal defaults, exact target Forecast object; no historical robot operations')

def execute(native,host,case,response_path,frames,out):
    from pyrualean._backend import Ledger
    from pyrualean_forecast.native_forecast import NativeForecastToolkit,ForecastRobotV7
    out=Path(out);ledger=Ledger()
    if os.environ.get("PYRUALEAN_REPLAY_PROBE_REGION_FIX") == "1":
        from replay_probe_region_v1 import install
        install(out)
    original=json.loads((Path(case['directory']).parents[1]/'result.json').read_text())
    robo=ForecastRobotV7(host.make_backend(native),ledger=ledger,primitives=original['host']['primitive_set'])
    service_config=os.environ.get('PYRUALEAN_REPLAY_FOLLOWUP_SERVICE')
    toolkit=NativeForecastToolkit(robo,arm='cells',workspace=out/'workspace',max_turns=4,images=original['images'],feedback=original['feedback'],
        prediction_enabled=True,forecast_out=out/'new_forecasts',acwm_config=service_config or {},prompt_variant='v7')
    branch_route_path=os.environ.get('PYRUALEAN_REPLAY_BRANCH_FORECAST_PROTOCOL')
    branch_condition=os.environ.get('PYRUALEAN_REPLAY_BRANCH_CONDITION')
    if branch_route_path and branch_condition != 'archived':
        from replay_branch_forecast_v1 import BranchForecastClient

        branch_routing=json.loads(Path(branch_route_path).read_text())
        toolkit.client_factory=lambda _: BranchForecastClient(branch_condition,branch_routing,case,out)
    history_path=os.environ.get('PYRUALEAN_REPLAY_BRANCH_HISTORY')
    if history_path:
        from pyrualean_forecast.protocol import CAMS
        anchor_step=int(toolkit.env.get_status()['step'])
        assert anchor_step==case['anchor_step']
        # Keep the new live anchor in the SDK history and seed only measured earlier states.
        with np.load(history_path,allow_pickle=False) as source:
            for i, step in enumerate(source['history_frame_indices']):
                if int(step)<anchor_step:
                    toolkit.history.frames[int(step)]=(source['history_state'][i].copy(),
                        {c:source[c][i].copy() for c in CAMS})
    anchor=json.loads((Path(case['directory'])/'anchor_scene_state.json').read_text())['scene_state']
    memory=restore_command_memory(toolkit,native,case,anchor)
    (out/'anchor_policy_memory.json').write_text(json.dumps(memory,indent=2))
    context_case = case
    runtime_protocol = os.environ.get("PYRUALEAN_REPLAY_LOCAL_CLOSED_LOOP_PROTOCOL")
    if runtime_protocol:
        protocol = json.loads(Path(runtime_protocol).read_text())
        validation = protocol.get("isolated_validation", {})
        manifest = validation.get("retained_observations", {})
        if validation.get("joint200_extension") and manifest.get("historical_printed_pose"):
            binding = manifest["historical_printed_pose"]
            assert binding["case_id"] == case["case_id"]
            context_case = dict(case, historical_printed_forecast_pose=binding["proof"])
    proof=context(toolkit,context_case,frames)
    proof['anchor_policy_memory']=memory
    # max_turns is an absolute cell ceiling, not a remaining-turn allowance.
    # Preserve the source episode ceiling and add the separate pilot allowance
    # to the restored index before taking their minimum.
    closed_loop_path=os.environ.get('PYRUALEAN_REPLAY_LOCAL_CLOSED_LOOP_PROTOCOL')
    closed_loop=json.loads(Path(closed_loop_path).read_text()) if closed_loop_path else None
    if closed_loop and closed_loop.get('anchor_readonly_plan'):
        from replay_anchor_reads_v1 import restore as restore_anchor_reads
        restore_anchor_reads(toolkit,case,out,proof,closed_loop['anchor_readonly_plan'])
    original_ceiling=original['max_turns']
    toolkit.max_turns=min(original_ceiling,proof['source_cells']+4) if original_ceiling is not None else proof['source_cells']+4
    assert toolkit.max_turns>toolkit._cell_index,'Source had no remaining Python attempts'
    proof['budget']=dict(source_ceiling=original_ceiling,restored_used=toolkit._cell_index,
        pilot_remaining_ceiling=4,effective_absolute_ceiling=toolkit.max_turns)
    if closed_loop:
        assert closed_loop['case_id']==case['case_id'] and closed_loop['source_python_cells']==proof['source_cells']
        assert closed_loop['source_python_cell_ceiling']==original_ceiling
        toolkit.max_turns=closed_loop['effective_absolute_python_cell_ceiling']
        assert toolkit.max_turns<=original_ceiling and toolkit.max_turns>toolkit._cell_index
        proof['budget']=dict(source_ceiling=original_ceiling,restored_used=toolkit._cell_index,
            local_cell_allowance=closed_loop['python_cell_allowance'],effective_absolute_ceiling=toolkit.max_turns,
            response_round_budget=closed_loop['response_round_budget'],real_control_budget=closed_loop['real_control_budget'])
    if service_config:
        event_path=Path(case['directory']).parent/'events.jsonl'
        matching=[json.loads(line) for line in event_path.read_text().splitlines()
                  if json.loads(line).get('type')=='forecast' and json.loads(line).get('forecast_id')==case['forecast_id']]
        assert len(matching)==1 and matching[0]['available'] is True
        toolkit.calls_used=int(case['forecast_id'][1:])
        toolkit.windows_used=int(matching[0]['windows_used_total'])
        if branch_route_path and branch_condition != 'archived':
            proof['followup_service']=dict(condition=branch_condition, branch_current_state=True,
                config_sha256=hashlib.sha256(Path(branch_route_path).read_bytes()).hexdigest(),
                calls_used=toolkit.calls_used,windows_used=toolkit.windows_used,
                source_event_sha256=hashlib.sha256(event_path.read_bytes()).hexdigest())
        else:
            cap=toolkit.client_factory(service_config).health()
            original_cap=json.loads((Path(case['directory'])/'service/metadata.json').read_text())['capabilities']
            assert cap['model_id']==original_cap['model_id']
            assert cap['audit']['expected_weight_sha256']==original_cap['audit']['expected_weight_sha256']
            proof['followup_service']=dict(config_sha256=hashlib.sha256(Path(service_config).read_bytes()).hexdigest(),
                original_model_id=original_cap['model_id'],actual_model_id=cap['model_id'],
                calls_used=toolkit.calls_used,windows_used=toolkit.windows_used,
                source_event_sha256=hashlib.sha256(event_path.read_bytes()).hexdigest(),
                target_intervention_unchanged=True,historical_lingbot_baseline_regenerated=False)
    (out/'python_context_reconstruction.json').write_text(json.dumps(proof,indent=2))
    # A subsequent forecast needs an actual service. Never substitute GT or an
    # old forecast for a new query; the pilot marks the cell as an engineering gap.
    def unavailable(*args,**kwargs):raise RuntimeError('subsequent forecast service is not yet bound for this pilot')
    if not service_config:toolkit._forecast=unavailable
    from replay_continuation_v1 import execute_rounds
    if closed_loop:
        assert toolkit.calls_used==closed_loop['forecast_calls_used'] and toolkit.windows_used==closed_loop['forecast_windows_used']
        assert toolkit.limits.max_calls==closed_loop['forecast_max_calls'] and toolkit.limits.max_windows==closed_loop['forecast_max_windows']
        from replay_closed_loop_v1 import execute_rounds as closed_rounds
        records,stop_reason,response_rounds=closed_rounds(toolkit,proof,response_path,out,original['generation'].get('image_max_side',0),closed_loop_path)
    else:
        records,stop_reason,response_rounds=execute_rounds(toolkit,proof,response_path,out,original['generation'].get('image_max_side',0))
    state=json.loads((out/'agent_state.json').read_text())
    tail=[]
    if not closed_loop and state['actions_executed']>0 and all('exception' not in x['result'] for x in records):
        # Uniform preregistered observation tail, recorded separately from policy
        # actions, so the native half-second stability predicate can be observed.
        rows=toolkit._last_command_targets
        assert rows is not None
        target=dict(left_arm_joint_state=rows[:6],left_ee_joint_state=[rows[6]],right_arm_joint_state=rows[7:13],right_ee_joint_state=[rows[13]])
        for _ in range(13):
            actual_before=json.loads((out/'agent_state.json').read_text())['actions_executed']
            before=int(toolkit.env.get_status()['step']);toolkit.env.step(target);after=int(toolkit.env.get_status()['step'])
            actual_after=json.loads((out/'agent_state.json').read_text())['actions_executed']
            tail.append(dict(before=before,after=after,actual_before=actual_before,actual_after=actual_after,
                             target=target,provenance='uniform_scoring_observation_tail'))
            if after==before:break
    (out/'scoring_observation_tail.json').write_text(json.dumps(tail,indent=2))
    (out/'native_call_ledger.json').write_text(json.dumps([x.to_dict() for x in ledger.records],indent=2,default=str))
    return dict(status='executed',response_path=str(response_path),tools=records,context=proof,
        first_response_only=response_rounds==1,response_rounds=response_rounds,stop_reason=stop_reason,subsequent_forecast_service_bound=bool(service_config))
