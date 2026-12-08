"""Integrate optional foresight into native control prose; preserve physical APIs.

This transforms only model-facing text. Original and integrated C share the
same tools, execution, image barrier, message roles and inference parameters.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path

VERSION = 'integrated_optional_foresight_v7_1_footer'
FOOTER_C = '''

# Optional physical foresight reminder

Throughout the task, if you are uncertain about the physical consequences of a supported next action, you may call predict_video before executing it. Use the synthetic frames to decide whether to keep or revise the plan; check the executed outcome using real observations.'''

OLD_TOOLS = 'through ONE tool,\n`python(code)`.  Each call executes your code'
OLD_BATCH = ('Prefer cells that carry out several steps with '
             'in-code checks (segment, back_project, gripper opening, Move.reached) '
             'and look only when a decision depends on the picture.')
NEW_TOOLS_C = (
    'using three complementary roles: `python(code)` for real observations, '
    'computation and execution; `predict_video(action_plan, horizon_s)` for '
    'assessing an explicit, unexecuted action hypothesis; and `finish` to request '
    'an end. `extend_prediction` can extend an eligible unchanged forecast. '
    'Real robot motion always uses Python. Each Python call executes your code')
NEW_TOOLS_B = (
    'using `python(code)` for real observations, computation and execution, '
    'and `finish` to request an end. Each Python call executes your code')
NEW_BATCH_B = (
    'Combine deterministic operations and real-feedback checks (segment, '
    'back_project, gripper opening, Move.reached) in a cell. End a planning '
    'segment when a later action needs a new visual decision; inspect real '
    'feedback before choosing new geometry.')
NEW_BATCH_C = (
    'Combine deterministic operations and real-feedback checks (segment, '
    'back_project, gripper opening, Move.reached) in a cell. If an uncertain '
    'physical consequence could change a later action, you may end the planning '
    'segment BEFORE that stage and query predict_video. A model does not run '
    'inside a Python cell, so an external prediction cannot be requested midway '
    'through it. A future grasp, contact or feedback-dependent stop is not known '
    'until real execution returns feedback. Routine actions may execute directly; '
    'deterministic multi-step cells remain valid.')

FLOW_C = '''Plan from real observations, then choose execution or optional foresight.
Predict only supported, explicitly compiled action conditions: one native prefix
and a declared hold are available; unknown future feedback is not a continuation.
The tool description gives formats and coverage: default 5.12 s, maximum 7.68 s,
with actual coverage and generated continuation reported. Each new call reanchors
to real history. A changed plan needs its own forecast.

Prediction advances no real controls. A reply containing predict_video or
extend_prediction cannot execute Python or finish in that batch: those calls are
refused and never queued. Inspect the returned synthetic camera/time panels in
the NEXT visual request, then explicitly request execution or another decision.
In that next ordinary reply briefly give Evidence (time and object/target relation),
Assessment (no clear risk / risk / cannot tell), Decision (keep / modify / predict
again / observe reality), and Change (specific parameter and grounded basis, or
none). This requires no extra review request. Keeping the plan is valid. Use real
perception to ground geometric changes and fresh real feedback after execution;
synthetic images are hypotheses, never proof of native task success.
'''

GRASP_ANCHOR = '  gripper covers it.\n'
GRASP_NOTE = '''- Before a lift or carry whose physical outcome could change your plan, you
  may finish the current cell after real closing feedback and predict the proposed
  lift: will the object follow, slip or collide? This is a hypothesis about that
  action, not proof that the intended object was grasped. Check real feedback
  after executing whichever plan you choose.
'''
RELEASE_ANCHOR = ('- To put something down, lower it with `path="line"` until its bottom is just\n'
                  '  above the surface (support top + object height, plus a few mm), open, and\n'
                  '  lift straight up before moving sideways.\n')
RELEASE_NOTE = '''- Before releasing over a support or container, you may predict opening plus
  an explicit subsequent wait: will the object rest on support or fall outside?
  Inspect that synthetic outcome before choosing to release, revise the placement
  or observe reality. Ground revised geometry in real measurements.
'''
TURN_ANCHOR = '  and the grasp point stays.  The wrist joint stops at about +-178 degrees.\n'
PUSH_LID_NOTE = '''- Before a push or rotation with uncertain physical consequences, an optional
  forecast can examine displacement, alignment, tipping or leaving support for
  that grounded proposal. These are examples, not required query points.
- For a door or lid, you may preview the proposed motion to assess reaching the
  intended open/closed state or an obstruction, then keep or revise the action.
'''


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f'Native prompt anchor drift: {old[:70]!r}')
    return text.replace(old, new, 1)


def sections(text: str) -> dict:
    markers = [('control', '# How you control the robot'),
               ('scoring', '# How the episode is scored'),
               ('api', '# API reference (the `robo` object)'),
               ('knowledge', '# Operating knowledge for RoboDojo:'),
               ('task_card', '# Task card'),
               ('foresight_footer', '\n\n# Optional physical foresight reminder'),
               ('stage_footer', '\n\n# Structured stage choice and review')]
    found = [(name, text.index(marker)) for name, marker in markers if marker in text]
    if found and found[0][1]:
        found.insert(0, ('preface', 0))
    result = {}
    for i, (name, start) in enumerate(found):
        end = found[i+1][1] if i+1 < len(found) else len(text)
        part = text[start:end]
        result[name] = dict(chars=len(part), words=len(part.split()),
                            sha256=hashlib.sha256(part.encode()).hexdigest())
    return result


def integrated(native: str, prediction_enabled: bool) -> str:
    text = replace_once(native, OLD_TOOLS, NEW_TOOLS_C if prediction_enabled else NEW_TOOLS_B)
    text = replace_once(text, OLD_BATCH, NEW_BATCH_C if prediction_enabled else NEW_BATCH_B)
    if prediction_enabled:
        text = replace_once(text, '# How the episode is scored', FLOW_C.strip()+'\n\n# How the episode is scored')
        marker = '# Operating knowledge for RoboDojo:'
        head, tail = text.split(marker, 1)
        knowledge, card = tail.split('# Task card', 1)
        knowledge = replace_once(knowledge, GRASP_ANCHOR, GRASP_ANCHOR+GRASP_NOTE)
        knowledge = replace_once(knowledge, RELEASE_ANCHOR, RELEASE_ANCHOR+RELEASE_NOTE)
        knowledge = replace_once(knowledge, TURN_ANCHOR, TURN_ANCHOR+PUSH_LID_NOTE)
        text = head+marker+knowledge+'# Task card'+card
        text += FOOTER_C
    before, after = sections(native), sections(text)
    for name in ('api', 'scoring', 'task_card'):
        if before[name]['sha256'] != after[name]['sha256']:
            raise ValueError(f'Protected native prompt section changed: {name}')
    return text


def save_audit(out: Path, native: str, shown: str, original: str, variant: str, condition: str,
               *, enforce_comparison_length=True, extra_features=None):
    out.mkdir(parents=True, exist_ok=True)
    ratio = len(shown)/len(original)
    if enforce_comparison_length and variant == 'integrated' and abs(ratio-1) > .03:
        raise ValueError(f'Prompt length changed by more than3%: ratio={ratio:.6f}')
    for name, text in [('prompt_native_original.txt', native),
                       ('prompt_original_condition.txt', original),
                       ('prompt_model_facing.txt', shown)]:
        (out/name).write_text(text)
    (out/'prompt_full.diff').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), shown.splitlines(True), fromfile='original_condition', tofile=variant)))
    audit = dict(version=VERSION, variant=variant, condition=condition,
                 message_role='user', system_message_added=False,
                 chars=len(shown), words=len(shown.split()), original_chars=len(original),
                 length_ratio=ratio, model_facing_sha256=hashlib.sha256(shown.encode()).hexdigest(),
                 sections=sections(shown), original_sections=sections(original),
                 feature_flags=dict(integrated_prompt=variant=='integrated',
                                    task_footer=variant=='integrated' and condition=='C'),
                 single_prompt_length_control_enforced=enforce_comparison_length,
                 native_API_execution_and_budget_unchanged=True,
                 actual_input_tokens='read from first provider response usage.prompt_tokens, including tools/images')
    audit['feature_flags'].update(extra_features or {})
    (out/'prompt_delivery_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    return audit
