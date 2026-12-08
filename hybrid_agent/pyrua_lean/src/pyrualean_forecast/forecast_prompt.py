"""v14 model-facing prompt: the native prompt plus one bounded paragraph in the control section.

The API reference, scoring and task card are byte-identical to the native prompt (checked by
hash) in every variant.  The operating-knowledge section is byte-identical except in ``v1``,
whose three added sentences (and the resulting hash) are recorded by ``describe``.

Pre-registered prompt variants (2026-11-07 main line: raise the natural forecast rate without
forcing, gating or suppressing real trial-and-error; the instruction strength of each variant
is reported as is, see ``STRENGTH``):

  v0  control: the v14.1 text ("optional ... never required").
  v1  default step: foresight is the standard step before a lift, a release and a push; one
      sentence at each of the three knowledge anchors, at the same level as the native
      "lower with path='line', open, lift straight up" guidance.  Not gated: executing
      without a forecast stays accepted and nothing is refused or scored.
  v2  cold-start example: v0 plus one worked example, a real forecast panel of an earlier session
      (Stage 0 hindsight render of node R015, not in the probe set) attached to the result of the
      first python call, and the decision it should change.
  v3  cost framing: v0 plus what a failed real action costs against a forecast (information only).
  v4  feedback reminder: the v0 text unchanged; at runtime the cell result carries a one-line `foresight`
      hint after holding=True, after a move while holding and after a move with closed fingers holding
      nothing (information only, nothing gated; see native_forecast.HINTS).
  v5  native integration (v14.3, user decision 2026-11-07 ~21:40 Beijing): `forecast` is a documented
      method of the robot class in condition C (API reference generated from the class: signature,
      docstring, Forecast / ForecastCall result types, exception line); the control section states
      the rhythm (end the cell that reaches an irreversible action with its forecast, judge the frames
      in the next cell) with a complete worked pass and no optional wording; the knowledge section
      carries one normative sentence ("you must forecast ... first, read ...") at the lift, release,
      push / rotation and hang / insert places, a general rule under Judging progress and a
      locate / forecast division under Perception.  Nothing is gated or refused beyond the v14.1 hard
      rule.  The native prompt must be rendered with ``adapter_for('v5')`` (ForecastRobot).
  v5h v5 plus the v4 runtime hint (tested separately, never the default).
  v6  v14.4 (user decision 2026-11-08 ~02:50 Beijing, after the batch-04 timing evidence): v5 with the
      knowledge section amended by task-independent rules only (no object-level criteria): the real
      wrist image (`robo.show`) checks the alignment of the object with its target before an opening
      and the forecast covers the opening and the retreat; synthetic frames are read with the same
      questions as real images; a failure-direction trust rule (object away from the expected place or
      gone from the fingers = failed: correct, forecast again, never execute to find out); frames that
      do not show the outcome leave the action unverified; a general rule (forecast before any action
      that changes the contact with an object and before an approach within a few centimetres of one)
      with the four cases kept as its instances.  The API reference states that the planner fields are
      returned only when the frames are rendered (cost only).  Rendering and the control section are
      unchanged (grids of at most 4 frames were already 2x2 with 320x240 tiles).  Strength 3, nothing
      gated.  Render the native prompt with ``adapter_for('v6')`` (ForecastRobotV6).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .prompt_integration import GRASP_ANCHOR, RELEASE_ANCHOR, TURN_ANCHOR, replace_once, sections

VERSION = 'native_forecast_prompt_v14_4'
MAX_ADDED_CHARS = 2000              # control-section addition (every variant without a worked example)
MAX_KNOWLEDGE_ADDED_CHARS = 900     # v1: the three knowledge sentences
MAX_ADDED_CHARS_EXAMPLE = 3400      # v2: the control paragraph including the worked example
MAX_ADDED_CHARS_COST = 2400         # v3: the control paragraph including the cost sentences
MAX_ADDED_CHARS_RHYTHM = 3800       # v5: the rhythm rule with the complete worked pass
MAX_KNOWLEDGE_ADDED_CHARS_V5 = 1700 # v5: six knowledge sentences
MAX_KNOWLEDGE_ADDED_CHARS_V6 = 3600 # v6: the v5 sentences with the release sentence replaced, four reading / trust rules and the perception division
MAX_ADDED_CHARS_RHYTHM_V7 = 4600    # v7: the rhythm rule with the grasp forecast from the pre-contact pose and the zoom / crop mechanics
MAX_KNOWLEDGE_ADDED_CHARS_V7 = 4600 # v7: grasp-before-contact sentence (the lift sentence removed), priority of the three irreversible moments, frame cropping
ON_DEMAND_ANCHOR = 'and look only when a decision depends on the picture.\n'
EXC_OLD = '    ValueError: an argument was invalid (e.g. a planar move over 0.30 m) - nothing was executed.\n'
EXC_NEW = ('    ValueError: an argument was invalid (e.g. a planar move over 0.30 m) - nothing was executed.  Also\n'
           '        raised by `move_to`, `set_gripper` and `home` after a forecast in the same cell: nothing is\n'
           '        executed and the cell ends there.\n')
INTEGRATED = ('v5', 'v5h', 'v6', 'v7')
MARKER = '\n# How the episode is scored'
KNOWLEDGE_MARKER = '# Operating knowledge for RoboDojo:'
TASK_CARD_MARKER = '# Task card'

VARIANTS = ('v0', 'v1', 'v2', 'v3', 'v4', 'v5', 'v5h', 'v6', 'v7')
#: Instruction strength, reported per variant (0 = optional and said to be never required;
#: 1 = optional plus information or an example; 2 = stated as the standard step, not gated;
#: 3 = normative 'must' wording and a stated rhythm, still not gated or refused; gating is never used).
STRENGTH = {
    'v0': dict(level=0, label='optional; "forecasting is never required"'),
    'v1': dict(level=2, label='standard step before lift / release / push (control paragraph and three '
                              'knowledge sentences); executing without a forecast still accepted, nothing gated'),
    'v2': dict(level=1, label='optional + one worked example (a real forecast panel of an earlier session and the decision it changes)'),
    'v3': dict(level=1, label='optional + cost information (what a failed real lift / release / push costs against a forecast)'),
    'v4': dict(level=1, label='optional + point-of-decision feedback hint (cell result field `foresight` after holding=True, a move while holding, a move with closed fingers holding nothing); prompt text identical to v0'),
    'v5': dict(level=3, label='native integration: forecast as a documented robot method with result types; rhythm rule and worked pass in the control section; normative "you must forecast ... first" sentences at lift / release / push / hang-insert plus a general rule; not gated'),
    'v5h': dict(level=3, label='v5 plus the v4 runtime hint line after holding=True / a carry / a push approach'),
    'v6': dict(level=3, label='v14.4: v5 with task-independent knowledge rules added - real wrist check of the alignment before an '
                              'opening (the forecast covers the opening and the retreat), synthetic frames read with the questions of a '
                              'real image, failure-direction trust rule (deviation or loss = failed: correct and forecast again, never execute '
                              'to find out), unseen outcome = unverified, general contact / approach rule with the four cases as instances; '
                              'API note on when the planner fields return (cost only); still not gated or refused'),
    'v7': dict(level=3, label='v6 with the grasp forecast moved before contact (from the pre-contact pose: descent, closing and lift as one '
                              'plan, then the whole sequence for real and a holding check; the lift-before-forecast sentence removed), the '
                              'release, the push / rotation and the hang / insertion stated as the three highest-priority moments (result cannot '
                              'be undone, native feedback comes after the fact), f.frame cropping of the full head frame around the target pixel, '
                              'and the harness zoom image of the last move target; still not gated or refused'),
}
BOUNDS = {'v0': MAX_ADDED_CHARS, 'v1': MAX_ADDED_CHARS, 'v2': MAX_ADDED_CHARS_EXAMPLE, 'v3': MAX_ADDED_CHARS_COST, 'v4': MAX_ADDED_CHARS,
          'v5': MAX_ADDED_CHARS_RHYTHM, 'v5h': MAX_ADDED_CHARS_RHYTHM, 'v6': MAX_ADDED_CHARS_RHYTHM, 'v7': MAX_ADDED_CHARS_RHYTHM_V7}

EXAMPLE_IMAGES = ('cam_head_EXAMPLE_FORECAST', 'cam_left_wrist_EXAMPLE_FORECAST', 'cam_right_wrist_EXAMPLE_FORECAST')
EXAMPLE_DIR = Path(__file__).resolve().parent / 'data' / 'cold_start_example'
DELIVERY = {'first_cell': 'to the result of your first python call', 'message': 'to this message'}

#: The v14.1 control paragraph (variant v0), byte for byte.
NOTE = '''
Optional foresight (a world-model service is attached to this session).  Before an
action whose physical outcome you cannot tell from the current images (will the
object follow the lift, rest on its support after release, slide or tip under a
push?), you may ask for a short synthetic video of what the cameras are likely to
show:

    with robo.forecast(hold_s=0.4, reason='will the mug follow the lift?') as f:
        f.move_to(gp, arm='right', gripper=robo.OPEN, pitch=90, path='line')
        f.set_gripper('right', robo.CLOSE)
        f.move_to([gp[0], gp[1], gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')
    print(f)

Inside the block write the candidate actions exactly as you would against `robo`
(same arguments and constants); nothing moves and the calls return nothing.  When
the block ends the service renders frames covering those actions plus `hold_s`
seconds of holding still (at most 7.68 s in total); `f` then reports, per call,
whether the planner found a path (`reached`, `ik_error`, nominal `steps_used`) and
what was covered, and the frames are attached to this call's result as SYNTHETIC
images with timestamps, next to any real images you asked for with `robo.show`.
Hard rule: after a forecast no real action may follow in the same cell (`move_to`,
`set_gripper` and `home` are refused and the cell stops there; read-only calls and
another forecast stay allowed), so put the forecast last, look at the frames, and
act in your next call.  Synthetic frames are a hypothesis, not a measurement and
not proof that the task predicate will fire: ground geometry in real observations
and check real feedback after executing whatever you choose.  Executing directly,
without a forecast, is always allowed; forecasting is never required.
'''

#: v2: the worked example (facts from the recording and the Stage 0 blind rating; see data/cold_start_example/EXAMPLE.json).
EXAMPLE = '''
Worked example from an earlier session (stack_bowls; its three forecast panels are
attached {delivery} as cam_head_EXAMPLE_FORECAST, cam_left_wrist_EXAMPLE_FORECAST
and cam_right_wrist_EXAMPLE_FORECAST).  The descent onto the black bowl had stopped
1.9 cm short of its target (`blocked`, fingers open just above the rim) and the plan
was to close, lift 15 cm and carry:

    with robo.forecast(hold_s=0.4, reason='will the bowl follow the lift?') as f:
        f.set_gripper('left', robo.CLOSE)
        f.move_to([-0.134, -0.115, 0.985], arm='left', gripper=robo.CLOSE, path='line')
        f.move_to([0.038, -0.26, 0.985], arm='left', gripper=robo.CLOSE, path='line')
    print(f)

From SYNTHETIC +0.48 s on the panels show the gripper rising with the bowl still on
the table (head view) and the bowl receding below the fingers (left wrist view): a
close that high on the rim would not carry it.  The decision that changes after
looking: do not close and lift yet; descend again so the fingers reach over the rim,
close, check `holding` and `width_m`, and forecast the lift once more before
executing it.  (In that session the plan was executed unchanged and the bowl was
left behind.)
'''

#: v3: the cost of a failed real action against a forecast (information; the optional wording stays).
COST = '''
What is at stake: a real lift, release or push that fails costs native actions and
seconds of the episode budget to recover from, and outside simulation it can
damage or displace objects that no later action restores; a forecast of the same
action costs a few seconds of wall clock, no native actions and no score.  When
the images do not settle how the object will respond, the forecast is the cheaper
way to find out.
'''

#: v5: the control-section rhythm rule and worked pass (mechanics only; no optional wording).
RHYTHM = '''
Foresight: `robo.forecast` (API reference) renders what the cameras are likely
to show for candidate actions, from the current real state, before you execute
them.  Rhythm for every irreversible action - lifting what you hold, opening
above a support or a container, pushing or rotating, hanging or inserting - the
cell that reaches the action ends with the forecast of that action:

    with robo.forecast(hold_s=0.4, reason='does the block rise with the fingers?') as f:
        f.move_to([gp[0], gp[1], gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')
    print(f)

and the next cell judges the frames before it executes or corrects the action.
Inside the block the calls take the native arguments and constants, nothing
moves and they return None; when the block ends `f` reports per call whether
the planner found a path (`reached`, `ik_error`, nominal `steps_used`) and the
three SYNTHETIC grids (one per camera, 640x480, up to 9 timestamped tiles, the
holding tiles marked; `f.frame(camera, t)` gives any frame as an array) are
attached to this call's result next to any `robo.show` images.  After a
forecast no real action runs in the same cell: `move_to`, `set_gripper` and
`home` raise ValueError and the cell ends there; read-only calls and another
forecast still work.  A forecast spends no native actions and is not scored;
each irreversible action costs one extra python call, which the budget of 100
calls accommodates.  Synthetic frames are an estimate: judge the executed
action by the real images and state afterwards.

A complete pass.  Cell 1 measures, approaches, closes and ends with the
forecast of the lift:

    o = robo.locate('the red block', camera='cam_head')
    gp = [o.center_xyz[0], o.center_xyz[1], o.top_z - 0.018]
    robo.set_gripper('right', robo.OPEN)
    robo.move_to([gp[0], gp[1], gp[2] + 0.08], arm='right', gripper=robo.OPEN, pitch=90, yaw=o.grasp_yaw, path='line')
    robo.move_to(gp, arm='right', gripper=robo.OPEN, pitch=90, path='line')
    g = robo.set_gripper('right', robo.CLOSE); print(g.holding, g.width_m)
    with robo.forecast(hold_s=0.4, reason='does the block rise with the fingers?') as f:
        f.move_to([gp[0], gp[1], gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')
    print(f)

Cell 2 reads `f` and the right-wrist grid: when the block stays between the
pads through the holding tiles, lift for real (`robo.move_to([gp[0], gp[1],
gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')`) and carry on;
when it stays behind or tilts out, open, descend 1 cm deeper, close and
forecast the lift again.
'''

#: v7: the control-section rhythm with the grasp forecast from the pre-contact pose (descent, closing and lift as one plan).
RHYTHM_V7 = '''
Foresight: `robo.forecast` (API reference) renders what the cameras are likely
to show for candidate actions, from the current real state, before you execute
them.  Rhythm for every irreversible action - a grasp (forecast from the
pre-contact pose: the descent, the closing and the lift as one plan), opening
above a support or a container, pushing or rotating, hanging or inserting - the
cell that reaches the action ends with the forecast of that action:

    with robo.forecast(hold_s=0.4, reason='do the fingers land on the block and does it rise?') as f:
        f.move_to(gp, arm='right', gripper=robo.OPEN, pitch=90, path='line')
        f.set_gripper('right', robo.CLOSE)
        f.move_to([gp[0], gp[1], gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')
    print(f)

and the next cell judges the frames before it executes or corrects the action.
Inside the block the calls take the native arguments and constants, nothing
moves and they return None; when the block ends `f` reports per call whether
the planner found a path (`reached`, `ik_error`, nominal `steps_used`) and the
three SYNTHETIC grids (one per camera, 640x480, up to 9 timestamped tiles, the
holding tiles marked) plus, when the plan has a `move_to`, a zoom image of the
head view around the last move target (real anchor frame and last frame side
by side) are attached to this call's result next to any `robo.show` images.
`f.frame(camera, t)` gives any frame as an array: to look closely, take the
full head frame and crop it around the target's pixel.  After a forecast no
real action runs in the same cell: `move_to`, `set_gripper` and `home` raise
ValueError and the cell ends there; read-only calls and another forecast still
work.  A forecast spends no native actions and is not scored; each
irreversible action costs one extra python call, which the budget of 100 calls
accommodates.  Synthetic frames are an estimate: judge the executed action by
the real images and state afterwards.

A complete pass.  Cell 1 measures, approaches to above the object and ends with
the forecast of the grasp:

    o = robo.locate('the red block', camera='cam_head')
    gp = [o.center_xyz[0], o.center_xyz[1], o.top_z - 0.018]
    robo.set_gripper('right', robo.OPEN)
    robo.move_to([gp[0], gp[1], gp[2] + 0.08], arm='right', gripper=robo.OPEN, pitch=90, yaw=o.grasp_yaw, path='line')
    with robo.forecast(hold_s=0.4, reason='do the fingers land on the block and does it rise?') as f:
        f.move_to(gp, arm='right', gripper=robo.OPEN, pitch=90, path='line')
        f.set_gripper('right', robo.CLOSE)
        f.move_to([gp[0], gp[1], gp[2] + 0.06], arm='right', gripper=robo.CLOSE, path='line')
    print(f)

Cell 2 reads `f`, the right-wrist grid and the zoom image: when the pads land
on the block and it rises between them through the holding tiles, execute the
three calls for real - the descent, `g = robo.set_gripper('right', robo.CLOSE)`
and the lift - and check `g.holding`; when the fingers miss or the block stays
behind or tilts out, change the grasp point or depth and forecast again.
'''

#: v5 knowledge sentences (normative, bullet style of the native text), each at a native anchor.
HANG_ANCHOR = ('  cannot get that high.  Beyond that reach use the other arm, or push or hand\n'
               '  the object closer first.\n')
JUDGE_ANCHOR = ('- Nothing reports task success while the episode runs: no result carries a\n'
                '  task-success flag.  Judge progress from the images and the robot state,\n'
                '  and say so when you cannot tell.\n')
PERCEPTION_ANCHOR = ('  about to grasp or is holding, and a measurement needs one of them to be\n'
                     '  three-dimensional.\n')
LIFT_V5 = ('- Before lifting what you hold, you must forecast the lift first (`with\n'
           '  robo.forecast(...)` around the lift as you would issue it, ending the cell)\n'
           '  and read the wrist grid: the object must rise with the fingers and still\n'
           '  sit between the pads in the holding tiles; then lift for real in the next\n'
           '  cell, or open, re-grasp deeper and forecast again.\n')
RELEASE_V5 = ('- Before opening above a support or a container, you must forecast the\n'
              '  release first (the opening plus `hold_s` of holding still) and read the\n'
              '  holding tiles: the object must rest on the support, neither tipped nor\n'
              '  sliding towards an edge; then open for real in the next cell, or lower or\n'
              '  shift the placement and forecast again.\n')
PUSH_V5 = ('- Before a push or a rotation of something you do not hold, you must forecast\n'
           '  the motion first and read the head grid: the object must have translated\n'
           '  (or turned) without lifting or tipping by the last tile; then execute it\n'
           '  for real in the next cell.\n')
HANG_V5 = ('- Before hanging or inserting (a mug on a hook, a peg into a hole, a tool\n'
           '  into a slot), you must forecast the final motion first and read the wrist\n'
           '  grid and the holding tiles: the object must sit on the hook or in the\n'
           '  opening and stay there; then execute it for real in the next cell.\n')
JUDGE_V5 = ('- Before every irreversible action (a lift, a release, a push or rotation, a\n'
            '  hang or insertion), forecast it first, look at the outcome, then execute.\n'
            '  Forecast frames are an estimate: after executing, judge by the real images\n'
            '  and the robot state as below.\n')
PERCEPTION_V5 = ('- `locate` answers geometry (position, height, orientation); `forecast`\n'
                 '  answers the outcome of an irreversible action (does the object follow,\n'
                 '  rest, slide, tip); neither replaces the other.\n')
KNOWLEDGE_V5 = ((RELEASE_ANCHOR, LIFT_V5, RELEASE_V5), (TURN_ANCHOR, '', PUSH_V5), (HANG_ANCHOR, '', HANG_V5),
                (JUDGE_ANCHOR, '', JUDGE_V5), (PERCEPTION_ANCHOR, '', PERCEPTION_V5))   # (anchor, before, after)

#: v6 (v14.4) knowledge sentences: task-independent rules only, each true in a task never seen; no object-level
#: criteria (how many of something, which part sits where) - the native text's own level ("lower with
#: path='line', open, lift straight up").  The lift, push and hang / insert sentences of v5 are kept as the
#: four instances of the general rule.
RELEASE_V6 = ('- Before opening above a support or a container, check the alignment of the\n'
              '  object with its target in a real wrist image first (`robo.show`): when the\n'
              '  object is not over the place where it must end up, do not open; move it\n'
              '  and look again.  Then you must forecast the release first - the opening\n'
              '  and the retreat of the hand, with `hold_s` of holding still - and read\n'
              '  the tiles: the object must stay where the fingers left it while the hand\n'
              '  withdraws; then open for real in the next cell.\n')
JUDGE_V6 = ('- Before any action that changes how you are in contact with an object, and\n'
            '  before an approach that passes within a few centimetres of an object,\n'
            '  forecast it first, look at the outcome, then execute.  The lift, the\n'
            '  release, the push or rotation and the hang or insertion above are the\n'
            '  usual instances of this rule.  After executing, judge by the real images\n'
            '  and the robot state as below.\n'
            '- Read synthetic frames with the same questions as a real image: where is the\n'
            '  object relative to its target, is it still between the fingers, is it where\n'
            '  you expected it to be after the action?  This holds for a lift, a push, an\n'
            '  insertion and a release alike.\n'
            '- When the frames show the object away from where you expected it, or gone\n'
            '  from between the fingers, treat the action as failed: correct the pose\n'
            '  first and forecast again; do not execute it for real to find out.  In the\n'
            '  recorded episodes so far, no forecast that showed a failure has turned out\n'
            '  to be a false alarm.\n'
            '- When the frames do not show the outcome (the object out of view, too small,\n'
            '  or unchanged through the tiles), the action is unverified, not verified:\n'
            '  change the pose or shorten the motion and forecast again.\n')
PERCEPTION_V6 = ('- `locate` answers geometry (position, height, orientation); a real image\n'
                 '  (`robo.show`, the wrist camera above all) answers where the object is now\n'
                 '  relative to its target, before you open or insert; `forecast` answers\n'
                 '  what an action will do (does the object follow, stay, slide, tip); none\n'
                 '  of the three replaces another.\n')
KNOWLEDGE_V6 = ((RELEASE_ANCHOR, LIFT_V5, RELEASE_V6), (TURN_ANCHOR, '', PUSH_V5), (HANG_ANCHOR, '', HANG_V5),
                (JUDGE_ANCHOR, '', JUDGE_V6), (PERCEPTION_ANCHOR, '', PERCEPTION_V6))
#: v7 knowledge: the grasp forecast moves before contact (one plan of descent, closing and lift from the pre-contact pose; the
#: lift-before-forecast sentence of v5 / v6 is removed so no second forecast follows the closing), the release / push or rotation /
#: hang or insertion are the three highest-priority moments, and the frame-cropping division; task-independent, no object-level criteria.
GRASP_V7 = ('- Before you descend and close on an object, forecast the grasp first, from\n'
            '  the pre-contact pose above it: one plan of the descent, the closing and the\n'
            '  lift (`with robo.forecast(...)` around the three calls as you would issue\n'
            '  them, ending the cell), and read the wrist grid: the fingers must land on\n'
            '  the object and the object must rise with them through the holding tiles;\n'
            '  then execute the three calls for real in the next cell and check\n'
            '  `holding`, or change the grasp point or depth and forecast again.  No\n'
            '  second forecast is needed between the closing and the lift.\n')
JUDGE_V7 = JUDGE_V6.replace('  forecast it first, look at the outcome, then execute.  The lift, the\n'
                            '  release, the push or rotation and the hang or insertion above are the\n'
                            '  usual instances of this rule.  After executing, judge by the real images\n'
                            '  and the robot state as below.\n',
                            '  forecast it first, look at the outcome, then execute.  The grasp, the\n'
                            '  release, the push or rotation and the hang or insertion above are the\n'
                            '  usual instances of this rule.  After executing, judge by the real images\n'
                            '  and the robot state as below.\n'
                            '- The release, a push or rotation, and a hang or insertion come first among\n'
                            '  these: their result cannot be undone, and the native feedback (`holding`,\n'
                            '  the images) shows it only after it has happened.  Forecast them even when\n'
                            '  the grasp went as planned.\n')
assert JUDGE_V7 != JUDGE_V6
PERCEPTION_V7 = PERCEPTION_V6 + ('- To judge a small region of a forecast, take the full head frame\n'
                                 "  (`f.frame('cam_head', t)`) and crop it around the target's pixel: the\n"
                                 '  `centroid` of `robo.locate`, or a point projected with `robo.camera_meta`,\n'
                                 '  scaled to the frame.  The zoom image attached to a forecast is this crop\n'
                                 '  around the last move target.  You do not need to move a wrist camera into\n'
                                 '  view before a forecast.\n')
KNOWLEDGE_V7 = ((RELEASE_ANCHOR, GRASP_V7, RELEASE_V6), (TURN_ANCHOR, '', PUSH_V5), (HANG_ANCHOR, '', HANG_V5),
                (JUDGE_ANCHOR, '', JUDGE_V7), (PERCEPTION_ANCHOR, '', PERCEPTION_V7))
KNOWLEDGE = {'v5': KNOWLEDGE_V5, 'v5h': KNOWLEDGE_V5, 'v6': KNOWLEDGE_V6, 'v7': KNOWLEDGE_V7}
KNOWLEDGE_BOUND = {'v5': MAX_KNOWLEDGE_ADDED_CHARS_V5, 'v5h': MAX_KNOWLEDGE_ADDED_CHARS_V5, 'v6': MAX_KNOWLEDGE_ADDED_CHARS_V6,
                   'v7': MAX_KNOWLEDGE_ADDED_CHARS_V7}
#: The new v7 sentences (checked against OBJECT_LEVEL_WORDS by the tests).
NEW_V7_TEXTS = (RHYTHM_V7, GRASP_V7, JUDGE_V7, PERCEPTION_V7)
#: The v6 API reference must carry the planner-fields cost note (rendered from ForecastRobotV6).
API_V6_MARK = 'returned only when the frames are rendered'
#: The v7 API reference must also carry the frame / zoom note (rendered from ForecastRobotV7).
API_V7_MARK = 'cam_head_SYNTHETIC_zoom_'
#: Words of object-level criteria that no v6 sentence may use (checked by the tests; the v5 examples keep theirs).
OBJECT_LEVEL_WORDS = ('rim', 'nest', 'tray', 'handle', 'bowl', 'mug', 'hammer', 'laptop', 'hook', 'peg')

HEAD_V0 = '''Optional foresight (a world-model service is attached to this session).  Before an
action whose physical outcome you cannot tell from the current images (will the
object follow the lift, rest on its support after release, slide or tip under a
push?), you may ask for a short synthetic video of what the cameras are likely to
show:'''
HEAD_V1 = '''Foresight (a world-model service is attached to this session).  Before a lift, a
release over a support or a container, or a push, the standard step is to forecast
it first: ask for a short synthetic video of what the cameras are likely to show
(will the object follow the lift, rest on its support after release, slide or tip
under a push?), look at it, then execute the action for real in your next call:'''
TAIL_V0 = '''  Executing directly,
without a forecast, is always allowed; forecasting is never required.'''
TAIL_V1 = '''  A forecast uses no
native actions and is not scored; executing without one is still accepted.'''

#: v1: one sentence at each knowledge anchor (same bullet style and level as the native text).
KNOWLEDGE_V1 = (
    (GRASP_ANCHOR,
     "- Before lifting what you hold, forecast the lift first (`with robo.forecast(...)`\n"
     "  around the close and the lift as you would issue them) and look at whether the\n"
     "  object rises with the fingers or stays behind; then lift for real in the next call.\n"),
    (RELEASE_ANCHOR,
     "- Before opening over a support or a container, forecast the release first (the\n"
     "  opening plus a short `hold_s`) and look at whether the object rests where it\n"
     "  should or falls aside; then open for real in the next call.\n"),
    (TURN_ANCHOR,
     "- Before a push, a slide or a rotation of something you do not hold, forecast the\n"
     "  motion first and look at whether the object moves as intended, tips or stays;\n"
     "  then execute it for real in the next call.\n"),
)


def adapter_for(variant: str = 'v0'):
    """The play adapter that renders the native prompt for ``variant``: ForecastRobot (forecast as a
    documented class method, its result types, a world-model service named) for v5 / v5h, ForecastRobotV6
    (the same plus the planner-fields cost note) for v6, else native."""
    from dataclasses import replace
    from pyrualean.robodojo_xpl_rgb import ADAPTER
    if variant not in VARIANTS:
        raise ValueError(f'Unknown forecast prompt variant {variant!r}; known: {VARIANTS}')
    if variant not in INTEGRATED:
        return ADAPTER
    from .native_forecast import ForecastRobot, ForecastRobotV6, ForecastRobotV7
    robot_cls = {'v6': ForecastRobotV6, 'v7': ForecastRobotV7}.get(variant, ForecastRobot)
    services = ADAPTER.services_novla or ADAPTER.services
    phrase = (services + ' and a world-model forecast service') if services else 'a world-model forecast service'
    return replace(ADAPTER, robot_cls=robot_cls, services=phrase, services_novla=phrase)


def control_note(variant: str = 'v0', example_delivery: str = 'first_cell') -> str:
    """The control-section paragraph of ``variant`` (v0 is the v14.1 text byte for byte)."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown forecast prompt variant {variant!r}; known: {VARIANTS}')
    if example_delivery not in DELIVERY:
        raise ValueError(f'Unknown example delivery {example_delivery!r}; known: {tuple(DELIVERY)}')
    if variant == 'v7':
        return RHYTHM_V7
    if variant in INTEGRATED:
        return RHYTHM
    text = NOTE
    if variant == 'v1':
        text = replace_once(replace_once(text, HEAD_V0, HEAD_V1), TAIL_V0, TAIL_V1)
    if variant == 'v2':
        text = text + EXAMPLE.format(delivery=DELIVERY[example_delivery])
    if variant == 'v3':
        text = text + COST
    return text


def example_panels():
    """The v2 example panels as (name, png bytes), in camera order; a real render, never regenerated here."""
    directory = Path(os.environ.get('PYRUA_FORECAST_EXAMPLE_DIR', EXAMPLE_DIR))
    try:
        return [(name, (directory / f'{name}.png').read_bytes()) for name in EXAMPLE_IMAGES]
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            'Forecast variant v2 needs the reviewed example panels. '
            'Set PYRUA_FORECAST_EXAMPLE_DIR to the directory containing them.'
        ) from exc


def _with_knowledge(text: str, additions) -> str:
    head, tail = text.split(KNOWLEDGE_MARKER, 1)
    knowledge, card = tail.split(TASK_CARD_MARKER, 1)
    for item in additions:
        anchor, before_text, after_text = item if len(item) == 3 else (item[0], '', item[1])
        knowledge = replace_once(knowledge, anchor, before_text + anchor + after_text)
    return head + KNOWLEDGE_MARKER + knowledge + TASK_CARD_MARKER + card


def _api_section(text: str) -> str:
    start = text.index('# API reference (the `robo` object)')
    return text[start:text.index(KNOWLEDGE_MARKER, start)]


def build(native: str, variant: str = 'v0', example_delivery: str = 'first_cell', native_reference: str | None = None) -> str:
    """The model-facing prompt of ``variant`` from ``native`` (for v5 / v5h: the native prompt rendered with
    ``adapter_for(variant)``); ``native_reference`` is the true native prompt the hash checks compare with."""
    if native.count(MARKER) != 1:
        raise ValueError('Native prompt anchor drift: scoring section marker')
    reference = native_reference if native_reference is not None else native
    note = control_note(variant, example_delivery)
    knowledge_added = 0
    if variant in INTEGRATED:
        if 'robo.forecast(' not in _api_section(native):
            raise ValueError(f"{variant} needs the forecast-aware API reference: render the native prompt with adapter_for({variant!r})")
        if (API_V6_MARK in _api_section(native)) != (variant in ('v6', 'v7')):
            raise ValueError(f"{variant} needs the API reference of adapter_for({variant!r}) (planner-fields cost note is v6 / v7 only)")
        if (API_V7_MARK in _api_section(native)) != (variant == 'v7'):
            raise ValueError(f"{variant} needs the API reference of adapter_for({variant!r}) (frame / zoom note is v7 only)")
        if native.count(ON_DEMAND_ANCHOR) == 1:
            shown = native.replace(ON_DEMAND_ANCHOR, ON_DEMAND_ANCHOR + note.rstrip('\n') + '\n', 1)
        else:
            shown = native.replace(MARKER, note.rstrip('\n') + '\n' + MARKER, 1)
        shown = replace_once(shown, EXC_OLD, EXC_NEW)
        before_knowledge = len(shown)
        shown = _with_knowledge(shown, KNOWLEDGE[variant])
        knowledge_added = len(shown) - before_knowledge
        if knowledge_added > KNOWLEDGE_BOUND[variant]:
            raise ValueError(f'{variant} knowledge addition exceeds its bound')
        protected = ('scoring', 'task_card')
        for word in ('Optional foresight', 'never required', 'you may ask'):
            if word in shown.split('# How the episode is scored', 1)[0]:
                raise ValueError(f'{variant} control section still carries optional wording: {word!r}')
    else:
        shown = native.replace(MARKER, note.rstrip('\n') + '\n' + MARKER, 1)
        if variant == 'v1':
            before_knowledge = len(shown)
            shown = _with_knowledge(shown, KNOWLEDGE_V1)
            knowledge_added = len(shown) - before_knowledge
            if knowledge_added > MAX_KNOWLEDGE_ADDED_CHARS:
                raise ValueError('v1 knowledge addition exceeds its bound')
        protected = ('api', 'scoring', 'task_card') if variant == 'v1' else ('api', 'scoring', 'knowledge', 'task_card')
    before, after = sections(reference), sections(shown)
    for name in protected:
        if name in before and before[name]['sha256'] != after[name]['sha256']:
            raise ValueError(f'Protected native prompt section changed: {name}')
    bound = BOUNDS[variant]
    api_added = len(_api_section(native)) - len(_api_section(reference)) if variant in INTEGRATED else 0
    if len(shown) - len(reference) - knowledge_added - api_added - (len(EXC_NEW) - len(EXC_OLD) if variant in INTEGRATED else 0) > bound:
        raise ValueError('v14 prompt addition exceeds its bound')
    return shown


def describe(native: str, variant: str = 'v0', example_delivery: str = 'first_cell', native_reference: str | None = None) -> dict:
    """What the variant changed, for the audit: strength, sizes and section hashes."""
    shown = build(native, variant, example_delivery, native_reference)
    reference = native_reference if native_reference is not None else native
    before, after = sections(reference), sections(shown)
    return dict(version=VERSION, variant=variant, strength=STRENGTH[variant], bound_chars=BOUNDS[variant],
                example_delivery=example_delivery if variant == 'v2' else None,
                chars_added=len(shown) - len(reference),
                api_changed=before.get('api', {}).get('sha256') != after.get('api', {}).get('sha256'),
                api_sha256_native=before.get('api', {}).get('sha256'), api_sha256_shown=after.get('api', {}).get('sha256'),
                control_note_chars=len(control_note(variant, example_delivery).strip('\n')),
                knowledge_changed=before.get('knowledge', {}).get('sha256') != after.get('knowledge', {}).get('sha256'),
                knowledge_sha256_native=before.get('knowledge', {}).get('sha256'),
                knowledge_sha256_shown=after.get('knowledge', {}).get('sha256'),
                protected_unchanged=all(before[n]['sha256'] == after[n]['sha256'] for n in (('scoring', 'task_card') if variant in INTEGRATED else ('api', 'scoring', 'task_card')) if n in before),
                model_facing_sha256=hashlib.sha256(shown.encode()).hexdigest())
