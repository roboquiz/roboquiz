"""Common model-facing prompt for v10 real-only and selected-forecast review."""
from .prompt_integration import (integrated,replace_once,sections,NEW_TOOLS_B,NEW_BATCH_B,
    GRASP_ANCHOR,RELEASE_ANCHOR,TURN_ANCHOR)

VERSION='shared_self_marked_stage_prompt_v10'
NUDGE=('The episode is not over. Continue with an available tool: native python with a brief structured stage_selection; '
       'optional submit_stage for a supported grounded plan and review; execute_plan for the current reviewed plan; '
       'or finish. Forecast is not required. Use the actual real/synthetic evidence returned; comments do not replace structured choices.')

TOOLS=(
    'using native `python(code, stage_selection)` for observations, computation and direct actions; '
    '`submit_stage(action_plan, stage_selection)` for a registered unexecuted plan and review; '
    '`execute_plan(plan_id, decision, basis, accept_evidence_limits)` for the next explicit registered-plan decision; '
    'and `finish` to request an end. Native motion still uses the original Python APIs and real feedback. '
    'Each Python call executes your code')
BATCH=(
    'Combine deterministic operations and real-feedback checks in ordinary Python cells. '
    'Every Python request MUST briefly declare the current segment using stage_selection, including a choice of no prediction, '
    'an execute_until boundary and the still-unexecuted stop_before action (empty if none). '
    'If uncertain physical consequences could change your action, you may end the cell BEFORE that stage and '
    'submit one grounded native action plan. An external model cannot run midway through an arbitrary Python cell; '
    'future grasp/contact/stopping feedback is not known in advance. No program is automatically split or resumed.')
FLOW='''# Structured physical-stage choices

Task importance alone does not make world-model prediction appropriate. In your
normal plan/code tool reply, briefly mark key_physical_node, prediction_applicable,
request_prediction, effect_kind, observable_check, selection_basis, execute_until
and stop_before. The structured declaration is required for EVERY Python request,
including observation or computation. Missing/invalid declarations refuse the
entire cell and consume one normal Python attempt. Comments alone do not count.
No detailed
private reasoning or extra question-and-answer round is requested.

Choose the execution boundary BEFORE writing the cell. execute_until says where
THIS segment ends using real feedback. stop_before names the next unexecuted
action to consider for prediction, or is empty if none. A safe prefix may execute
an approach/close with request_prediction=false and stop_before="lift the object".
After real feedback, submit a grounded lift plan if you choose prediction. That
later action is not executed, compiled, forecast or queued by the safe prefix.
request_prediction refers to the current submitted action, not a promise that a
future Python cell will query. Never put a whole long procedure in a cell and
append a key-node comment after the physical action. The harness does not infer
physical risk, parse/split arbitrary Python, save a stack or resume a program.

Use prediction for an observable uncertain physical effect when it could change
the decision: object following/slipping during a lift, collision during carrying,
support/falling after release, displacement/alignment/tipping during pushing or
rotation, or an articulated object reaching the intended state. Localization,
logical computation and reading are not forced into ACWM. You may decide that a
stage needs no forecast. Routine/direct actions remain available through Python.

For a chosen registered plan, submit_stage never acts. It returns current REAL
views and, when you selected prediction and the backend is enabled, timestamped
SYNTHETIC future panels. Some experimental conditions return REAL-ONLY control
review; that is explicitly not a forecast. The registration, review opportunity
and next-decision interface are the same. Read the actual evidence type returned.

A reply containing submit_stage cannot execute Python, execute_plan or finish in
that same batch. Refused calls are never queued. Inspect the images in the NEXT
normal model request, then explicitly execute the same registered plan with a
brief observable basis and accept_evidence_limits=true, revise it or abandon it.
In an enabled-backend run, your selected prediction must succeed with at least one
valid future frame before registered execution. Failed/unsupported forecasts are
recoverable feedback, not permission to execute an old plan or a requirement to
retry forever. Explicitly make a new grounded choice if you revise the plan.

The default forecast covers the FULL known declared condition within the existing
7.68s model/resource bound. 5.12s is a reference, never a minimum or automatic tail
cutoff. Use preview_mode=partial only for a deliberate local preview. Coverage,
uncovered parts, internal padding, model temporal resolution and actual displayed
timestamps are returned. An anchor/repeated frame is not valid foresight. Only one
native deterministic prefix and an optional explicit hold hypothesis are supported;
unknown feedback-dependent later actions are not fabricated.

Changed plans need a new ID, their own choice and their own review. Old synthetic
pixels do not authorize a changed plan. Executing a registration invokes the
original native method with real feedback; forecast-only holds are not played
back. After real execution use fresh real observations. Synthetic images never
replace native task-success predicates.

The gate covers the registered route. Native Python remains available after a
valid declaration; direct motion choosing no prediction is logged as outside
registered-gate coverage, not silently treated as verified prediction use.
Declarations state the model's chosen boundaries; the harness cannot certify
the physical meaning of arbitrary Python. Format refusals and actual executions
are counted separately. There are at most256 valid stage submissions and512
submit/decision attempts, including refusals, within the original episode limits.
Code comments alone do not implement or satisfy structured gating.
'''
FOOTER='''

# Structured stage choice and review

Briefly declare your physical-stage choice in the tool arguments. Choose prediction
only when applicable and useful. A selected registered forecast requires actual
future pixels, later image delivery and your next explicit decision. Ordinary
native Python remains available and its uncovered path is separately recorded.'''


def build(native):
    text=integrated(native,False)
    text=replace_once(text,NEW_TOOLS_B,TOOLS)
    text=replace_once(text,NEW_BATCH_B,BATCH)
    text=replace_once(text,'# How the episode is scored',FLOW.strip()+'\n\n# How the episode is scored')
    marker='# Operating knowledge for RoboDojo:'
    head,tail=text.split(marker,1);knowledge,card=tail.split('# Task card',1)
    for anchor,note in [
        (GRASP_ANCHOR,'- After real closing feedback, a chosen lift preview can ask whether the object follows, slips or collides; it does not prove grasp success.\n'),
        (RELEASE_ANCHOR,'- Before an uncertain release, a chosen preview can include opening plus an explicit condition hold to inspect support or falling.\n'),
        (TURN_ANCHOR,'- Before an uncertain push, rotation or door/lid motion, a chosen preview can inspect displacement, alignment, obstruction or tipping.\n')]:
        knowledge=replace_once(knowledge,anchor,anchor+note)
    text=head+marker+knowledge+'# Task card'+card+FOOTER
    before,after=sections(native),sections(text)
    for name in ['api','scoring','task_card']:
        if before[name]['sha256']!=after[name]['sha256']:raise ValueError('Protected native prompt changed: '+name)
    return text
