"""Minimal v12 replacements of v10's one-action prediction boundary."""
from . import stage_prompt
from .fragment import NOTE
from .prompt_integration import replace_once, sections

VERSION='complete_fragment_stage_prompt_v12'


def build(native):
    text=stage_prompt.build(native)
    text=replace_once(text,'normal plan/code tool reply, briefly mark key_physical_node, prediction_applicable,',
        'python or submit_stage reply, briefly mark key_physical_node, prediction_applicable,')
    text=replace_once(text,'In an enabled-backend run, your selected prediction must succeed with at least one',
        'execute_plan accepts only plan_id, decision, basis (<=400 characters) and accept_evidence_limits; '
        'do not repeat stage_selection in that decision.\nIn an enabled-backend run, your selected prediction must succeed with at least one')
    text=replace_once(text,'submit one grounded native action plan.',
        'submit the complete grounded candidate fragment matching your observable_check. It may contain several literal native calls.')
    start='The default forecast covers the FULL known declared condition within the existing'
    end='unknown feedback-dependent later actions are not fabricated.'
    a=text.index(start);b=text.index(end,a)+len(end)
    text=text[:a]+NOTE+text[b:]
    text=replace_once(text,'original native method with real feedback; forecast-only holds are not played\nback.',
        'original native methods with real feedback; forecast-only control hypotheses are not played back. '
        'Changed timing or remaining controls stop the unexecuted suffix and return real feedback for a new decision.')
    text=replace_once(text,'- After real closing feedback, a chosen lift preview can ask whether the object follows, slips or collides; it does not prove grasp success.',
        '- A candidate grasp-follow check may include grounded close then lift, before either action executes. This assumes a control sequence, not that the grasp succeeds; alternatively split at real closing feedback.')
    text=replace_once(text,'- Before an uncertain release, a chosen preview can include opening plus an explicit condition hold to inspect support or falling.',
        '- For a release check, submit the complete grounded descend/open/retreat fragment. If the check requires additional observation after retreat, state that missing condition; no fixed wait is automatically added.')
    before,after=sections(native),sections(text)
    for name in ['api','scoring','task_card']:
        if before[name]['sha256']!=after[name]['sha256']:raise ValueError('Protected native section changed')
    return text
