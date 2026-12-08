"""v13 changes only reference-match/continuation wording of the v12 prompt."""
from .fragment_prompt import build as v12_build
from .fragment import NOTE as V12_NOTE
from .continuation import NOTE
from .prompt_integration import replace_once

VERSION='native_fragment_continuation_prompt_v13'


def build(native):
    text=replace_once(v12_build(native),V12_NOTE,NOTE)
    return replace_once(text,
        'Changed timing or remaining controls stop the unexecuted suffix and return real feedback for a new decision.',
        'Normal early stopping and real-state replanning do not cancel confirmed remaining actions. '
        'Native failure/end, explicit per-call requires predicates or review_after checkpoints return real feedback before the suffix. '
        'Old synthetic video loses exact correspondence on mismatch and is never retimed to hide it.')
