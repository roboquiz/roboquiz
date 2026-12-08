"""Public, answer-independent high-level action contracts shared by all models."""

from __future__ import annotations

import copy

from . import Native16Invalid

ACTION_CONTRACT = (
    "Give one next high-level goal from the full dictionary. A macro can include "
    "the approach, grasp, regrasp, transport, alignment and release needed to attain "
    "its named goal; do not answer with a low-level motion or a whole remaining plan. "
    "Advance a currently missing goal or repair a specific current defect while "
    "preserving correct relationships that can be retained. Do not move a correct "
    "object without a goal, undo a valid subassembly merely to rebuild it, repeat "
    "completed work, or wait when work remains. Follow the original instruction's "
    "order and outstanding handover/release obligations. IDs name scene instances "
    "and symbolic target regions; use exactly the listed keys and finite values. "
    "Dictionary membership does not mean an action is currently valid. If the "
    "native episode has actually terminated successfully, the only next action "
    "is STOP; this does not assert that unmeasured historical obligations occurred."
)

DEFINITIONS = {
    "PLACE_DIGIT_ON_PAD": "Place or realign this digit on the specified pad with the required task orientation; includes grasping, transport, orientation correction and release. Digits can be handled in any order.",
    "SORT_INTO_CONTAINER": "Place this object in the specified category basket at the required height. This includes removing it from a wrong basket or lowering a too-high placement; category/object handling order is free.",
    "PLACE_IN_CONTAINER": "Place or restore this instance in the named basket. In the imitation task retain the demonstrated target order and already-correct prefix; demonstrated-side objects may only be restored after the demonstration is complete.",
    "REMOVE_FROM_CONTAINER": "Remove an object that entered MAIN_BASKET too early and put it stably outside, retaining the correct demonstrated prefix. This is not permission to remove a correctly completed prefix object.",
    "COVER_BLOCK": "Invert and use an available cup to cover this block, retaining all other covering relationships required by the current ordered stage. The object is the block, not the chosen cup.",
    "UNCOVER_BLOCK": "Move the covering cup off this block while retaining other required covering relationships. Follow the instruction's uncovering order; the object is the block.",
    "INVERT_CUP": "Correct this cup's inverted orientation, including lifting and replacing it if necessary, while retaining required covering relationships.",
    "PRESS_BUTTON": "Perform exactly one downward press of this button, crossing the registered down threshold. This does not stand for all remaining presses; honor the card counts and blue-confirmation order.",
    "RELEASE_BUTTON": "Remove pressure from this button and let it return fully to the released, counting-ready state. This is a button release, not a gripper-opening command.",
    "PACK_OBJECT": "Place this object into BOX with its front LEFT and the required box-relative orientation, and release it. Follow the original object order; the macro includes correcting an unfinished placement.",
    "ALIGN_BOX": "Correct BOX to an upright pose with its long axis left-to-right while retaining correctly packed objects where possible. Do not rotate an already-correct box without a task need.",
    "RELEASE_OBJECT": "Complete placement and actual release of this currently held object at its named target before advancing to a later ordered object. An open-gripper command alone is not a claim that release occurred.",
    "STORE_TOOL": "Place this tool in its matching toolbox slot, align it to the full required slot pose and release it, following the original tool order. Regrasping an incompletely aligned tool is included.",
    "ALIGN_TOOL": "Correct the full pose of this tool already positioned in its matching slot. Native equivalent slot orientations are accepted; only a tool with a real current pose defect needs correction.",
    "PLACE_TOY_PIECE": "Place or repair this piece on its matching peg, aligned with its group and fully seated. Complete the four-piece group, then three, two and one; incomplete pieces within the current group have no fixed order.",
    "FOLD_SLEEVE": "Fold or repair the named sleeve to its opposite chest region using the reference fold. Follow left sleeve, right sleeve, lower garment order; do not refold a correct sleeve without a defect.",
    "FOLD_HEM": "Fold the lower garment toward the shoulder region and align both hem sides and the shoulder line after both sleeves are correctly folded.",
    "HANG_MUG": "Hang or adjust this mug by its handle on any compatible rack support with the required height and direction. Mugs have no fixed handling order or hidden unique hook assignment.",
    "STACK_BOWL": "Place this bowl ON_TOP of the specified bowl, including needed grasp and alignment. Retain an existing correct two-bowl substack when adding the third bowl. This dictionary does not include dismantling/reordering a correct substack or moving the whole substack.",
    "ALIGN_BOWL": "Correct this bowl's upright orientation for its current stacking role while retaining correct stacking relations where possible. Do not realign a bowl whose role-specific orientation is already valid.",
    "HANDOVER_KEY": "Complete pickup and transfer of the key into the other hand before insertion. This macro includes reacquiring, moving, orienting and positioning for handover; a lift alone is not a completed transfer.",
    "INSERT_AND_TURN_KEY": "After the required handover, align, insert and turn the key to the target slot angle. Includes the preparation needed for this goal.",
    "ALIGN_KEY_TO_SLOT": "After the required handover, correct key position and orientation for insertion into KEY_SLOT when alignment is currently deficient.",
    "TURN_INSERTED_KEY": "Turn a key already inserted to the required depth, XY position and upright orientation when only the target turn remains deficient; honor the prior handover obligation.",
    "PLACE_TOWER_COMPONENT": "Place this component at the specified support and layer. Complete viable lower support before placing a bridge or higher component; retain necessary existing supports, using another permitted support branch only after its replacement support is ready.",
    "ALIGN_TOWER_COMPONENT": "Correct this component's current upright or support-axis defect for a viable tower branch while retaining the correct structure. Do not rotate a component already valid in its role.",
    "RELEASE_GRIPPERS": "Open the grippers only when a real outstanding task release/opening requirement remains and the corresponding placement goals are ready. Object is null and parameter is empty.",
    "RETURN_ARMS": "Return the arms to the required origin only after the task's current goal geometry and other preceding obligations are satisfied. Use only when the task requires a return and the arms have not yet returned. Object is null and parameter is empty.",
    "WAIT": "Wait only for an already-satisfied registered check or a justified ongoing native stability guard to advance. Do not use waiting in place of missing work or unknown evidence. Object is null and parameter is empty.",
    "STOP": "Stop after actual native successful termination has been established. A progress score or a default success flag alone does not establish termination. Object is null and parameter is empty.",
}


def describe_operators(operators):
    result = copy.deepcopy(operators)
    for row in result:
        if row["skill"] not in DEFINITIONS:
            raise Native16Invalid("public_operator_definition_missing:" + row["skill"])
        row["definition_en"] = DEFINITIONS[row["skill"]]
    return result
