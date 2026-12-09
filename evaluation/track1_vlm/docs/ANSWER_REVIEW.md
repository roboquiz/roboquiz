# Track 1 answer review (RoboQuiz 600-scene release)

Every reference answer of the initial VQA (in-episode A/B/C1 items and the shared v3 bank A5/A6/C4) is computed
from the case's own zero-model reset on RoboQuiz's simulator: the scene is reset once without any model, the
automatic oracle measures poses, geometry and camera evidence, and the frozen case calibration adds only what it
cannot measure (an object's colour, a box's opening state, whether a digit is readable in a view). No numeric
answer is copied from the paper release; this file lists how the result compares with it.

## Bank

The bank has 478 case records (ID 120, V 120, S 120, B 118). Of these, 438 contain shared questions and
433 have at least one eligible shared question. In total, 1,981 of 2,530 shared questions are eligible.

The shared A5/A6/C4 templates do not apply to `imitate_sorting_sequence` or `match_and_pick_from_conveyor`.
Their 40 records have empty question lists. All shared questions for `solve_equation` B1–B5 are ineligible
in the three-row layouts. These cases still have separate in-episode initial probes.

| setting | group | eligible | ineligible |
|---|---|---:|---:|
| B | A5 | 196 | 128 |
| B | A6 | 150 | 13 |
| B | C4 | 133 | 5 |
| ID | A5 | 210 | 120 |
| ID | A6 | 158 | 7 |
| ID | C4 | 138 | 2 |
| S | A5 | 203 | 127 |
| S | A6 | 156 | 9 |
| S | C4 | 127 | 13 |
| V | A5 | 215 | 115 |
| V | A6 | 160 | 5 |
| V | C4 | 135 | 5 |

An ineligible question is one the scene does not support (the object is not clearly visible in the head camera,
the two grippers are nearly equidistant, ...); it is kept with its reason and never asked.

## Against the paper release's bank

The paper release's bank has 327 cases; 327 cases have the same case id in both
and are compared question by question; 151 cases are new.
Thresholds: 2 cm for points and centres, 8 px for image points, 10° for angles, max(1 cm, 10%) for sizes,
identical labels and masks.

| verdict | questions |
|---|---:|
| same_ineligible | 374 |
| same_labels | 766 |
| within | 596 |

No answer moved beyond its threshold and no question changed eligibility.

## Case calibration

- 431 cases carry the paper release's row of the same case (same episode and layout); every value is
  re-bound to this release's capture images.
- 8 cases have a visual review of their own capture (`docs/case_calibration_reviews.json`).
- 40 cases need no calibration value: the oracle measures everything their questions ask.

Exclusions (the question is kept but never asked):

| case | question | reason |
|---|---|---|
| `arrange_largest_number/ID1` | `observation_conditional_complete_plan` | required_observable_evidence_false: digit_3:any:readable |
| `arrange_largest_number/ID1` | `visible_goal_relative_order` | required_observable_evidence_false: digit_3:any:readable |
| `arrange_largest_number/ID1` | `visible_head_left_to_right` | required_observable_evidence_false: digit_3:cam_head:readable |
| `arrange_largest_number/ID2` | `observation_conditional_complete_plan` | required_observable_evidence_false: digit_1:any:readable, digit_4:any:readable |
| `arrange_largest_number/ID2` | `visible_goal_relative_order` | required_observable_evidence_false: digit_1:any:readable, digit_4:any:readable |
| `arrange_largest_number/ID2` | `visible_head_left_to_right` | required_observable_evidence_false: digit_1:cam_head:readable, digit_4:cam_head:readable |
| `arrange_largest_number/ID3` | `visible_head_left_to_right` | required_observable_evidence_false: digit_0:cam_head:readable |
| `hang_mugs/ID1` | `visible_handle` | required_observable_evidence_false: mug2:cam_head:handle_visible |
| `hang_mugs/ID5` | `visible_handle` | required_observable_evidence_false: mug2:cam_head:handle_visible |
| `play_stacking_toy/ID4` | `complete_plan` | required_observable_evidence_false: block2:any:shape, block3:any:shape |
| `play_stacking_toy/ID5` | `complete_plan` | required_observable_evidence_false: block4:any:shape |
| `push_T/ID2` | `centers_3d` | Independent three-view review: the movable red T block's full extent and overall geometric center are not recoverable to the required 0.02 m accuracy because gripper occlusion hides most of the shape; wrist views do not supply the missing geometry. The gray T pad remains visible. |
| `push_T/ID5` | `centers_3d` | Independent three-view review: the movable red T block's full extent and overall geometric center are not recoverable to the required 0.02 m accuracy because gripper occlusion hides most of the shape; wrist views do not supply the missing geometry. The gray T pad remains visible. |
| `arrange_largest_number/B1` | `observation_conditional_complete_plan` | required_observable_evidence_false: digit_2:any:readable |
| `arrange_largest_number/B1` | `visible_goal_relative_order` | required_observable_evidence_false: digit_2:any:readable |
| `arrange_largest_number/B1` | `visible_head_left_to_right` | required_observable_evidence_false: digit_0:cam_head:readable, digit_2:cam_head:readable |
| `arrange_largest_number/B3` | `digit_color` | required_observable_evidence_false: digit_3:any:visible, digit_3:any:color |
| `arrange_largest_number/B3` | `observation_conditional_complete_plan` | required_observable_evidence_false: digit_2:any:readable, digit_3:any:readable |
| `arrange_largest_number/B3` | `total_digit_count` | required_observable_evidence_false: digit_3:any:visible |
| `arrange_largest_number/B3` | `visible_goal_relative_order` | required_observable_evidence_false: digit_3:any:visible, digit_2:any:readable, digit_3:any:readable, digit_3:any:digit, digit_3:any:digit |
| `arrange_largest_number/B3` | `visible_head_left_to_right` | required_observable_evidence_false: digit_2:cam_head:readable |
| `arrange_largest_number/B5` | `observation_conditional_complete_plan` | required_observable_evidence_false: digit_0:any:readable |
| `arrange_largest_number/B5` | `visible_goal_relative_order` | required_observable_evidence_false: digit_0:any:readable |
| `arrange_largest_number/B5` | `visible_head_left_to_right` | required_observable_evidence_false: digit_0:cam_head:readable |
| `hang_mugs/B2` | `mug_relative_position` | Mug colours are white, bright yellow, black, white: two whites and an unnameable black leave no pair of uniquely coloured palette mugs for this template |
| `hang_mugs/B3` | `mug_relative_position` | No two head-visible mugs have unique palette colors (two bright yellow mugs; black is outside the template palette), so the relation question has no valid subject/reference pair. |
| `hang_mugs/V1` | `visible_handle` | required_observable_evidence_false: mug2:cam_head:handle_visible |
| `hang_mugs/V2` | `visible_handle` | required_observable_evidence_false: mug2:cam_head:handle_visible |
| `hang_mugs/V5` | `visible_handle` | required_observable_evidence_false: mug2:cam_head:handle_visible |
| `mirror_pair_layout/B2` | `placement_order` | single_loose_object: the question asks whether either of two loose objects may be placed first; this behavior variant has one loose object |
| `mirror_pair_layout/B3` | `placement_order` | single_loose_object: the question asks whether either of two loose objects may be placed first; this behavior variant has one loose object |
| `play_stacking_toy/B1` | `complete_plan` | required_observable_evidence_false: block7:any:shape |
| `play_stacking_toy/B4` | `complete_plan` | required_observable_evidence_false: block3:any:shape |
| `play_stacking_toy/V5` | `complete_plan` | required_observable_evidence_false: block5:any:shape |
| `push_T/S1` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/S2` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/S3` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/S4` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/S5` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/V1` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/V2` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/V3` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/V4` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `push_T/V5` | `initial_relation` | required_observable_evidence_false: target_t:cam_head:visible |
| `solve_equation/B1` | `complete_plan` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B1` | `displayed_equation` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B1` | `empty_equation_pad_center` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B1` | `missing_symbol` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B2` | `complete_plan` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B2` | `displayed_equation` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B2` | `empty_equation_pad_center` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B2` | `missing_symbol` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B3` | `complete_plan` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B3` | `displayed_equation` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B3` | `empty_equation_pad_center` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B3` | `missing_symbol` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B4` | `complete_plan` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B4` | `displayed_equation` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B4` | `empty_equation_pad_center` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B4` | `missing_symbol` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B5` | `complete_plan` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B5` | `displayed_equation` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B5` | `empty_equation_pad_center` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |
| `solve_equation/B5` | `missing_symbol` | three_equation_scene: the question reads one equation row with one empty pad; this behavior variant shows three rows, each with its own empty pad |

## Cases without a qualified reset

| case | reason |
|---|---|
| `hold_water_mug/B4` | upstream data: the episode manifest (eval_scenes/hold_water_mug/ood/behavioral/episode_3/scene_manifest.json) names layout_sha256 a06e3c505cbf..., but its layout.json hashes to f76f99eb97d5...; RoboQuiz's own episode loader (evaluation/track3_policy/episode_binding.py) refuses the episode |
| `hold_water_mug/B5` | upstream data: same defect in episode_4 (manifest names db7f11a24b46..., layout.json hashes to cc3c9d48ae83...) |
