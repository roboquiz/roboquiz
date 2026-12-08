# Episode goals and prompt-aware task evaluation

The 18 supported tasks resolve targets from the episode layout and the actual
runtime task binding. The legacy static `target_objects.json` is not used to
guess dynamic targets or progress. An episode without a `goal_catalog` is
unevaluable for the new selection metrics; historical log files are not rewritten.

## Metrics (summary schema 4)

- `transport_stability`: normal releases / (normal releases + drops), without a
  minimum displacement requirement. Unfinished holds are excluded. The duplicate
  `post_grasp_outcome_stability` metric is no longer emitted.

- `first_selection_accuracy`: first established selection belongs to the
  initial ordered target set.
- `all_selection_accuracy`: every established selection is compared with the
  episode's complete feasible target set.
- `stage_transition_accuracy`: first choice after an actual stage completion
  belongs to its explicitly logged next target set. Wrong distractors count in
  the denominator. An unfinished episode with no next choice is stagnation.
- Grasp, sustained push, and physical button press are selection events. They
  are logged as `target_selection`; score and goal transitions cannot invent
  a selection. Unknown labels remain unevaluable.
- `goal_state` updates the next set after loss/recovery. Reused objects remain
  legal when the next stage requires them (especially the blue confirmation key).
- Native score predicates are evaluated as AND/OR trees to identify the actual
  completed objects, rather than associating a stage with the most recent grasp.

## Seven prompt tasks

| Task | Process score | Order and final condition |
|---|---|---|
| classify_objects_by_language | 10 / 40 / 100 | Category groups in either order; use scene mapping, actual counts; native basket geometry and home |
| cover_blocks | 0 / 0 / 5 / 15 / 30 / 100 | Cover spatial left to right; uncover prompt color order; actual covering cup is the next target; home |
| fold_clothes | 20 / 50 / 100 | Prompt order of sleeve/lower folds; native garment geometry, release, home |
| pack_mixed_objects_into_box_v1 | 25 / 50 / 75 / 100 | Manifest A–D order; measured box containment, real lift >= 4.5 cm, release, stable 0.4 s; home; no preferred orientation |
| play_stacking_toy | 10 / 30 / 60 / 100 | Prompt shape groups mapped to actual blocks and native peg geometry; finish group before starting next; home |
| set_button_colors | 15 / 30 / 100 | Either button first; real down/up cycle changes color red→blue→green. One correct color earns 15, both earn 30. Both correct, fully released and without finger contact earns 100 immediately; extra presses may be corrected |
| store_tools_in_toolbox | 25 / 50 / 75 / 100 | Manifest tool order; native slot/containment and release; home |

Strict order violations are latched for the episode. Completing the missing
earlier stage afterward cannot recover score or success. The valid prefix score
is retained. Stage `lost` conditions ignore gripper opening alone. Final reward
is emitted once and has no `lost` event.

Pack containment uses actual transformed object bounding vertices, native
box_bottom functional geometry, and floor/rim heights. Stability is linear speed
<= 0.01 m/s and angular speed <= 0.15 rad/s (an angular speed limit does not
prescribe an orientation). These are conservative bounding-volume checks; they
do not substitute a visual/image detector for physical state.

## Binding and logging

Each prompt task requires `SINGLE_LAYOUT` for a one-environment rollout, or an
`evaluation_episode_dirs` list on the environment. The sibling `scene_manifest.json`
is validated against the layout SHA256. Buttons also require
`task_initial_state.json`. Missing contracts or contact evidence are errors,
not assumed successful measurements.

The evaluation entrypoint binds goals after native reward/score registration
and before policy rollout. `goal_catalog`, `goal_transition`, `goal_state`,
`order_violation`, `target_selection` and score/final-reward events are written
into the normal actions JSONL. Existing metric stability and kinematic outputs
retain their definitions.

The remaining eleven native tasks retain their original official reward/score
predicates. Their goal sets use actual layout counts, native success witnesses,
reference-trajectory ordering for imitate, valid missing-symbol solutions for
equation, and the registered conveyor target predicate.
