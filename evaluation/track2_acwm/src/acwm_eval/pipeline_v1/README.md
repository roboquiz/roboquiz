# Metric execution v1

Use an absolute PYTHONPATH pointing to acwm/src and the registered interpreter:
`python -m acwm_eval.pipeline_v1 plan --spec /absolute/spec.json`.
The package also declares `acwm-eval`; existing environments need not be reinstalled.

CPU experiments use benchmark2027_local_job_v2; current GPU2 jobs use the committed
compatible local_job_v4 (exact holder checks and temporary live lease), with an
existing active claim, unique identity/parent/reason, explicit CPU or GPU2.
Commands: plan, prepare, read, score, verify, report. Output paths are explicit,
immutable, outside Git. plan and score never construct a model. Read inputs are
allowlisted RGB/time, not HDF5/GT states. Historical clean controls are imported
by hash only as historical/equivalence evidence, never substituted for indomain.

Add a task by setting dataset adapter, profile, subset, episode IDs and
capabilities in the spec task registry. No task-specific Python branch is needed.
Example: "new_task": {"adapter":"curated_v3","profile":"head_320x256_dt024_v1",
"subset":"indomain","episodes":[100,101],
"capabilities":{"rgb_time":"verify_per_episode",
"gt_robot_mask":"estimated_SAM_review_required"},"qualification":"NOT_INDEPENDENTLY_QUALIFIED"}.

Protocol fixes metric formulas and reader versions; profile fixes camera/time/
resize; task registry fixes capabilities; cohort fixes actual material. Unknown
tasks are unsupported. A new camera needs reviewed prompt compatibility, not a
silent fallback. Scores and simulation controls are not model predictions.
A3 is set-level; A6 publishes raw/motion/gate; B2 uses only reviewed GT masks,
never candidate masks. No pixel mask accuracy is claimed.

Failure recovery: preserve node and recorder evidence; use a new identity and
output directory after a concrete minimal repair, recheck content/time/hash,
then continue from compatible valid nodes. At most three evidence-backed tries
per root cause. Measurement counterexamples narrow validity, not score formula.

## P3 bounded native replay lane
P3 uses separate thin CLIs (p3_input_audit, rigid_replay, p3_reference_qualification,
p3_native_action_binding, p3_service_prediction, p3_paired_score) rather than
changing historical B3/C3 modules. The scored pilot capability is currently the
dual-X5, fixed-head/multiview 49-frame, dt=.24s, six-chunk profile. This is not
an arbitrary-robot or arbitrary-horizon adapter. Task class, seed, objects,
layout, source controls and intervention are explicitly registered in the
cohort; the FK adapter binds X5 URDF/config and calibrates against observed EE
poses before reconstructing actions. A different robot/profile must be
registered and qualified, never silently interpreted as this profile.

Reference-only code may read HDF5/state/contact to establish eligibility.
The prediction service receives initial RGB, the registered action array,
public instruction and fixed seed only. It never receives future reference
RGB or physical trajectories. Each branch is verified before scoring with
the pinned WorldSimProbe functions. CPU uses local_job_v2; GPU uses v6,
including v5 single-GPU process guard and a required PASS result. All stages
retain parent/reason and immutable outputs. Input adapter extension does not
inherit a task-specific reader's query/segmentation qualification.

Adding a P3 scene: audit native controls/layout/time/success/contact capability;
register at most two interventions and one no-contact design; qualify actual
reference/repeat before prediction; bind the existing robot/profile or record
its missing capability; run exact fixed model and scorer only for eligible
inputs. No extra task_name branches are needed for the native replay. If a
new reader or collection scheme exceeds the bounded pilot, retain the
qualified upstream node and report its exact downstream gap.
