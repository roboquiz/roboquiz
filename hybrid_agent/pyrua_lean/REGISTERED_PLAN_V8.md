# Optional registered native plans, v8

This is a separate interface release, based on `5b8cba19ca2b4c5497b96e3f9b248efa0a3b4624`.
It is **disabled in every frozen v7 C0/C1/B1 episode**. It has not been evaluated
for natural adoption, success rate or world-model benefit.

Enable explicitly with `episode --plan-registry`, or `install(...,
plan_registry=True)`. The default remains false. Existing pool manifests do not
pass this switch. The episode metadata records the switch and interface version.
Do not mix this release into just one arm of the v7 prompt comparison.

## Contract

1. `register_plan(action_plan)` accepts one literal grounded `move_to` or
   `set_gripper`, optionally followed by one `hold_last_target` conditioning
   hypothesis. It binds the real snapshot (including RGB, measured state, client
   step, instruction, gripper-command memory and last issued targets), resolved
   native defaults, normalized arguments and a content hash. Registration makes
   no real action and no ACWM request. Feedback-dependent later operations,
   loops, arbitrary Python segmentation and hidden continuation are refused.
2. Optionally call `predict_plan(plan_id, horizon_s, reason)`. The same stored
   parameters and real anchor enter the existing model-independent client. The
   default is 5.12 s, maximum 7.68 s. Existing call/window bounds, explicit
   coverage checks, real reanchoring, autoregressive window labeling, full MP4s,
   timestamped synthetic PNGs and image delivery apply unchanged. A too-short
   condition is refused before inference. Forecast conditioning holds are
   hypothetical; they are not a claim about feedback-dependent native stopping.
3. `execute_plan(plan_id)` explicitly runs the **original native method through
   one normal Python cell**. Original settling, gripper stopping, real feedback,
   action accounting and Python-call budget apply. Compiled joint targets and
   forecast-only holds are never replayed. The return identifies the executable
   native call and scope. A consumed registration cannot be silently retried.
4. If a plan was predicted, execution requires all returned panel PNG hashes in
   a subsequent actual HTTP200 model request. Delivery is logged separately from
   understanding. A mixed prediction/action reply refuses every Python, finish
   and registered execution call regardless of order; nothing is queued. The
   next reply must explicitly request execution. A failed forecast does not
   force a successful forecast before native execution.
5. Any changed real anchor or modified stored plan is refused. A changed plan
   needs a new ID. Direct native Python remains unrestricted by registration;
   a state-advancing Python cell invalidates old registrations when next used.
   A later prediction does not authorize a mismatched earlier plan.

Tool discovery is symmetric for an eventual v8 B/C comparison: both have
`register_plan`/`execute_plan`; only C has prediction tools. Ordinary Python
remains available to both. No automatic prediction, candidate enumeration,
scoring or extra review request is added. API token/cost and GPU ledgers are
not reset.

## Validation and limits

Offline fixtures verify exact native action parity (including blocked-gripper
feedback and the absence of invented hold execution), preserved Python-call
limits, stale/changed-plan rejection, no future-feedback compilation, B tool
availability and the actual PNG-before-execution barrier in both tool orders.
These are routing fixtures, not model capability or task-outcome evidence.

The Linux pool tests use `/proc`; macOS failures in those tests do not qualify
the Linux release. Run the complete forecast suite in the existing isolated
CPU-only Linux container before declaring Linux qualification.

Stage-aware frame selection, model-facing forecast-retirement notices and
latency/cache policy are deliberately separate future switches. This release
does not change them. Exact PNG acknowledgement currently requires the
experiment's native-resolution `image_max_side=0` setting; a resized image
cannot satisfy a receipt by claiming the unresized hash.

## Rollback

Keep the current source path and commit immutable. To disable this interface,
omit `--plan-registry`; to reproduce the frozen experiment use the immutable
v7 source `5b8cba19...`, not this development checkout. Preserve all old outputs
and version identities. No new expensive v8 episode is authorized by a CPU PASS.
