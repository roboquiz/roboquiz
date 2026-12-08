# Optional prediction tool: explicit control conditions v2

This isolated version preserves native Python, motion, feedback, nudges and finish.
It replaces silent short-prefix success with a coverage check before inference.
The world-model server protocol and Ctrl-World step50000 checkpoint stay unchanged.

`predict_video(action_plan, horizon_s=5.12, reason=...)` accepts either a measured
pose hold, a verified last-command hold, or one native deterministic prefix with
an explicitly declared final-target hold. These conditions never execute actions.

```json
[{"method":"hold_current_pose","kwargs":{"duration_s":7.68}}]
```

This explicitly commands both measured arm joint positions and both measured
gripper openings constant. It makes no assertion about unknown prior commands.
`hold_current_targets` instead binds the exact last observed SDK command; before
any verifiable command it refuses the request. These names are prediction
conditions, not additional methods on the native Python robot.

```json
[
  {"method":"move_to","kwargs":{"xyz":[0.1,-0.15,0.95],"arm":"right","gripper":1}},
  {"method":"hold_last_target","kwargs":{"until_s":7.68}}
]
```

The move's existing deterministic body is compiled without duplicate interpolation.
At its feedback boundary the forecast explicitly switches to holding its final
compiled joint14 target. This does not claim that native settling or grasping
succeeded. The real native executor retains its stopping tests; differences in
actual issued controls are recorded as condition mismatch, rather than silently
reusing a forecast for another plan. Future-feedback-dependent native sequences
and branches remain unsupported.

Requested5.12s requires128 covered25Hz controls. If the explicit condition or
remaining native action allowance cannot cover them, `insufficient_plan` reports
requested and available coverage before any world-model inference. No short
video is returned as successful long-horizon service. The model's maximum7.68s,
25 denoising steps, seed0, 16 tool attempts and64 model windows remain unchanged.

One extension to7.68s is allowed only if the original full plan already declares
enough conditions. Compatible native windows are cached; any changed partial
window is recomputed and reported. Each fresh prediction reanchors to real
history; later generated windows are explicitly synthetic. Real execution retires
the old prediction. A5.12s-only condition does not authorize an implicit extension.

Qualification includes native execution parity, full128/192-control coverage,
rejection before inference, target provenance, real-state invariance, literal
forecast-image routing, feedback-branch rejection and stale-plan binding. Scripted
engineering calls are separately labeled and never count as voluntary agent use.
Historical narrow-prefix results and already running cases remain unchanged.
New tool versions are analyzed separately on the originally fixed case identities.
