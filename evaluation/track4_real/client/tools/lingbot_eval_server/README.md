# LingBot-VLA real checkpoint service

This service wraps the audited real-data LingBot-VLA model with the existing
joint14 JSON WebSocket protocol. It loads the model once and generates a new
50-step prediction from each fresh measured observation. It contains no ROS,
CAN, homing or robot command publisher.

The webpage's model catalog provisions it under the shared managed GPU server runtime.
The fixed source, native environment and dependencies match the 2026-11-14
`tools/lingbot_eval_audit` run: exact old LeRobot overlay, torch2.5, native image /
state / language preparation, and Qwen eager attention with the missing
`rotate_half` bound to the official operation in this process. Training source
and shared environments are not changed.

The model checkpoint is constructed on meta, all shard-index entries and tensor
shapes are checked, and weights load strictly. Any missing, extra, duplicate,
misindexed or unmaterialized tensor stops startup. Checkpoint paths remain
explicit in ping metadata; the selected model is never inferred from a browser
label.

Action semantics remain canonical16 joint deltas from the current puppet state
and absolute gripper metres. Quantile statistics are the saved training values.
Only after inverse normalization are current joints added once; predicted
joint states are never accumulated or substituted for measured feedback.
Padding slots are removed to produce joint14. Existing Piper bounds are applied
with every raw value and correction retained in inference metadata, including
negative gripper predictions. This does not establish task success or tracking.

Native training data are nominally30Hz; the reused transport advertises0.1s
playback waypoints, matching the existing joint clients. The catalog uses
10Hz waypoints, five interpolation substeps, an initial100-substep transition,
20 later boundary substeps, and only the first3 predictions before observing
again. Grippers remain stepwise. These are explicit deployment timing choices,
not a claim that the training source rate was10Hz.

Reset reseeds the native model; subsequent requests advance its random state.
There is no image-history requirement for this model. Prompt is passed through
the native training `prepare_language` function, with its `<bos>` and newline
format, without adding Pi0.5's embodiment prefix.

Offline verification:

```bash
python3 -m unittest tools.lingbot_eval_server.test_adapter -v
```

The pure tests verify absolute gripper handling, inverse normalization, exact
once-per-observation joint delta reconstruction, preservation of raw clipping
evidence and rejection of malformed/nonfinite model outputs. The underlying
54000 checkpoint also passed this persistent service's supplemental test on
`operator@gpu-alt.example.org:5403` GPU6: ping/reset, two successive50×14 chunks, then reset
and an identical first prediction (maximum difference0). Calls took1.938,
.661 and.667seconds, with48/46/48 raw clipping values retained. The same saved
actual camera/state observation was reused; no hardware actions occurred.

That host's root Python cuDNN components were inconsistent and initially aborted
the process with a missing `cudnnGetLibConfig` symbol. The first failure was
preserved. A process-local preload of the already installed, coherent cuDNN9.7
libraries from the native motus environment resolved a BF16CUDA convolution
check and the complete persistent-service test. The managed launcher now binds
that exact library set for LingBot-VLA only, checks its presence before switching,
and reports/requires cuDNN90701 in server metadata. No package or global environment
was changed. GPU server remains the configured production host; it was unreachable
during this supplemental test. The owned4090 test process has exited.
