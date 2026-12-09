# OpenWAM EE20 chunk server

This wrapper reuses the installed OpenWAM checkpoint loader, camera
preprocessor, WAMPolicy and synchronous executor. It transfers the executor's
entire executable chunk to the client once; it does not create a second model
or infer repeatedly while draining the native action deque. Native binary
projection and `inference_horizon` truncation remain in effect.

For the current real3 checkpoint, `num_frames=33`, `video_stride=4`, and
`inference_horizon=null`: the action chunk has 32 steps, independent of the
subsampled video frame count. `action_dt=0.1` specifies evaluator playback
spacing, not the training data sampling rate.

```sh
python -m tools.openwam_eval_server.server \
  --openwam-root /opt/roboquiz/runtime/OpenWAM \
  --ckpt-dir /opt/roboquiz/legacy-training/openwam_robomind_real3_20261101/2026-11-01_23-07-52 \
  --device cuda:0 --host 127.0.0.1 --port 8848
```

Stop only the existing owned OpenWAM process before replacing it; do not run
two model copies concurrently. This module never imports ROS or publishes
robot actions. The parent deployment task owns process replacement.

`ping` advertises `eef20_chunk_v1`, absolute EE20, `per_arm_base`, and units
`position=metres, rotation=rot6d, gripper=normalized`. An obs with
`return_action_chunk: true` returns `actions[T,20]`, `episodeId`,
`inferenceIndex`, `chunkLength`, and `chunkRemaining=0`. The last field means
delivery completed; it does not acknowledge physical robot execution.

Each arm is `[xyz3, rot6d6, gripper]`; rot6d stores the first two matrix
columns. All actions must be finite with nondegenerate rotation columns.
Bulk gripper values are clipped to `[0,1]`, matching the existing Piper
adapter; every changed raw value is recorded in `inferenceMetadata`.
Cartesian coordinates are never clipped or transformed here. This protocol
does not validate inverse kinematics, workspace reachability or collision.

Legacy single-action requests retain raw values and buffered action ordering.
Single/bulk modes cannot mix in one episode; reset before switching. Reset
and inference share a lock even across clients; ping remains responsive while
the inference worker is busy. Failed or cancelled inference requires reset.

Offline tests (no GPU or robot):

```sh
python -m unittest tools.openwam_eval_server.test_server
```

For the standalone launcher, set `OPENWAM_ROOT` to the installed OpenWAM source.
