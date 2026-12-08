# Ctrl-World clean2400 instruction-v2 EE20 inference

Final checkpoint (full training-state directory):

```text
./checkpoints/training
```

Inference weights are `model.pt` inside this directory; pass the DIRECTORY to the CLI. Inference does not load optimizer/scheduler/RNG/sampler training state. The complete checkpoint is retained for training provenance and recovery.

CLI:

```text
.
```

Native numerical inference implementation is the frozen `source/ctrlworld_ee20/policy.py`, method `EE20CtrlWorld.infer`, inside the checkpoint. The CLI verifies checkpoint source/metadata/tokenizer and model SHA256, imports the checkpoint's exact source, strictly loads all model weights, materializes nonpersistent buffers, and restores tokenizer and normalization. The external SVD architecture/config and CLIP text-config dependencies in the frozen config must remain mounted:

- `./runs`
- `./checkpoints/training`

## Environment and command

Run on xiaobao/wjx or an AIHC container where the three standard mounts are available. Select one assigned GPU. The wrapper does not submit AIHC jobs or reserve GPUs.

```bash
ENV=./runs
CKPT=./checkpoints/training
SCRIPT=.
DECODER=./runs
export DECORD_LIBRARY_PATH="$DECODER/build"
export LD_LIBRARY_PATH="$DECODER/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Replace input and current-frame with your actual causal window.
CUDA_VISIBLE_DEVICES=0 "$ENV/bin/python" "$SCRIPT" \
  --checkpoint "$CKPT" \
  --input /path/to/input.npz \
  --current-frame 30 \
  --output ./runs \
  --seed 0 --denoise-steps 25 --decode-chunk-size 8
```

The output directory must not already exist. A full checkpoint is ~20.15 GiB; inference reads the ~8.64 GiB model weight file and small config/source assets, with no optimizer load. Per-window outputs are small; repeated dataset evaluation should estimate its own media budget.

CPU input check (no GPU allocation/model weights loaded):

```bash
CUDA_VISIBLE_DEVICES='' "$ENV/bin/python" "$SCRIPT" \
  --checkpoint "$CKPT" --input /path/to/input.npz \
  --current-frame 30 --check-input-only
```

A prepared real TRAINING-window example, suitable for wiring checks rather than held-out evaluation, is at:

```text
./runs
```

Use `--current-frame 0` for this example. This is a seven-observed-frame plus32-command window, not a full episode.

## NPZ contract

Use `np.savez_compressed(...)` with the following arrays. No pickled/object arrays are accepted.

| Key | Shape/type | Meaning |
|---|---|---|
| `cam_head` | `[7,H,W,3]` uint8 RGB | Six observed historical images plus current image |
| `cam_left_wrist` | `[7,H,W,3]` uint8 RGB | Left wrist at identical history times |
| `cam_right_wrist` | `[7,H,W,3]` uint8 RGB | Right wrist at identical history times |
| `history_state` | `[7,20]` float32 | Physical measured EE20 state at the same seven times |
| `actions` | `[32,20]` float32 | Physical absolute EE20 commands at t through t+31 |
| `action_valid` | `[32]` bool/0/1 | Command validity |
| `action_mask` | `[32,20]` bool/0/1 | Physical dimension validity |
| `terminal_padding` | `[32]` bool/0/1 | Terminal/padded command flags |
| `history_frame_indices` | `[7]` integer | `max(0,t-30),max(0,t-25),...,max(0,t-5),t` |
| `prompt` | Unicode scalar | The actual revised natural-language instruction |

All arrays must refer to the same episode/25Hz clock. Source camera alias `cam_high` maps to `cam_head`. Preserve RGB channel order; no BGR conversion. With `t=30`, history rows are `[0,5,10,15,20,25,30]`. With `t=0`, all seven are row0, as in native causal history clamping.

Each arm's10 dimensions are xyz3 + rotation column1 xyz3 + rotation column2 xyz3 + gripper1; concatenate left arm then right arm. This is absolute column-major rot6D, gripper0..1. Pass raw physical values, not pre-normalized arrays. The CLI uses checkpoint xyz q01/q99, preserves rot6D, maps gripper with2*x-1, and applies no clipping. Rotation columns must be orthonormal within the native input tolerance. The model was trained on the SDK next-boundary measured target proxy, not a measured-current-state stream substituted for future actions.

The CLI rejects any invalid action/dimension or terminal padding before encoding/noise/inference. Do not replace invalid command masks with ones. Tail windows require32 genuinely valid commands; no padding is invented. Future images and future observation.state are not input fields. For full-episode causal reconditioned prediction, update the seven observed history frames/states at each32-frame window and handle a final overlapping valid window explicitly; this CLI predicts one window only.

T-shape uses the unchanged native transform: resize each camera to256x320; retain head256x320 above left/right wrist128x160. FP32 native SVD VAE posterior.mode; BF16 denoiser autocast;25 denoise steps,seed0,CFG1; FP32 VAE decode chunks8. The native added-time-id fps=7 is retained internally; the physical input/output clock is25Hz.

Outputs:

- `prediction_tshape.mp4`:32 predicted FUTURE frames (t+1..t+32),320x384,25fps,1.28s; no initial observed frame inserted.
- `prediction_rgb.npy`: `[32,384,320,3]`, uint8 RGB.
- `prediction_latents.npy`: `[32,4,48,40]`, float32.
- `input_contract.json`, `result.json`: input/model/source identities, instruction, inference parameters and output hashes.
- `failure.json` on failure; partial output is preserved.

The built-in CPU acceptance checks validate normalization and T-shape pixel equality against a real native SDK training window, its prompt/mask/causal time indices, invalid-mask rejection and CLI parsing. This newly packaged CLI has not itself run GPU inference; earlier native `EE20CtrlWorld.infer` qualification and checkpoint load evidence remain separate. No training or evaluation job was launched while preparing this handoff.

CPU evidence:

```text
./runs
```
