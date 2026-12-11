# EE20 checkpoint inference

Run `infer_ee20_checkpoint.py` in the baseline's GPU environment. Pass the root of an exported checkpoint containing its model, config, and source snapshot. The evaluator reads the inference weights without restoring optimizer or training state.

```bash
python baselines/acwm/ctrl_world/infer_ee20_checkpoint.py \
  --checkpoint /path/to/checkpoint --input /path/to/causal-window.npz \
  --current-frame 30 --output outputs/world-model-example \
  --seed 0 --denoise-steps 25 --decode-chunk-size 8
```

Use a new output directory. Add `--check-input-only` to validate the input and checkpoint contract without GPU inference or loading model weights.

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
