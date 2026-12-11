# Track 2 world model training and forecasting

This recipe trains one action-conditioned model on head and wrist videos and predicts each camera stream independently. All streams use the same EE20 action sequence. Each starts from its own observed frame and rolls forward using generated frames. The model neither consumes text instructions nor enforces geometric consistency between views.

| Forecast | Dataset camera |
| --- | --- |
| `head.mp4` | `observation.images.cam_high` |
| `left_wrist.mp4` | `observation.images.cam_left_wrist` |
| `right_wrist.mp4` | `observation.images.cam_right_wrist` |

## Setup

From the repository root, install the pinned upstream implementation and get the public data components:

```bash
bash baselines/setup_baseline.sh irasim
python scripts/download_data.py --components train eval ckpt_track2
```

Use a dedicated Python 3.11 GPU environment. Install PyTorch 2.5.1 and torchvision 0.20.1 with a CUDA build supported by the host driver, then install `baselines/acwm/irasim/requirements.txt`. Prepare a local SDXL VAE directory, the upstream initialization checkpoint or an explicit `--from-scratch` run, and the pose reader described in the [Track 2 guide](../../../evaluation/track2_acwm/README.md).

## Launch a run

From the repository root:

```bash
python scripts/roboquiz.py t2 run --gpus 0,1,2,3 \
  --vae /path/to/sdxl --init /path/to/initial-weights.pt \
  --work-dir outputs/t2-example --require-full
```

The launcher prepares train and validation manifests, encodes video windows, trains, exports inference weights, generates forecasts, and scores them. Use `t2 train` to stop after export or `t2 eval --checkpoint ...` to forecast and score with an existing checkpoint. For existing predictions from any model, use `t2 eval --pred-dir ...`. `--dry-run` prints the resolved stages.

The released split keeps windows from a physical episode together and derives normalization from the training partition. An action at time `t` conditions the frame at `t+1`; that alignment is applied when the manifest is built. Position and gripper channels use training quantiles without clipping, and rotation channels keep their native representation. For a different split, provide consistent split manifests and normalization statistics via `--split`.

## Implementation

| Stage | Entry point |
| --- | --- |
| Data alignment and manifests | `prepare.py` |
| VAE cache | `encode.py` |
| Distributed training | `train.py` |
| Inference weights | `export.py` |
| Video generation | `infer.py` |

Run the native scripts from this directory for finer controls. For example, resume with `train.py --resume` from a full checkpoint using the same data, cache, and distributed topology. Use full checkpoints only from a trusted source. Exported weights are the input to inference. Forecasts are placed under `task/split/episode_id/` with one MP4 per camera and a matching metadata file.

Run local contract tests with `python -m unittest discover -s tests -v` after installing the dependencies. See [upstream provenance](PROVENANCE.json) for the pinned model identity and patch scope.
