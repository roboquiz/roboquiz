# RoboQuiz Simulator (`simulator/`)

Unified 24-task dual-arm ARX X5 Isaac Sim environment for **RoboQuiz** (evaluation-only; training data generation pipelines are excluded).

## Installation & Assets

1. Install Python 3.11, Isaac Sim 5.1, pinned [IsaacLab](https://github.com/ucwxb/IsaacLab) (`afca7b09d60d8beb9c1cb28b43066499940b969b`), and pinned [cuRobo](https://github.com/ucwxb/curobo) (`d17b54ce32cba095c0b000c4c58777075d11de0e`):

```bash
bash simulator/scripts/install.sh --all
```

2. Download USD assets (~39 GB) and the 600 closed-loop evaluation scenes (<0.5 GB) from Hugging Face or ModelScope:

```bash
bash simulator/scripts/init_assets.sh --source auto
```

Or set `ROBOQUIZ_ASSETS_DIR` (`ROBOEXAM_ASSETS_DIR` also works) and `ROBOQUIZ_EVAL_SCENES_DIR` manually.

## Launching Evaluation

```bash
export ROBOQUIZ_ASSETS_DIR="$(pwd)/data/roboquiz/Assets"
export ROBOQUIZ_EVAL_SCENES_DIR="$(pwd)/data/roboquiz/eval_scenes"
export ROBOQUIZ_EVAL_SPLIT=all   # or id, ood/visual, ood/semantic, ood/behavior, failure

bash simulator/scripts/eval_policy.sh <task_name> arx_x5 <gpu_id> <policy_name> <port>
```

For containerized setup, see [`docker/README.md`](docker/README.md).

## Included Tasks (24)

All 17 inherited RoboDojo tasks and 7 newly designed RoboQuiz tasks reside in `task/RoboDojo/tasks/` with configs in `task/RoboDojo/config/`. See [`../configs/tasks/tasks_24.json`](../configs/tasks/tasks_24.json) for capability tags.
