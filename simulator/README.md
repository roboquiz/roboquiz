# RoboExam Simulator (`simulator/`)

Unified 24-task dual-arm ARX X5 Isaac Sim environment for RoboExam (evaluation-only; training data generation pipelines are excluded).

## Pinned Dependencies
- **IsaacLab**: `https://github.com/ucwxb/IsaacLab` @ `afca7b09d60d8beb9c1cb28b43066499940b969b`
- **cuRobo**: `https://github.com/ucwxb/curobo` @ `d17b54ce32cba095c0b000c4c58777075d11de0e`
- **Assets**: Download the RoboDojo / RoboExam USD assets and set `ROBOEXAM_ASSETS_DIR` (symlink or mount to `simulator/Assets` when launching).

## Included Tasks (24)
All 17 inherited RoboDojo tasks and 7 newly designed RoboExam tasks reside in `task/RoboDojo/tasks/` with configs in `task/RoboDojo/config/`. See [`../configs/tasks/tasks_24.json`](../configs/tasks/tasks_24.json) for capability tags.
