# AnyPos Visual End-Effector Pose Reader (`anypos_reader/`)

- **Upstream**: `https://github.com/EmbodiedFoundation/AnyPos.git` @ `7955567928e2bd727a428969cf9164a83b655ab9` (MPL-2.0, patched via `upstream.patch` for 18D dual-arm EE buffer initialization)
- **RoboQuiz / RoboExam Paper Settings (Supp. Sec. B.3.2)**: DINOv2 backbone + 18D dual-arm EE regression head (3D position + 6D rotation per arm), trained for 2 epochs (1,458 updates, batch size 256, 186,471 head-camera frames from 1,850 training trajectories of the 2,400 clean demos). Frozen for Track 2 action-following evaluation.

Provision the pinned upstream reader and apply `upstream.patch` automatically:

```bash
bash baselines/setup_baseline.sh anypos_reader
```
