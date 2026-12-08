# AnyPos Visual End-Effector Pose Reader (`anypos_reader/`)

- **Upstream**: `https://github.com/CSCSX/AnyPos.git` @ `56f2c89950f0fd974f2d7dda2787dfcb0af4bfe1` (MPL-2.0)
- **RoboExam Paper Settings (Supp. Sec. B.3.2)**: DINOv2 backbone + 18D dual-arm EE regression head (3D position + 6D rotation per arm), trained for 2 epochs (1,458 updates, batch size 256, 186,471 head-camera frames from 1,850 training trajectories of the 2,400 clean demos). Frozen for Track 2 action-following evaluation.

The frozen reader uses this exact upstream revision. If the origin is unavailable,
point the setup tool at a Git checkout or mirror that carries it.

```bash
ROBOEXAM_UPSTREAM_REPO=/path/to/authorized/AnyPos \
  bash baselines/setup_baseline.sh anypos_reader
```
