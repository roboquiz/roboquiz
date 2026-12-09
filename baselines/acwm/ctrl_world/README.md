# Ctrl-World ACWM Fine-Tuning & Inference

- **Upstream**: `https://github.com/Robert-gyj/Ctrl-World.git` @ `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`
- **RoboQuiz Paper Settings (T2)**: Fine-tuned on 2,400 clean RoboQuiz demonstrations with 20D EE actions and T-shape 3-view canvas; checkpoint at **step 50,000**; inference at 25 Hz (`infer_ee20_checkpoint.py`).
- Apply `upstream.patch` via `../setup_baseline.sh ctrl_world`.
