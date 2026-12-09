# Motus ACWM Fine-Tuning & Inference

- **Upstream**: `https://github.com/thu-ml/Motus.git` @ `88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf`
- **RoboQuiz Paper Settings (T2)**: Fine-tuned on 2,400 clean RoboQuiz demonstrations with 20D EE actions and T-shape 3-view canvas (`384x320`); checkpoint at **step 40,000**; inference at 6.25 Hz with **10 denoising steps**.
- Apply `upstream.patch` via `../setup_baseline.sh motus`.
