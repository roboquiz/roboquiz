# LingBot-VA ACWM Fine-Tuning & Inference

- **Upstream**: `https://github.com/robbyant/lingbot-va.git` @ `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb`
- **RoboQuiz Paper Settings (T2 & Hybrid Agent)**: Fine-tuned on 2,400 clean RoboQuiz demonstrations (`384x320` 3-view T-shape canvas, 20D EE actions at 25 Hz); checkpoint at **step 50,000**; inference at 6.25 Hz with **25 denoising steps**.
- Apply `upstream.patch` via `../setup_baseline.sh lingbot_va`.
