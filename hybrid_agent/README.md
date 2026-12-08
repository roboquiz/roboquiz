# Hybrid Agent & Decision Replay Toolkit (`hybrid_agent/`)

Implementation of the RoboExam **Hybrid Agent** (Section 4) and **Matched Decision Replay** diagnostic suite (Section 5.4 & Appendix E):
- `pyrua_lean/`: PyRUA-Lean v15 skill controller with `scene_states v2`, `stage_log`, simulator snapshot capture/restore, and optional ACWM forecast integration (`with robo.forecast(...)`).
- `acwm_tool/`: Forecast trajectory compiler, multi-view canvas builder, target zoom overlay, ACWM backend clients (`LingBot-VA`, `Motus`, `Ctrl-World`, `Pelican-Sim`, `IRASim`), and OpenAI-compatible VLM transport.
- `decision_replay/`: State-restorable 200-point decision replay harness comparing `Blank`, ACWM forecasts, simulator `GT`, outcome cards, and bounded repair search.
- `prompts/`: Frozen model-facing system prompts for Configuration B (without forecasting, `hybrid_B_model_facing.txt`) and Configuration C (with optional ACWM forecasting, `hybrid_C_model_facing.txt`).

Configure `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `ROBOEXAM_VLM_MODEL`, and `ROBOEXAM_DATA_ROOT` via environment variables before running.
