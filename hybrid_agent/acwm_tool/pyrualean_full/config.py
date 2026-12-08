"""Frozen locations and shared budgets for the full-episode horizon experiment."""
from pathlib import Path
import os

TAG = "pyrualean_acwm_full_20261102_v1"
ROOT = Path(os.environ.get("ROBOEXAM_ACWM_TOOL_ROOT", str(Path(__file__).resolve().parents[1])))
PYRUA_LEAN_ROOT = Path(os.environ.get("ROBOEXAM_PYRUA_LEAN_ROOT", str(Path(__file__).resolve().parents[2] / "pyrua_lean")))
SIMULATOR_ROOT = Path(os.environ.get("ROBOEXAM_SIMULATOR_ROOT", str(Path(__file__).resolve().parents[3] / "simulator")))
RUN = Path(os.environ.get("ROBOEXAM_HYBRID_RUN_DIR", "./runs/" + TAG))
JOB = RUN
CACHE = RUN
DATA = Path(os.environ.get("ROBOEXAM_DATA_ROOT", "./data/evaluation24"))
MODEL = os.environ.get("ROBOEXAM_VLM_MODEL", "deepseek-chat")
DIAGNOSTIC_MODELS = (os.environ.get("ROBOEXAM_DIAGNOSTIC_MODEL", "gpt-4o"),)
THINKING_MODE = "disabled"
ENDPOINT = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"
GPU_UUID = os.environ.get("BENCHMARK_GPU_UUID", "GPU-00000000-0000-0000-0000-000000000000")
SAM3 = CACHE / "sam3.pt"
TORCH_OVERLAY = CACHE / "model_overlay_v4"
CONDITIONS = ("native", "none", "h128", "h256", "h384")
EXEC_PREFIX = 32
WINDOWS = dict(native=0, none=0, h128=1, h256=2, h384=3)
LIMITS = dict(
    requests=20000,
    input_tokens=1_000_000_000,
    output_tokens=50_000_000,
    development_requests=4000,
    gpu_seconds=40 * 3600,
    development_gpu_seconds=20 * 3600,
    wall_seconds=48 * 3600,
    episode_wall_seconds=1800,
    episode_requests=60,
    cell_turns=40,
)
