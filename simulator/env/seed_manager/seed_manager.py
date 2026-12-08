from collections.abc import Iterable, Mapping
from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any, Dict, List

from env.global_configs import ASSETS_PATH, BENCHMARK, ROOT_DIR
from utils.load_file import *


_DEFAULT_EVAL_SPLITS = (
    "id",
    "ood/visual",
    "ood/semantic",
    "ood/behavior",
    "ood/behavioral",
    "failure",
)


def _resolve_eval_scenes_task_layouts(task_name: str, eval_scenes_root: Path, eval_split: str | None) -> list[Path]:
    task_dir = eval_scenes_root / task_name
    if not task_dir.is_dir():
        return []
    if not eval_split or eval_split.lower() == "all":
        splits = _DEFAULT_EVAL_SPLITS
    else:
        norm = eval_split.strip("/")
        splits = (norm, "ood/behavioral") if norm == "ood/behavior" else (norm,)

    seen: set[Path] = set()
    layouts: list[Path] = []
    for split in splits:
        split_dir = task_dir / split
        if not split_dir.is_dir():
            continue
        ep_dirs = sorted(
            [p for p in split_dir.iterdir() if p.is_dir() and p.name.startswith("episode_")],
            key=lambda p: (0, int(p.name.rsplit("_", 1)[-1])) if p.name.rsplit("_", 1)[-1].isdigit() else (1, p.name),
        )
        for ep_dir in ep_dirs:
            lp = ep_dir / "layout.json"
            if lp.is_file() and lp not in seen:
                seen.add(lp)
                layouts.append(lp)
    return layouts


def _find_eval_scenes_root() -> Path | None:
    repo_root = Path(ROOT_DIR).resolve().parent
    candidates = [
        os.environ.get("ROBOQUIZ_EVAL_SCENES_DIR"),
        os.environ.get("ROBOEXAM_EVAL_SCENES_DIR"),
        *(
            [
                str(Path(base) / sub)
                for base in (os.environ.get("ROBOQUIZ_DATA_ROOT"), os.environ.get("ROBOEXAM_DATA_ROOT"))
                if base
                for sub in ("eval_scenes", "raw")
            ]
        ),
        str(repo_root / "data/roboquiz/eval_scenes"),
        str(repo_root / "data/roboquiz/raw"),
        str(repo_root / "eval_scenes"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_dir():
            return Path(cand)
    return None


class SeedManager:
    def __init__(self, config: Mapping[str, Any]):
        self.config: Mapping[str, Any] = config
        self.num_envs: int = int(self.config["num_envs"])

        # config fields used for directory layout
        self.task_name: str = str(self.config["task_name"])
        self.config_name: str = str(self.config["config_name"])

        self.st_idx: int
        self.ed_idx: int
        self.type: str

        self._current_batch_seeds: List[int] | None = None

    def init_eval(
        self,
        completed_layout_ids: Iterable[int] | None = None,
        abandoned_layout_ids: Iterable[int] | None = None,
    ):
        self.eval_seed = self.config.get("seed", 0)
        custom_layout = os.environ.get("ROBOQUIZ_LAYOUT_PATH") or os.environ.get("ROBOEXAM_LAYOUT_PATH")
        eval_split = os.environ.get("ROBOQUIZ_EVAL_SPLIT") or os.environ.get("ROBOEXAM_EVAL_SPLIT")
        explicit_scenes_dir = os.environ.get("ROBOQUIZ_EVAL_SCENES_DIR") or os.environ.get("ROBOEXAM_EVAL_SCENES_DIR")
        matching_files: list[Path] = []
        if custom_layout:
            cpath = Path(custom_layout)
            if cpath.is_file():
                matching_files = [cpath]
            elif cpath.is_dir():
                pattern = re.compile(rf"{re.escape(self.task_name)}_\d+\.json")
                matching_files = sorted(
                    [p for p in cpath.iterdir() if pattern.fullmatch(p.name)],
                    key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
                )
                if not matching_files:
                    matching_files = sorted(cpath.glob("**/layout.json"))
            else:
                raise FileNotFoundError(f"ROBOQUIZ_LAYOUT_PATH / ROBOEXAM_LAYOUT_PATH does not exist: {custom_layout}")
        else:
            scenes_root = _find_eval_scenes_root()
            if (explicit_scenes_dir or eval_split) and scenes_root is not None:
                matching_files = _resolve_eval_scenes_task_layouts(self.task_name, scenes_root, eval_split)
            if not matching_files:
                layout_dir = Path(ASSETS_PATH, "Eval_Layout", BENCHMARK, self.config_name, str(self.eval_seed))
                if layout_dir.is_dir():
                    pattern = re.compile(rf"{re.escape(self.task_name)}_\d+\.json")
                    matching_files = sorted(
                        [p for p in layout_dir.iterdir() if pattern.fullmatch(p.name)],
                        key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
                    )
            if not matching_files and scenes_root is not None:
                matching_files = _resolve_eval_scenes_task_layouts(self.task_name, scenes_root, eval_split)
            if not matching_files:
                raise FileNotFoundError(
                    f"No evaluation layouts found for task {self.task_name!r} under "
                    f"{Path(ASSETS_PATH, 'Eval_Layout', BENCHMARK, self.config_name, str(self.eval_seed))} "
                    f"or eval_scenes ({scenes_root}); download data via scripts/download_data.py "
                    f"or set ROBOQUIZ_LAYOUT_PATH / ROBOQUIZ_EVAL_SCENES_DIR."
                )

        matching_files_str = [str(p) for p in matching_files]
        self.seed_info = {}
        for idx, file_path in enumerate(matching_files_str):
            self.seed_info[idx] = {"scene_layout": file_path}

        all_layout_ids = list(range(len(matching_files_str)))
        excluded = set(int(s) for s in (completed_layout_ids or [])) | set(int(s) for s in (abandoned_layout_ids or []))
        if excluded:
            self.seed_list: List[int] = [s for s in all_layout_ids if s not in excluded]
            print(
                f"[SeedManager] init_eval resume filter: excluded={len(excluded)} "
                f"remaining={len(self.seed_list)}/{len(all_layout_ids)}"
            )
        else:
            self.seed_list = all_layout_ids
        self.st_idx = 0
        self.ed_idx = len(self.seed_list)

        self.type = "eval"
        self.idx = 0
        self._current_batch_seeds = None

    def get_seeds(self, max_count: int | None = None) -> List[int] | None:
        """Return a list of seeds for the next `reset()` call.

        Returns None when enough episodes have been successfully collected.
        """

        if self.idx >= self.ed_idx:
            return None
        if max_count is not None:
            batch_size = min(self.num_envs, max(0, int(max_count)))
            if batch_size == 0:
                return None
            batch = self.seed_list[self.idx : min(self.idx + batch_size, self.ed_idx)]
            self.idx += len(batch)
            self._current_batch_seeds = batch
            return batch
        if self.idx + self.num_envs > self.ed_idx:
            batch = self.seed_list[self.idx : self.ed_idx]
            result = deepcopy(batch)
            for _ in range(self.num_envs - len(result)):
                batch.append(self.seed_list[self.ed_idx - 1])  # pad with last seed if not enough remaining
        else:
            batch = self.seed_list[self.idx : self.idx + self.num_envs]
        self.idx += self.num_envs
        self._current_batch_seeds = batch
        return batch

    def get_seed_scene_info(self, seed: int) -> Dict[str, Any]:
        seed_info = self.seed_info.get(seed)
        if seed_info is None:
            raise ValueError(f"Seed {seed} not found in seed list.")
        file_path = seed_info.get("scene_layout")
        if file_path is None or not os.path.exists(file_path):
            raise ValueError(f"Scene layout file not found for seed {seed} at expected path {file_path}.")
        data = load_json(file_path)
        return data

    def eval_step(self):
        self._current_batch_seeds = None
