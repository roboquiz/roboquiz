"""Small interfaces shared by scene, question, policy and evaluation adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


ROBODOJO_EVAL = "robodojo_eval"


@dataclass(frozen=True)
class Case:
    task_name: str
    layout_id: int
    source_episode_id: str
    scene_seed: int
    directory: Path
    manifest_sha256: str
    layout_sha256: str
    # Our curated ID layouts keep the defaults. RoboDojo's own eval scenes set
    # source=ROBODOJO_EVAL and native_seed (the eval layout index, which is also
    # the seed RoboDojo's evaluation resets with).
    source: str = "agentbench_id"
    native_seed: int | None = None
    eval_seed: int = 0
    # A source-bound ID24 record is private evaluator input. Never serialize it
    # into a model observation or treat it as the legacy layout-only reset.
    id24_record: dict | None = None

    @property
    def key(self) -> str:
        return f"{self.task_name}/episode_{self.layout_id}"

    @property
    def layout_path(self) -> Path:
        if self.source == ROBODOJO_EVAL:
            return Path(self.directory) / f"{self.task_name}_{self.native_seed}.json"
        return Path(self.directory) / "layout.json"

    @property
    def reset_seed(self) -> int:
        """The seed the native reset receives; it selects the layout file."""
        return self.layout_id if self.native_seed is None else self.native_seed


@dataclass(frozen=True)
class InitialSnapshot:
    episode_id: str
    task_name: str
    layout_id: int
    public_root: Path
    public: dict
    private: dict
    provenance: dict


class SceneSession(Protocol):
    def initialize(self, case: Case, root: Path) -> InitialSnapshot: ...
    def heartbeat(self) -> None: ...
    def execute(self, snapshot: InitialSnapshot, root: Path) -> dict: ...
    def close(self) -> None: ...


class AnswerProvider(Protocol):
    def answer(self, question: dict, public_root: Path) -> dict: ...


class ReferenceBuilder(Protocol):
    def build(self, snapshot: InitialSnapshot) -> tuple[list[dict], list[dict]]: ...


class Grader(Protocol):
    def grade(
        self, items: list[dict], predictions: list[dict], root: Path
    ) -> list[dict]: ...
