from __future__ import annotations

import json
import re
from pathlib import Path
import sys

import pytest

COMMON_DIR = Path(__file__).resolve().parents[1]
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from prepare_real_train import ASSETS_DIR, MANIFESTS_DIR, prepare_real_train, resolve_source_root  # noqa: E402


def _make_lerobot_dir(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text("{\"total_episodes\": 120, \"fps\": 30}\n", encoding="utf-8")


def test_bundled_assets_hygiene_and_split_counts() -> None:
    tokens = [
        b"/m" + b"nt/",
        b"/b" + b"h/",
        b"/ho" + b"me/",
        b"/Use" + b"rs/",
        b"/med" + b"ia/",
        b"robo" + b"exam",
        b"xiao" + b"bao",
        b"CSC" + b"SX",
    ]
    forbidden = re.compile(b"(" + b"|".join(re.escape(t) for t in tokens) + b")", re.I)
    files = [p for p in ASSETS_DIR.rglob("*") if p.is_file()]
    assert len(files) >= 12
    for path in files:
        match = forbidden.search(path.read_bytes())
        assert match is None, f"Forbidden token {match.group(0)!r} in {path}"

    expected = {
        ("songling3_train_1500.json", "songling3_val_194.json"): (12, 1500, 194),
        ("button_only_train.json", "button_only_val.json"): (5, 500, 79),
        ("all22_train.json", "all22_val.json"): (22, 2500, 373),
    }
    for (tr_name, va_name), (n_src, n_tr, n_va) in expected.items():
        tr = json.loads((MANIFESTS_DIR / tr_name).read_text(encoding="utf-8"))
        va = json.loads((MANIFESTS_DIR / va_name).read_text(encoding="utf-8"))
        assert len(tr["sources"]) == n_src
        assert tr["episode_count"] == n_tr
        assert va["episode_count"] == n_va
        tr_pairs = {(s["root"], ep) for s in tr["sources"] for ep in s["episodes"]}
        va_pairs = {(s["root"], ep) for s in va["sources"] for ep in s["episodes"]}
        assert not (tr_pairs & va_pairs)


def test_prepare_hub_flattened_partial_and_tasks(tmp_path: Path) -> None:
    data_root = tmp_path / "data_real_train"
    _make_lerobot_dir(data_root / "agilex_cobotmagic2_dualArm-gripper-3cameras_35/T1_ID1")
    _make_lerobot_dir(data_root / "agilex_cobotmagic2_dualArm-gripper-3cameras_35/T2_ID1")

    out_dir = tmp_path / "prepared"
    summary = prepare_real_train(
        data_root=data_root,
        output_dir=out_dir,
        split="songling3",
        tasks=["T1_ID1", "T2_ID1", "T3_ID1"],
        allow_partial=True,
    )
    assert summary["train_source_count"] == 2
    assert summary["train_episode_count"] == 350
    assert summary["validation_episode_count"] == 33
    assert summary["missing_train_sources"] == ["agilex_cobotmagic2_dualArm-gripper-3cameras_35/T3_ID1"]

    train_m = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))
    assert all(Path(s["root"]).is_absolute() and (Path(s["root"]) / "meta/info.json").is_file() for s in train_m["sources"])

    xvla_train = json.loads((out_dir / "xvla_meta/train.json").read_text(encoding="utf-8"))
    assert xvla_train["dataset_name"] == "robomind-real-v3"
    assert all(item["domain_id"] == 16 and item["gripper_open_width"] == 0.08 for item in xvla_train["datalist"])

    for rel in (
        "stats/pi05/norm_stats.json",
        "stats/pi05/robomind_real3_train1500/norm_stats.json",
        "stats/fastwam/dataset_stats.json",
        "stats/hyvla/norm_stats.pkl",
        "stats/openwam/normalization_stats.npy",
        "stats/openwam/train_manifest.json",
        "stats/lingbot_vla/lingbot_vla_norm_stats.json",
    ):
        assert (out_dir / rel).is_file()


def test_prepare_raw_server_layout_and_tienyi_domain(tmp_path: Path) -> None:
    raw_root = tmp_path / "lerobot_data_v3"
    agilex_chongcai = (
        raw_root
        / "agilex_cobotmagic2_dualArm-gripper-3cameras_35"
        / "agilex_cobotmagic2_dualArm-gripper-3cameras_35_T3_ID4_chongcai_"
        / "success/lerobot_RoboMIND"
    )
    tienyi_t3 = (
        raw_root
        / "tienyi_prod2.5_dualArm-gripper-3cameras_17"
        / "tienyi_prod2-5_dualarm_gripper_3cameras_17_T3_ID1_"
        / "success/lerobot_RoboMIND"
    )
    _make_lerobot_dir(agilex_chongcai)
    _make_lerobot_dir(tienyi_t3)

    assert resolve_source_root(raw_root, "agilex_cobotmagic2_dualArm-gripper-3cameras_35/T3_ID4") == agilex_chongcai.resolve()
    assert resolve_source_root(raw_root, "tienyi_prod2.5_dualArm-gripper-3cameras_17/T3_ID1") == tienyi_t3.resolve()

    out_dir = tmp_path / "prepared_all22"
    summary = prepare_real_train(
        data_root=raw_root,
        output_dir=out_dir,
        split="all22",
        allow_partial=True,
    )
    assert summary["train_source_count"] == 2
    xvla_train = json.loads((out_dir / "xvla_meta/train.json").read_text(encoding="utf-8"))
    by_emb = {item["embodiment"]: item for item in xvla_train["datalist"]}
    assert by_emb["agilex"]["domain_id"] == 16
    assert by_emb["agilex"]["gripper_open_width"] == 0.08
    assert by_emb["tienyi"]["domain_id"] == 19
    assert by_emb["tienyi"]["gripper_open_width"] == 1.0


def test_prepare_fails_closed_when_missing_or_empty(tmp_path: Path) -> None:
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError):
        prepare_real_train(data_root=empty_root, output_dir=tmp_path / "out1", split="button_only")
    with pytest.raises(ValueError):
        prepare_real_train(data_root=empty_root, output_dir=tmp_path / "out2", split="button_only", allow_partial=True)
