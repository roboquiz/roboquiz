"""Garment material overrides are part of the appearance identity."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from agentbench import initial_scene as module
from agentbench.initial_scene import SceneFactMissing, SceneFacts
from agentbench.storage import fingerprint, read_json


LEATHER = "Material/Garment/train/Leather020_1K_JPG.usd"
CARPET = "Material/Garment/train/Carpet015_1K_JPG.usd"


def garment_scene(visual_path, *, kind="Garment", include_override=True):
    scene = SceneFacts.__new__(SceneFacts)
    scene.task_name = "fold_clothes"
    scene.queried_traits, scene.queried_capabilities = set(), set()
    config = dict(visual={})
    if include_override:
        config["visual"]["visual_usd_path"] = visual_path
    scene.objects = {
        "target": dict(
            kind=kind,
            category="Top_Long",
            category_idx=1,
            metadata={"garment": "same mesh"},
            semantic={},
            instance_config=config,
        )
    }
    return scene


def material_registry(scene, variants=None):
    if variants is None:
        variants = [
            dict(
                visual_usd_path=LEATHER,
                traits=dict(color="pink"),
                evidence=[dict(image_sha256="a" * 64)],
            ),
            dict(
                visual_usd_path=CARPET,
                traits=dict(color="peach"),
                evidence=[dict(image_sha256="b" * 64)],
            ),
        ]
    return dict(
        schema="agentbench.initial-asset-semantics.v1",
        assets=[
            dict(
                kind=scene.objects["target"]["kind"],
                category="Top_Long",
                category_idx=1,
                metadata_fingerprint=fingerprint(scene.objects["target"]["metadata"]),
                traits=dict(
                    garment_type="long-sleeved top", color="legacy pink", shape="shirt"
                ),
                visual_variants=variants,
                evidence=[],
            )
        ],
    )


def use_registry(monkeypatch, registry):
    real_read = module.read_json
    monkeypatch.setattr(
        module,
        "read_json",
        lambda path: (
            deepcopy(registry)
            if Path(path).name == "initial_asset_semantics.v1.json"
            else real_read(path)
        ),
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        (LEATHER, LEATHER),
        ("$Robodojo_ASSETS/" + LEATHER, LEATHER),
        ("${Robodojo_ASSETS}/" + LEATHER, LEATHER),
        ("/opt/RoboDojo/env/../Assets/" + LEATHER, LEATHER),
        ("Assets/Material/Garment/train/../train/Leather020_1K_JPG.usd", LEATHER),
        ("$Robodojo_ASSETS/../outside/Leather020_1K_JPG.usd", None),
        ("/outside/Leather020_1K_JPG.usd", None),
        ("/repo/Assets", None),
        ("/repo/Assets/", None),
        ("/repo/Assets/unreviewed/Assets/" + LEATHER, None),
        ("/repo/Assets/Assets/" + LEATHER, None),
    ],
)
def test_visual_path_is_normalized_under_the_full_assets_relative_path(raw, expected):
    assert module.normalize_visual_usd_path(raw) == expected


@pytest.mark.parametrize(
    "raw,color",
    [
        ("$Robodojo_ASSETS/" + LEATHER, "pink"),
        ("/repo/env/../Assets/" + CARPET, "peach"),
    ],
)
def test_same_garment_identity_uses_material_specific_color_and_provenance(
    monkeypatch, raw, color
):
    scene = garment_scene(raw)
    registry = material_registry(scene)
    use_registry(monkeypatch, registry)
    scene._populate_semantics()
    assert scene.trait("target", "color") == color
    assert scene.trait("target", "garment_type") == "long-sleeved top"
    assert scene.trait("target", "shape") == "shirt"
    source = scene.objects["target"]["semantic_source"]
    expected_path = LEATHER if color == "pink" else CARPET
    variant = next(
        v
        for v in registry["assets"][0]["visual_variants"]
        if v["visual_usd_path"] == expected_path
    )
    assert source["record_sha256"] == fingerprint(registry["assets"][0])
    assert source["visual_usd_path"] == expected_path
    assert source["visual_variant_sha256"] == fingerprint(variant)


@pytest.mark.parametrize(
    "raw",
    [
        "Material/Garment/test/Leather020_1K_JPG.usd",
        "Material/Garment/train/Unknown.usd",
        "",
    ],
)
def test_unknown_or_different_full_material_path_never_inherits_global_color(
    monkeypatch, raw
):
    scene = garment_scene(raw)
    use_registry(monkeypatch, material_registry(scene))
    scene._populate_semantics()
    assert scene.trait("target", "garment_type") == "long-sleeved top"
    with pytest.raises(SceneFactMissing, match="asset_semantic_trait_missing:color"):
        scene.trait("target", "color")
    assert "color" not in scene.objects["target"]["verified_semantic_traits"]


def test_switching_material_cannot_retain_a_previous_color(monkeypatch):
    scene = garment_scene(LEATHER)
    use_registry(monkeypatch, material_registry(scene))
    scene._populate_semantics()
    assert scene.trait("target", "color") == "pink"
    scene.objects["target"]["instance_config"]["visual"][
        "visual_usd_path"
    ] = "Material/Garment/train/Unknown.usd"
    scene._populate_semantics()
    with pytest.raises(SceneFactMissing, match="trait_missing:color"):
        scene.trait("target", "color")


def test_garment_override_cannot_use_an_old_record_without_material_variants(
    monkeypatch,
):
    scene = garment_scene(LEATHER)
    registry = material_registry(scene)
    del registry["assets"][0]["visual_variants"]
    use_registry(monkeypatch, registry)
    scene._populate_semantics()
    assert scene.trait("target", "garment_type") == "long-sleeved top"
    with pytest.raises(SceneFactMissing, match="trait_missing:color"):
        scene.trait("target", "color")


@pytest.mark.parametrize("kind,include_override", [("Garment", False), ("Rigid", True)])
def test_unmodified_garment_and_other_asset_kinds_keep_global_traits(
    monkeypatch, kind, include_override
):
    scene = garment_scene(LEATHER, kind=kind, include_override=include_override)
    use_registry(monkeypatch, material_registry(scene))
    scene._populate_semantics()
    assert scene.trait("target", "color") == "legacy pink"


def test_duplicate_normalized_material_variants_are_rejected(monkeypatch):
    scene = garment_scene(LEATHER)
    registry = material_registry(
        scene,
        [
            dict(visual_usd_path=LEATHER, traits=dict(color="pink"), evidence=[]),
            dict(
                visual_usd_path="$Robodojo_ASSETS/" + LEATHER,
                traits=dict(color="blue"),
                evidence=[],
            ),
        ],
    )
    use_registry(monkeypatch, registry)
    with pytest.raises(SceneFactMissing, match="duplicate.*visual_variant"):
        scene._populate_semantics()


def audit_module():
    path = Path(__file__).resolve().parents[1] / "scripts/audit_initial_traits.py"
    spec = importlib.util.spec_from_file_location("audit_initial_traits_for_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_missing_episode(root, index, material):
    attempt = root / f"episodes/fold_clothes/{100000 + index}/attempt_1"
    documents = {
        "private/initial_dynamic_truth.json": dict(
            task_name="fold_clothes",
            layout_id=100000 + index,
            questions=[
                dict(
                    question_id="fold_clothes.revised.garment_color",
                    eligibility=dict(
                        status="ineligible",
                        reason="initial_truth_unavailable:asset_semantic_trait_missing:color",
                    ),
                    truth_error=dict(
                        reason="asset_semantic_trait_missing:color", labels=["target"]
                    ),
                )
            ],
        ),
        "private/process_trace/step-000000.json": dict(
            object_metadata=dict(
                target=dict(
                    kind="Garment",
                    metadata=dict(mesh="same mesh"),
                    instance_config=dict(
                        category="Top_Long",
                        category_idx=1,
                        visual=dict(visual_usd_path=material),
                    ),
                )
            )
        ),
        "public/initial_snapshot.json": dict(
            images=[dict(view="cam_head", path="head.png")]
        ),
    }
    for relative, document in documents.items():
        path = attempt / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
    return attempt


