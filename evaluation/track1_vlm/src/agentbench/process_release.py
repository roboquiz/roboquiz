"""Free inventory checks and a reproducible process-evaluation release lock."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .process_probes import POLICY, POLICY_SHA256
from .process_questions import PROTOCOL_SHA256, STRICT_SCORER
from .process_semantics import load_task_spec
from .storage import (
    file_sha,
    fingerprint,
    read_json,
    seal_directory,
    verify_directory,
    write_new,
)


def process_inventory(probe_sets):
    """Retain excluded checkpoints in coverage, outside paid answer inventory."""
    roots, seen, bindings = [], set(), []
    counts = Counter()
    by_task = defaultdict(Counter)
    for directory in probe_sets:
        directory = Path(directory).resolve(strict=True)
        verify_directory(directory)
        report = read_json(directory / "probes.json")
        if report.get("policy_sha256") != POLICY_SHA256:
            raise ValueError("process_selection_policy_changed")
        if report.get("selection") != "frozen_default":
            raise ValueError("exploratory_cutoffs_are_not_formal_inventory")
        task = report["task_name"]
        binding = dict(
            root=str(directory),
            manifest_sha256=file_sha(directory / "EVIDENCE_MANIFEST.json"),
            task_name=task,
        )
        bindings.append(binding)
        for row in report["rows"]:
            key = (
                report["source_manifest_sha256"],
                row["cutoff_step"],
                row["question_type"],
            )
            if key in seen:
                raise ValueError("duplicate_process_question_in_inventory")
            seen.add(key)
            kind = row["question_type"]
            counts[f"{kind}_selected"] += 1
            by_task[task][f"{kind}_selected"] += 1
            status = "eligible" if row["eligible"] else "excluded"
            counts[f"{kind}_{status}"] += 1
            by_task[task][f"{kind}_{status}"] += 1
            if row["eligible"]:
                root = Path(row["probe_root"]).resolve(strict=True)
                if (
                    not root.is_relative_to(directory)
                    or file_sha(root / "EVIDENCE_MANIFEST.json")
                    != row["probe_manifest_sha256"]
                ):
                    raise ValueError("process_probe_binding_changed")
                verify_directory(root)
                source = read_json(root / "private/source.json")
                if any(
                    source.get(k) != report.get(k)
                    for k in (
                        "task_name",
                        "layout_id",
                        "episode_id",
                        "source_manifest_sha256",
                    )
                ):
                    raise ValueError("probe_set_and_question_identity_mismatch")
                question = read_json(root / "public/question.json")
                if (
                    any(
                        row.get(k) != question.get(k)
                        for k in (
                            "question_type",
                            "checkpoint_id",
                            "public_input_sha256",
                        )
                    )
                    or row["cutoff_step"] != source.get("cutoff_step")
                    or row["cutoff_step"] != question["public_evidence"]["cutoff_step"]
                ):
                    raise ValueError("probe_set_checkpoint_binding_changed")
                if source.get("task_spec_sha256") != fingerprint(load_task_spec(task)):
                    raise ValueError("probe_task_specification_changed")
                roots.append(str(root))
    return dict(
        probe_roots=roots,
        probe_sets=bindings,
        coverage=dict(
            scope="all_selected_checkpoints_in_sealed_probe_sets",
            totals=dict(counts),
            by_task={k: dict(v) for k, v in sorted(by_task.items())},
            tasks=len(by_task),
            episodes=len(bindings),
        ),
        model_inference_calls=0,
    )


def freeze_process_release(
    probe_sets, model_configs, output, *, require_all_tasks=True
):
    """Freeze inputs and code before inference; no claim of rollout completion.

    The 25-task gate proves the initial/hold integration smoke coverage only.
    A full leaderboard must additionally report its 500 episode denominator.
    """
    from .process_campaign import (
        MAX_PROCESS_REQUEST_BYTES,
        _config,
        _probe,
        prepare_process_request,
    )

    inventory = process_inventory(probe_sets)
    package = Path(__file__).parent
    output = Path(output).resolve()
    protected = [package, *(Path(p).resolve() for p in probe_sets)]
    protected.extend(
        Path(read_json(Path(p) / "probes.json")["episode"]).resolve()
        for p in probe_sets
    )
    if any(
        output.is_relative_to(p) or p.is_relative_to(output) for p in protected
    ) or any(Path(p).resolve().is_relative_to(output) for p in model_configs):
        raise ValueError("release_output_overlaps_source_evidence_or_code")
    if output.exists():
        raise FileExistsError(output)
    specification = read_json(package / "data/process_tasks.v1.json")
    expected = set(specification["tasks"])
    failures = []
    for task in sorted(expected):
        load_task_spec(task)
        for kind in ("C2", "C3A", "C3B"):
            if (
                not inventory["coverage"]["by_task"]
                .get(task, {})
                .get(kind + "_eligible", 0)
            ):
                failures.append(
                    dict(
                        task_name=task,
                        question_type=kind,
                        reason="no_eligible_native_probe",
                    )
                )
    configs = []
    for path in model_configs:
        config = _config(read_json(path))
        configs.append(
            dict(
                path=str(Path(path).resolve()),
                sha256=file_sha(path),
                configuration=config,
                model_alias_is_immutable_version=False,
            )
        )
    max_images, max_public_bytes, max_wire_bytes, preflight_count = 0, 0, 0, 0
    wire_by_model = [
        dict(
            model=row["configuration"]["model"],
            model_config_sha256=row["sha256"],
            observed_max_request_wire_bytes=0,
            request_preflight_count=0,
        )
        for row in configs
    ]
    for root in inventory["probe_roots"]:
        # Validate exact campaign contract, PNG hashes and reference schema now.
        _probe(root)
        question = read_json(Path(root) / "public/question.json")
        for index, row in enumerate(configs):
            _, wire = prepare_process_request(
                question, Path(root) / "public", row["configuration"]
            )
            size = len(wire)
            max_wire_bytes = max(max_wire_bytes, size)
            preflight_count += 1
            wire_by_model[index]["observed_max_request_wire_bytes"] = max(
                wire_by_model[index]["observed_max_request_wire_bytes"], size
            )
            wire_by_model[index]["request_preflight_count"] += 1
        max_images = max(
            max_images,
            sum(len(f["images"]) for f in question["public_evidence"]["frames"]),
        )
        max_public_bytes = max(
            max_public_bytes, (Path(root) / "public/question.json").stat().st_size
        )
    sources = {
        str(path.relative_to(package)): file_sha(path)
        for path in sorted(package.rglob("*"))
        if path.is_file()
        and path.suffix in {".py", ".json"}
        and "__pycache__" not in path.parts
    }
    result = dict(
        schema="agentbench.process-release.v1",
        policy=POLICY,
        policy_sha256=POLICY_SHA256,
        answer_protocol_sha256=PROTOCOL_SHA256,
        scoring_protocol=STRICT_SCORER,
        task_specification_sha256=file_sha(package / "data/process_tasks.v1.json"),
        source_files=sources,
        source_code_sha256=fingerprint(sources),
        expected_task_count=25,
        formal_layouts_per_task=20,
        rollout_scope="self_rollout_only",
        inventory=inventory,
        model_configs=configs,
        native_probe_coverage_failures=failures,
        native_probe_gate_passed=not failures,
        payload_bounds=dict(
            observed_max_images=max_images,
            configured_max_images=9,
            observed_max_question_json_bytes=max_public_bytes,
            observed_max_request_wire_bytes=max_wire_bytes,
            gateway_request_wire_limit_bytes=MAX_PROCESS_REQUEST_BYTES,
            request_preflight_count=preflight_count,
            by_model=wire_by_model,
        ),
        model_inference_calls=0,
        physical_control_steps_added=0,
        readiness_scope="25-task process integration and frozen protocol; full task success, all intermediate states and 500 layouts are not implied",
    )
    if require_all_tasks and failures:
        raise ValueError("25_task_process_probe_gate_failed: " + str(failures))
    output.mkdir(parents=True)
    write_new(output / "release.json", result)
    seal_directory(output)
    return result


def verify_process_release(release, model_config):
    """Verify the current gate against an exact config file or normalized config.

    CLI callers retain the file-SHA contract. The campaign can recheck its
    already validated config against the configurations saved in the lock.
    """
    root = Path(release).resolve(strict=True)
    verify_directory(root)
    lock = read_json(root / "release.json")
    if (
        lock.get("schema") != "agentbench.process-release.v1"
        or lock.get("native_probe_gate_passed") is not True
    ):
        raise ValueError("validated_25_task_process_release_required")
    package = Path(__file__).parent
    current = {
        str(p.relative_to(package)): file_sha(p)
        for p in sorted(package.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts
    }
    if (
        current != lock["source_files"]
        or lock["answer_protocol_sha256"] != PROTOCOL_SHA256
        or lock["policy_sha256"] != POLICY_SHA256
    ):
        raise ValueError("process_release_code_or_protocol_changed")
    if isinstance(model_config, dict):
        from .process_campaign import _config

        normalized = _config(model_config)
        model_bound = any(
            normalized == c["configuration"] for c in lock["model_configs"]
        )
    else:
        model_bound = file_sha(model_config) in {
            c["sha256"] for c in lock["model_configs"]
        }
    if not model_bound:
        raise ValueError("model_configuration_not_frozen_in_process_release")
    return dict(
        path=str(root),
        manifest_sha256=file_sha(root / "EVIDENCE_MANIFEST.json"),
        release_sha256=file_sha(root / "release.json"),
    )
