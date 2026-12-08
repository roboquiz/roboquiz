"""Use the existing ABC engine without copying its scoring formulas."""

from __future__ import annotations

from pathlib import Path
from .compat import load
from .storage import fingerprint, write_new


class StructuredABCGrader:
    """All models use the same typed parser and frozen mathematical kernels."""

    def __init__(self, *, semantic_policy="semantic-v1"):
        from .semantic_facts import POLICIES

        if semantic_policy not in POLICIES:
            raise ValueError("Unsupported semantic scoring policy")
        self.semantic_policy = semantic_policy

    def grade(self, items, predictions, root):
        from .structured_scoring import grade_structured_item

        indexed = {p["instance_id"]: p for p in predictions}
        if len(indexed) != len(predictions) or set(indexed) != {
            q["instance_id"] for q in items
        }:
            raise ValueError("Prediction scope differs from this initial snapshot")
        rows = []
        for item in items:
            row = grade_structured_item(
                item,
                indexed[item["instance_id"]],
                semantic_policy=self.semantic_policy,
            )
            write_new(
                Path(root) / "items" / f"{fingerprint(item['instance_id'])}.json", row
            )
            rows.append(row)
        return rows


class AuditedJudge:
    def __init__(self, provider, directory: Path):
        self.provider = provider
        self.directory = directory
        self.number = 0
        self.instance_id = None

    def complete_json(self, payload):
        self.number += 1
        record = dict(
            instance_id=self.instance_id,
            payload_sha256=fingerprint(payload),
            payload=payload,
        )
        try:
            result = self.provider.complete_json(payload)
        except Exception as error:
            record.update(
                status="provider_failure", exception_type=type(error).__name__
            )
            write_new(self.directory / f"request-{self.number:06d}.json", record)
            raise
        record.update(status="returned_json", result=result)
        evidence = getattr(self.provider, "last_call_evidence", None)
        if evidence:
            record["provider_evidence"] = evidence
        write_new(self.directory / f"request-{self.number:06d}.json", record)
        return result


class FrozenABCGrader:
    def __init__(self, judge_config=None, credential=None):
        self.judge_config = judge_config
        self.credential = credential

    def grade(self, items, predictions, root):
        if self.judge_config is not None:
            from .qualification import require_qualified

            require_qualified(items)
        scoring = load("hybrid_rollout.robodojo.vqa_formal.scoring")
        judge_module = load("hybrid_rollout.robodojo.vqa_formal.judge")
        judge = audited = None
        if self.judge_config is not None:
            if self.judge_config.get("provider") == "gateway-chat-completions":
                from .gateway import GatewayJSONJudge

                provider = GatewayJSONJudge(self.judge_config, self.credential)
            else:
                provider = judge_module.JSONChatProvider(
                    self.judge_config, api_key=self.credential
                )
            audited = AuditedJudge(provider, Path(root) / "judge_requests")
            cached = judge_module.CachedProvider(
                audited,
                Path(root) / "first_valid_judge_cache",
                identity=dict(
                    config=self.judge_config,
                    prompt_sha256=judge_module.prompt_fingerprint(),
                ),
            )
            judge = judge_module.SemanticJudge(cached)
        indexed = {p["instance_id"]: p for p in predictions}
        if len(indexed) != len(predictions) or set(indexed) != {
            q["instance_id"] for q in items
        }:
            raise ValueError("Prediction scope differs from this initial snapshot")
        rows = []
        for item in items:
            if audited:
                audited.instance_id = item["instance_id"]
            row = scoring.grade_item(item, indexed[item["instance_id"]], judge=judge)
            write_new(
                Path(root) / "items" / f"{fingerprint(item['instance_id'])}.json", row
            )
            rows.append(row)
        return rows
