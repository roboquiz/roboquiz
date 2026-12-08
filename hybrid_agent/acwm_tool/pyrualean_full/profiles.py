"""Versioned episode settings; historical runs keep their recorded legacy profile."""
import copy
import hashlib
import inspect
import json

import yaml

import os
from .config import PYRUA_LEAN_ROOT, ROOT, LIMITS

DEFAULT_PROFILE = "upstream_robodojo_v1"
LEGACY_PROFILE = "legacy_compact_v2"
PROFILES = (DEFAULT_PROFILE, LEGACY_PROFILE)


def resolve_profile(name=DEFAULT_PROFILE, *, provider=None, model=None, reasoning_effort=None):
    from pyrualean.openai_runtime import run_openai_agent

    if name not in PROFILES:
        raise ValueError("Unknown episode profile")
    defaults = inspect.signature(run_openai_agent).parameters
    if name == LEGACY_PROFILE:
        selected_provider = provider or "gateway"
        result = dict(name=name, provider=selected_provider,
            model=model or ("gpt-6.1-sol" if selected_provider == "openai" else os.environ.get("ROBOEXAM_VLM_MODEL", "deepseek-chat")),
            reasoning_effort=reasoning_effort or "low", python_cells=LIMITS["cell_turns"],
            wall_seconds=LIMITS["episode_wall_seconds"], wall_includes_boot=True,
            episode_requests=LIMITS["episode_requests"], nudges=2, max_tokens=8192,
            images="on-motion", feedback="rich", primitives="full", prompt="compact",
            history="compact", retries=2, request_timeout_s=120, http_timeout_cap_s=120,
            cache_static_prompt=True, tool_choice="auto", image_max_side=0,
            temperature=None, transport_envelope="legacy", parallel_tool_calls=False, cache_policy="explicit")
    else:
        path = PYRUA_LEAN_ROOT / "integrations/xpolicylab/PyRUA_Lean/deploy.yml"
        raw = path.read_bytes()
        cfg = yaml.safe_load(raw)
        opts = cfg["openai_options"]
        selected_provider = provider or "openai"
        if selected_provider != "openai":
            raise ValueError("Upstream alignment requires the available OpenAI provider; gateway remains legacy-only")
        result = dict(name=name, provider=selected_provider,
            model=model or cfg.get("model") or "gpt-6-astra",
            reasoning_effort=reasoning_effort or opts["extra_body"]["reasoning_effort"],
            python_cells=cfg["max_turns"], wall_seconds=cfg["budget_s"], wall_includes_boot=False,
            episode_requests=None, nudges=opts["nudges"], max_tokens=opts["max_tokens"],
            images=cfg["images"], feedback=cfg["feedback"], primitives=cfg["primitives"],
            prompt="upstream_full", history="full", retries=defaults["retries"].default,
            request_timeout_s=defaults["request_timeout_s"].default, http_timeout_cap_s=None,
            cache_static_prompt=False, tool_choice=opts.get("tool_choice", "auto"),
            image_max_side=opts.get("image_max_side", defaults["image_max_side"].default),
            temperature=opts.get("temperature"), transport_envelope="native", parallel_tool_calls=None, cache_policy="provider_default",
            upstream_config=str(path), upstream_config_sha256=hashlib.sha256(raw).hexdigest())
    result["model_variant"] = result["model"] != "gpt-6-astra"
    result["reasoning_override"] = name == DEFAULT_PROFILE and result["reasoning_effort"] != "high"
    result["settings_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def runtime_options(profile):
    return dict(max_tokens=profile["max_tokens"], nudges=profile["nudges"],
        retries=profile["retries"], request_timeout_s=profile["request_timeout_s"],
        tool_choice=profile["tool_choice"], image_max_side=profile["image_max_side"],
        temperature=profile["temperature"], extra_body={"reasoning_effort": profile["reasoning_effort"]})


def episode_prompt(card, adapter, profile, *, include_card=True):
    if profile["prompt"] == "compact":
        from .context import compact_prompt
        return compact_prompt(card, adapter, profile["wall_seconds"], include_card=include_card)
    from pyrualean.play import build_prompt
    if not include_card:
        card = copy.copy(card)
        # The prompt fingerprint omits only the changing task card, not native instructions.
        class TemplateCard:
            max_env_steps = card.max_env_steps
            def render(self): return ""
        card = TemplateCard()
    return build_prompt("cells", card, budget_s=int(profile["wall_seconds"]), max_programs=None,
        images=profile["images"], feedback=profile["feedback"], guides=False,
        budget_mode="calls", adapter=adapter, primitives=profile["primitives"])


def policy_remaining(profile, episode_started, now):
    return max(1, profile["wall_seconds"] - (now - episode_started) if profile["wall_includes_boot"]
        else profile["wall_seconds"])


def watchdog_seconds(profile):
    # Native policy time starts after boot/setup; the outer process deadline must allow both.
    return profile["wall_seconds"] if profile["wall_includes_boot"] else profile["wall_seconds"] + 600 + 300 + 180
