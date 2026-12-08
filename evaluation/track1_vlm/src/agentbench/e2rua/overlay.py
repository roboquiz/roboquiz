"""e²RUA harness overlays: the only harness change an evolution round may make.

All models share one base harness (tools, executor, budgets, prompts, scenes,
scoring). An evolution round adds exactly one overlay to the runs of the model
under study; without an overlay the prompt is byte-identical to the shared base.

Two schemas are accepted:

* ``agentbench.e2rua.harness-overlay.v1``: notes the model wrote itself
  (``general``, ``procedures``, ``task_notes``), appended after the budget
  paragraph.
* ``agentbench.e2rua.harness-overlay.v2``: guidance proposed by the fixed
  e²RUA evaluator after a trace-grounded diagnosis. Besides the appended
  guidance it may add text to the end of a named prompt section
  (``section_addenda``) and replace the policy-only ``Early termination
  protocol`` section (``section_replacements``). Tool schemas, the goal
  executor, budgets, guards, observations and scoring cannot be changed.

An overlay is usable in a run only when it is schema-valid, its guard report
passed for exactly this content and it carries an approval receipt. Its
SHA-256 is recorded in run.json and in every episode's worker record.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = "agentbench.e2rua.harness-overlay.v1"
SCHEMA_V2 = "agentbench.e2rua.harness-overlay.v2"
LIMITS = dict(general=12, procedures=8, task_notes_per_task=6, item_chars=320, total_chars=6000)
LIMITS_V2 = dict(general=16, procedures=12, task_notes_per_task=8, item_chars=700,
                 total_chars=16000, section_chars=4000)
HEADER = ("\n\nExperience notes from your previous evaluation round. You wrote them after reviewing aggregate "
          "diagnostics of your own earlier episodes on other scenes; they are general strategies, not facts about "
          "this scene. Always trust the current images and tool results over these notes.\n")
HEADER_V2 = ("\n\n# Evaluator guidance (e²RUA harness round {round})\n"
             "An external evaluator wrote this guidance after diagnosing earlier episodes on other scenes. It "
             "describes general strategies and common failure patterns, not facts about this scene. Always trust "
             "the current images, measurements and tool results over this guidance.\n")
# Sections of the base prompt that guidance may extend (by exact header title).
EXTENSIBLE_SECTIONS = ("Shared goal execution agentbench.goal-motion.v1", "Gateway backend and tool boundary",
                       "Host-managed action interface v3", "Early termination protocol")
# Sections that only state policy (no facts about tools or the executor) may be replaced.
REPLACEABLE_SECTIONS = ("Early termination protocol",)
CONTENT_KEYS = ("general", "procedures", "task_notes")
CONTENT_KEYS_V2 = CONTENT_KEYS + ("section_addenda", "section_replacements")


class OverlayError(ValueError):
    pass


def canonical(overlay) -> bytes:
    return json.dumps(overlay, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256(overlay) -> str:
    return hashlib.sha256(canonical(overlay)).hexdigest()


def content(overlay) -> dict:
    """The part that reaches prompts (hashed separately from receipts)."""
    keys = CONTENT_KEYS_V2 if overlay.get("schema") == SCHEMA_V2 else CONTENT_KEYS
    return {k: overlay.get(k, {} if k in ("task_notes", "section_addenda", "section_replacements") else [])
            for k in keys}


def validate(overlay, *, tasks=None) -> None:
    if not isinstance(overlay, dict) or overlay.get("schema") not in (SCHEMA, SCHEMA_V2):
        raise OverlayError("overlay_schema")
    v2 = overlay["schema"] == SCHEMA_V2
    limits = LIMITS_V2 if v2 else LIMITS
    for key in ("family", "round"):
        if key not in overlay:
            raise OverlayError(f"overlay_missing_{key}")
    if type(overlay["round"]) is not int or overlay["round"] < 1:
        raise OverlayError("overlay_round_must_be_positive")
    body = content(overlay)
    for key in ("general", "procedures"):
        rows = body[key]
        if not isinstance(rows, list) or len(rows) > limits[key]:
            raise OverlayError(f"overlay_{key}_list")
        _strings(rows, key, limits["item_chars"])
    notes = body["task_notes"]
    if not isinstance(notes, dict):
        raise OverlayError("overlay_task_notes")
    for task, rows in notes.items():
        if tasks is not None and task not in tasks:
            raise OverlayError(f"overlay_unknown_task:{task}")
        if not isinstance(rows, list) or len(rows) > limits["task_notes_per_task"]:
            raise OverlayError(f"overlay_task_notes_list:{task}")
        _strings(rows, task, limits["item_chars"])
    total = sum(len(s) for s in body["general"] + body["procedures"]) + sum(
        len(s) for rows in notes.values() for s in rows)
    if v2:
        addenda, replacements = body["section_addenda"], body["section_replacements"]
        if not isinstance(addenda, dict) or not isinstance(replacements, dict):
            raise OverlayError("overlay_sections")
        for title, rows in addenda.items():
            if title not in EXTENSIBLE_SECTIONS:
                raise OverlayError(f"overlay_section_not_extensible:{title}")
            if not isinstance(rows, list) or not rows:
                raise OverlayError(f"overlay_section_addenda_list:{title}")
            _strings(rows, title, limits["item_chars"])
            total += sum(len(s) for s in rows)
        for title, text in replacements.items():
            if title not in REPLACEABLE_SECTIONS:
                raise OverlayError(f"overlay_section_not_replaceable:{title}")
            if not isinstance(text, str) or not text.strip() or len(text) > limits["section_chars"]:
                raise OverlayError(f"overlay_section_replacement_invalid:{title}")
            total += len(text)
    if total > limits["total_chars"]:
        raise OverlayError("overlay_too_long")


def _strings(rows, where, limit):
    for row in rows:
        if not isinstance(row, str) or not row.strip() or len(row) > limit:
            raise OverlayError(f"overlay_item_invalid:{where}")


def render(overlay, task) -> str:
    """The exact text appended after the budget paragraph for one task's episode."""
    v2 = overlay.get("schema") == SCHEMA_V2
    lines = [HEADER_V2.format(round=overlay["round"]) if v2 else HEADER]
    if overlay.get("general"):
        lines.append("General strategies:\n" + "".join(f"- {s.strip()}\n" for s in overlay["general"]))
    rows = (overlay.get("task_notes") or {}).get(task) or []
    if rows:
        lines.append("Notes for this task type:\n" + "".join(f"- {s.strip()}\n" for s in rows))
    if overlay.get("procedures"):
        lines.append("Procedures:\n" + "".join(f"- {s.strip()}\n" for s in overlay["procedures"]))
    return "".join(lines)


def _section_span(prompt, title):
    """(start of body, end of body) of '# title' in the base prompt."""
    match = re.search(r"(?m)^# " + re.escape(title) + r"\n", prompt)
    if match is None:
        raise OverlayError(f"overlay_section_missing:{title}")
    start = match.end()
    ends = [m.start() for m in re.finditer(r"(?m)^# ", prompt[start:])]
    tail = prompt.find("\nCommon function protocol:", start)
    end = start + ends[0] - 1 if ends else len(prompt)
    if tail != -1:
        end = min(end, tail)
    return start, end


def apply(overlay, prompt, task) -> str:
    """The full system prompt for one episode: section edits, then appended guidance."""
    if overlay.get("schema") == SCHEMA_V2:
        for title, text in sorted((overlay.get("section_replacements") or {}).items()):
            start, end = _section_span(prompt, title)
            old = prompt[start:end]
            trailing = old[len(old.rstrip("\n")):]
            prompt = prompt[:start] + text.strip() + trailing + prompt[end:]
        for title, rows in sorted((overlay.get("section_addenda") or {}).items()):
            start, end = _section_span(prompt, title)
            old = prompt[start:end]
            body = old.rstrip("\n")
            added = "".join(f"\n{s.strip()}" for s in rows)
            prompt = prompt[:start] + body + added + old[len(body):] + prompt[end:]
    return prompt + render(overlay, task)


def load_for_run(path) -> dict:
    """Load an approved overlay for a run config; refuse anything unguarded or unapproved."""
    path = Path(path)
    overlay = json.loads(path.read_text())
    validate(overlay)
    guard = overlay.get("guard") or {}
    approval = overlay.get("approval") or {}
    digest = sha256(content(overlay))
    if guard.get("passed") is not True or guard.get("content_sha256") != digest:
        raise OverlayError("overlay_guard_not_passed_for_this_content")
    if approval.get("content_sha256") != digest or not approval.get("by") or not approval.get("mode"):
        raise OverlayError("overlay_not_approved")
    return {"path": str(path), "sha256": sha256(overlay), "content_sha256": digest,
            "family": overlay["family"], "round": overlay["round"], "overlay": overlay}
