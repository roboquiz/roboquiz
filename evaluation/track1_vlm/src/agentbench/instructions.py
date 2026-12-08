"""Model-facing task instructions: the Feishu wording for the 17 RoboDojo tasks.

Only the instruction text passed to the model changes; scenes, layouts, native
task code and native success checks stay as provided. The runtime (which swaps
the instruction in every observation) and the initial-truth compiler both call
``model_instruction`` with the same object table, so they cannot disagree.

``objects`` maps each scene label to at least ``category`` and ``category_idx``:
``layout_objects`` builds it from a layout, and the truth scene already has it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .storage import file_sha, read_json

TABLE_PATH = Path(__file__).parent / "data/task_instructions.v2.json"


class InstructionError(ValueError):
    """The layout or native text does not fit the registered instruction rule."""


def load_table(path=TABLE_PATH) -> dict:
    table = read_json(Path(path))
    if table.get("schema") != "agentbench.task-instructions.v2":
        raise InstructionError("instruction_table_schema_invalid")
    return table


def table_sha256(path=TABLE_PATH) -> str:
    return file_sha(Path(path))


def layout_objects(layout: dict) -> dict:
    """Flatten a RoboDojo layout into ``{label: {category, category_idx}}``."""
    objects = {}
    for group in layout.values():
        if not isinstance(group, dict):
            continue
        for entries in group.values():
            for entry in entries if isinstance(entries, list) else [entries]:
                if not isinstance(entry, dict) or not isinstance(entry.get("label"), str):
                    continue
                label = entry["label"]
                if label in objects:
                    raise InstructionError(f"instruction_layout_label_repeated:{label}")
                objects[label] = dict(
                    category=entry.get("category"), category_idx=entry.get("category_idx")
                )
    return objects


def registered_order(task: str, table: dict | None = None):
    entry = (table or load_table())["tasks"].get(task)
    return None if entry is None else entry.get("registered_order")


def _members(objects, category):
    return sorted(
        label for label, obj in objects.items() if obj.get("category") == category
    )


def _basket_category(objects, prefix):
    categories = {
        obj.get("category")
        for label, obj in objects.items()
        if label.startswith(prefix + "_")
    }
    if len(categories) != 1 or None in categories:
        raise InstructionError(f"instruction_basket_category_unbound:{prefix}")
    return categories.pop()


def _pour_colors(objects, entry):
    colors = {}
    for kind, palette in (
        ("bottle", entry["bottle_color_by_index"]),
        ("bowl", entry["bowl_color_by_index"]),
    ):
        for i in range(3):
            label = f"{kind}_{i}"
            index = objects.get(label, {}).get("category_idx")
            if type(index) is not int or str(index) not in palette:
                raise InstructionError(f"instruction_pour_color_unknown:{label}")
            colors[label] = palette[str(index)]
    return colors


def _stacking_groups(objects, entry):
    sizes = Counter(
        obj.get("category_idx")
        for obj in objects.values()
        if obj.get("category") == entry["piece_category"]
    )
    by_size = {}
    for index, size in sizes.items():
        if size in by_size:
            raise InstructionError("instruction_group_sizes_unsupported")
        by_size[size] = index
    order = entry["registered_order"]
    if sorted(by_size) != sorted(order):
        raise InstructionError("instruction_group_sizes_unsupported")
    groups = []
    for size in order:
        index = by_size[size]
        shape = entry["shape_by_category_idx"].get(str(index))
        if shape is None:
            raise InstructionError(f"instruction_piece_shape_unknown:{index}")
        groups.append(dict(category_idx=index, count=size, shape=shape))
    return groups


def _with_order(entry, **parameters):
    if "registered_order" in entry:
        parameters["registered_order"] = list(entry["registered_order"])
    return parameters


def model_instruction(task: str, objects: dict, table: dict | None = None):
    """Return ``{"text", "parameters"}`` for a registered task, else ``None``."""
    entry = (table or load_table())["tasks"].get(task)
    if entry is None:
        return None
    rule = entry["rule"]
    if rule == "native":
        return dict(text=entry["native"], parameters=_with_order(entry))
    if rule == "fixed":
        return dict(text=entry["text"], parameters=_with_order(entry))
    if rule == "category_baskets":
        values = {
            side: _basket_category(objects, prefix)
            for side, prefix in entry["basket_label_prefixes"].items()
        }
        return dict(
            text=entry["template"].format(**values),
            parameters=dict(basket_categories=values),
        )
    if rule == "pour_pairs":
        colors = _pour_colors(objects, entry)
        pairs = [[colors[f"bottle_{i}"], colors[f"bowl_{i}"]] for i in range(3)]
        return dict(text=entry["template"].format(**colors), parameters=dict(pairs=pairs))
    if rule == "digit_count":
        count = len(_members(objects, entry["digit_category"]))
        word = entry["count_words"].get(str(count))
        if word is None:
            raise InstructionError(f"instruction_digit_count_unsupported:{count}")
        return dict(
            text=entry["template"].format(count=word), parameters=dict(digit_count=count)
        )
    if rule == "fixed_order":
        for category in entry["registered_order"]:
            if len(_members(objects, category)) != 1:
                raise InstructionError(f"instruction_ordered_object_unbound:{category}")
        names = [entry["names"][category] for category in entry["registered_order"]]
        return dict(text=entry["template"].format(*names), parameters=_with_order(entry))
    if rule == "group_order":
        groups = _stacking_groups(objects, entry)
        values = {}
        for i, group in enumerate(groups):
            values[f"count_{i}"] = group["count"]
            values[f"shape_{i}"] = group["shape"]
        return dict(
            text=entry["template"].format(**values),
            parameters=_with_order(entry, groups=groups),
        )
    raise InstructionError(f"instruction_rule_unknown:{rule}")


def check_native(task: str, native_text: str, objects: dict, table: dict | None = None):
    """Fail closed when the native instruction is not the audited one for this layout."""
    table = table or load_table()
    entry = table["tasks"].get(task)
    if entry is None:
        return
    rule = entry["rule"]
    if rule == "category_baskets":
        expected = model_instruction(task, objects, table)["text"]
    elif rule == "pour_pairs":
        expected = entry["native_template"].format(**_pour_colors(objects, entry))
    else:
        expected = entry["native"]
    if native_text != expected:
        raise InstructionError("instruction_native_text_changed")
