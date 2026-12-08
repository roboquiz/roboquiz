"""Pure layout and arithmetic resolution for single and multi equation scenes."""

import re

OPS = ("plus", "minus", "multiplication", "division")


def equation_groups(labels):
    labels = set(labels)
    questions = sorted({int(m.group(1)) for label in labels
                        if (m := re.fullmatch(r"q(\d+)_mat\d+", label))})
    if questions:
        if any(re.fullmatch(r"(?:mat|t)\d+", label) for label in labels):
            raise ValueError("mixed single and multi equation labels")
        groups = []
        for question in questions:
            prefix = f"q{question}_"
            groups.append((f"q{question}",
                           sorted(label for label in labels if re.fullmatch(prefix + r"mat\d+", label)),
                           sorted(label for label in labels if re.fullmatch(prefix + r"t\d+", label))))
        return groups
    mats = sorted(label for label in labels if re.fullmatch(r"mat\d+", label))
    terms = sorted(label for label in labels if re.fullmatch(r"t\d+", label))
    if not mats:
        raise ValueError("no equation pads in scene")
    return [("single", mats, terms)]


def _calculate(a, op, b):
    if op == "plus":
        return a + b
    if op == "minus":
        return a - b if a >= b else None
    if op == "multiplication":
        return a * b
    if op == "division":
        return a // b if b and a % b == 0 else None
    return None


def solve_group(group, term_values, number_labels, operator_labels):
    question, mats, terms = group
    prefix = "" if question == "single" else question + "_"
    mat_ids = {int(label[len(prefix) + 3:]) for label in mats}
    required = {0, 1, 2, 4} | ({5} if 5 in mat_ids else set())
    if not required <= mat_ids:
        raise ValueError(f"{question}: missing required equation pads")
    values = {}
    for label in terms:
        index = int(label[len(prefix) + 1:])
        if index in values or index not in required or label not in term_values:
            raise ValueError(f"{question}: invalid placed term {label}")
        values[index] = term_values[label]
    missing = sorted(required - values.keys())
    if len(missing) != 1:
        raise ValueError(f"{question}: expected exactly one empty pad, found {len(missing)}")
    index = missing[0]
    accepted = []
    accepted_values = []
    for candidate in (OPS if index == 1 else range(10)):
        trial = {**values, index: candidate}
        if any(k not in trial or trial[k] is None for k in required):
            continue
        calculated = _calculate(trial[0], trial[1], trial[2])
        answer = trial[4] * 10 + trial[5] if 5 in required else trial[4]
        if calculated is None or calculated != answer:
            continue
        accepted_values.append(candidate)
        accepted.extend((operator_labels if index == 1 else number_labels).get(candidate, []))
    if not accepted:
        raise ValueError(f"{question}: no available correct answer piece")
    return {"question_id": question, "missing_mat": f"{prefix}mat{index}",
            "missing_label": f"{prefix}t{index}",
            "missing_list": sorted(set(accepted)), "missing_values": accepted_values}
