"""AnyPos action-following v2: all registered videos, actual EE truth, no visual gates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

PROTOCOL = "benchmark2027.b1.anypos_direct.v2"
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(b)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def rotations(values):
    """Raw Rot6D stores first column then second column; output columns in world frame."""
    v = np.asarray(values, dtype=np.float64)
    a, b = v[..., :3], v[..., 3:]
    with np.errstate(invalid="ignore", divide="ignore"):
        na = np.linalg.norm(a, axis=-1, keepdims=True)
        x = a / na
        orthogonal = b - np.sum(x * b, axis=-1, keepdims=True) * x
        nb = np.linalg.norm(orthogonal, axis=-1, keepdims=True)
        y = orthogonal / nb
    valid = np.isfinite(v).all(-1) & (na[..., 0] > 1e-8) & (nb[..., 0] > 1e-8)
    matrix = np.stack((x, y, np.cross(x, y)), -1)
    matrix[~valid] = np.nan
    return matrix, valid

def summarize(position_mm, rotation_deg, position_valid, rotation_valid):
    result = {"N_frames": len(position_mm), "N_arm_frames": int(position_mm.size), "arms": {}}
    for arm, j in (("left", 0), ("right", 1)):
        row = {"N_frames": len(position_mm)}
        for label, values, valid in (("position", position_mm[:, j], position_valid[:, j]),
                                     ("rotation", rotation_deg[:, j], rotation_valid[:, j])):
            known = values[valid]
            unit = "mm" if label == "position" else "deg"
            observed = {"MAE_" + unit: float(np.mean(known)) if len(known) else None,
                        "RMSE_" + unit: float(np.sqrt(np.mean(known ** 2))) if len(known) else None,
                        "P95_" + unit: float(np.quantile(known, .95)) if len(known) else None}
            row[label] = {"N_all": len(values), "N_valid": int(valid.sum()), "N_invalid": int((~valid).sum()),
                          "coverage": float(valid.mean()), "status": "COMPLETE" if valid.all() else "PARTIAL",
                          "all_frame_metrics": observed if valid.all() else {k: None for k in observed},
                          "observed_subset_metrics": observed}
        result["arms"][arm] = row
    return result

def compare(reference_pose, prediction_pose, reference_time, prediction_time, *, future_only=True):
    a, b = (np.asarray(x, dtype=np.float64) for x in (reference_pose, prediction_pose))
    t, u = (np.asarray(x, dtype=np.float64) for x in (reference_time, prediction_time))
    if a.ndim != 2 or a.shape[1] != 18 or a.shape != b.shape: raise ValueError("expected matched T x 18 poses")
    if t.shape != (len(a),) or not np.array_equal(t, u) or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("physical time must match exactly and increase; no alignment/interpolation")
    start = int(future_only)
    if len(a) <= start: raise ValueError("no future frames")
    a, b, t = a[start:].reshape(-1, 2, 9), b[start:].reshape(-1, 2, 9), t[start:]
    ra, va = rotations(a[..., 3:]); rb, vb = rotations(b[..., 3:])
    pv = np.isfinite(a[..., :3]).all(-1) & np.isfinite(b[..., :3]).all(-1)
    rv = va & vb
    with np.errstate(invalid="ignore"):
        position = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) * 1000.
        relative = ra.swapaxes(-1, -2) @ rb
        rotation = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    position[~pv] = np.nan; rotation[~rv] = np.nan
    arrays = {"position_mm": position, "rotation_deg": rotation, "position_valid": pv,
              "rotation_valid": rv, "time": t,
              "invalid_position_reason": np.where(pv, "", "NONFINITE_XYZ"),
              "invalid_rotation_reason": np.where(rv, "", "NONFINITE_OR_DEGENERATE_ROT6D")}
    return summarize(position, rotation, pv, rv), arrays

def independent_audit(reference_pose, prediction_pose, arrays):
    """Independent float64 SciPy rotation check, including missing outputs."""
    from scipy.spatial.transform import Rotation
    a, b = [np.asarray(p, np.float64)[1:].reshape(-1, 2, 9) for p in (reference_pose, prediction_pose)]
    pos = np.sqrt(np.sum(np.square(a[..., :3] - b[..., :3]), axis=-1)) * 1000
    np.testing.assert_allclose(pos[arrays["position_valid"]], arrays["position_mm"][arrays["position_valid"]], atol=1e-9)
    for i, j in np.argwhere(arrays["rotation_valid"]):
        matrices = []
        for p in (a[i, j], b[i, j]):
            x = p[3:6] / np.linalg.norm(p[3:6])
            z = np.cross(x, p[6:9]); z /= np.linalg.norm(z)
            y = np.cross(z, x)
            matrices.append(np.column_stack((x, y, z)))
        degrees = (Rotation.from_matrix(matrices[0]).inv() * Rotation.from_matrix(matrices[1])).magnitude() * 180 / np.pi
        np.testing.assert_allclose(degrees, arrays["rotation_deg"][i, j], atol=2e-5)
    return "PASS"

def score(config):
    c = read(config)
    if c["protocol"] != PROTOCOL or c["visual_gate_filtering"] is not False: raise ValueError("requires ungated v2 protocol")
    for p, digest in c["inputs_sha256"].items():
        if sha(p) != digest: raise ValueError("input hash mismatch: " + p)
    out = Path(c["output"]); out.mkdir()
    source = read(c["pose_results"]); rows = source["rows"]
    predrows = [r for r in rows if r["lane"] == "prediction"]
    if {r["id"] for r in predrows} != set(c["registered_prediction_ids"]): raise ValueError("population changed")
    if len(predrows) != len(set(c["registered_prediction_ids"])): raise ValueError("duplicate prediction")
    result_rows, gt_diagnostics, pooled_arrays = [], {}, []
    for r in predrows:
        pred = np.load(source["readouts"][r["id"]]["path"], allow_pickle=False)
        gt_id = r["group"] + "_reference"
        actual = np.load(c["actual_ee"][gt_id], allow_pickle=False)
        reader_gt = np.load(source["readouts"][gt_id]["path"], allow_pickle=False)
        np.testing.assert_array_equal(actual["predicted_pose"], reader_gt["pose"])
        np.testing.assert_array_equal(pred["time"], r["physical_time"])
        stats, arrays = compare(actual["actual_pose"], pred["pose"], actual["time"], pred["time"])
        independent_audit(actual["actual_pose"], pred["pose"], arrays)
        dest = out / (r["id"] + "_direct_errors.npz"); np.savez_compressed(dest, **arrays)
        relative, rel_arrays = compare(reader_gt["pose"], pred["pose"], reader_gt["time"], pred["time"])
        independent_audit(reader_gt["pose"], pred["pose"], rel_arrays)
        if gt_id not in gt_diagnostics:
            gt_stats, gt_arrays = compare(actual["actual_pose"], reader_gt["pose"], actual["time"], reader_gt["time"])
            independent_audit(actual["actual_pose"], reader_gt["pose"], gt_arrays)
            gt_diagnostics[gt_id] = gt_stats
        result_rows.append({"id": r["id"], "group": r["group"], "seed": r["seed"],
                            "included": True, "primary_actual_EE": stats,
                            "auxiliary_reader_to_reader": relative, "errors": str(dest), "errors_sha256": sha(dest)})
        pooled_arrays.append(arrays)
    concat = {k: np.concatenate([a[k] for a in pooled_arrays]) for k in ("position_mm", "rotation_deg", "position_valid", "rotation_valid")}
    pooled = summarize(**concat)
    if pooled["N_arm_frames"] != c["expected_future_arm_frames"]: raise ValueError("denominator changed")
    for p, digest in c["inputs_sha256"].items():
        if sha(p) != digest: raise ValueError("input changed during scoring: " + p)
    result = {"schema": PROTOCOL, "pipeline_execution": "PASS", "visual_gate_filtering": False,
              "N_registered": len(predrows), "N_included": len(result_rows), "N_gate_excluded": 0,
              "N_future_arm_frames": pooled["N_arm_frames"], "independent_SciPy_audit": "PASS",
              "primary_reference": "same-time actual simulator EE link state, world XYZ and rotation",
              "reader_validity": "KNOWN_SCENE_GT_LIMITED; GENERATED_DOMAIN_NOT_QUALIFIED",
              "interpretation": "Raw reader-based pose error; includes AnyPos estimation error. No scalar success score.",
              "pairs": result_rows, "pooled_all_registered": pooled, "GT_reader_diagnostics": gt_diagnostics,
              "input_hashes": c["inputs_sha256"], "config_sha256": sha(config)}
    write(out / "result.json", result)
    lines = ["# B1 AnyPos 直接轨迹误差 v2", "", "全部六条预测直接评分，无视觉 gate；主参照为仿真实际 EE，辅助 reader-to-reader 单列。位置单位 mm，旋转单位 deg。", "",
             "|组/seed|左位置MAE|右位置MAE|左旋转MAE|右旋转MAE|", "|---|---:|---:|---:|---:|"]
    for r in result_rows:
        a = r["primary_actual_EE"]["arms"]
        vals = [a[side][kind]["all_frame_metrics"]["MAE_" + unit] for kind, unit in (("position", "mm"), ("rotation", "deg")) for side in ("left", "right")]
        lines.append("|" + str(r["group"]) + "/" + str(r["seed"]) + "|" + "|".join("unknown" if v is None else f"{v:.3f}" for v in vals) + "|")
    lines += ["", "完整576臂帧保留；无效位置/旋转单列，出现缺测时全体均值null。有限输出不证明AnyPos在崩坏生成图像上准确；误差同时包含生成模型与reader误差。"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: result[k] for k in ("pipeline_execution", "N_registered", "N_included", "N_future_arm_frames")}))

def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--config", required=True)
    score(p.parse_args().config)
