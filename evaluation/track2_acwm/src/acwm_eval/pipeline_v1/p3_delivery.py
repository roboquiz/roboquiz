"""P3 bounded-delivery evidence audit; no model/reader execution or score changes."""
from pathlib import Path
import json,math
from .artifacts import ref,checked,load,read,write,empty_output

def registry(root,output):
    p=Path(root);out=empty_output(output);rows={}
    for branch in ["original","small","large"]:
        v=p/("prediction_"+branch+"_verify_v1/verification.json");assert read(v)["pipeline_execution"]=="PASS"
        rows[branch]={"verification":ref(v)}
    write(out/"registry.json",rows);return {"pipeline_execution":"PASS","branches":3}
def final(root,spec,output):
    import numpy as np
    from PIL import Image,ImageDraw
    p=Path(root);run=p.parent;out=empty_output(output);s=read(spec)
    for item in s["frozen_dependencies"].values():checked(item)
    b3=read(p/"B3_score_v1/result.json");q=load(b3["GT_qualification"]);c3=read(p/"C3_physical_v1/qualification.json")
    assert b3["pipeline_execution"]=="PASS" and b3["N_scored_groups"]==1 and b3["N_completed_prediction_branches"]==3
    assert q["gate"]["status"]=="PASS" and c3["gate"]["status"]=="PHYSICAL_REFERENCE_READY"
    pred={};action_hash=[];results={}
    for name,row in b3["rows"].items():
        a=load(row["audit"]);r=load(row["result"]);assert a["pipeline_execution"]=="PASS"
        pred[name]=np.load(checked(r["prediction"]),allow_pickle=False);results[name]=r
        action_hash.append(r["actions_sha256"]);load(r["binding"]);load(r["chain"])
    assert len(set(action_hash))==3
    # Independent direct-array parity, avoiding codecs and temporal-adapter implementation.
    parity={}
    for name in ["small","large"]:
        mse=sum(float(np.mean((a.astype(np.float32)-b.astype(np.float32))**2)) for a,b in zip(pred["original"],pred[name]))/49
        observed=b3["prediction_distances"][name]["mse"]
        parity[name]={"direct_array_mse":mse,"official":observed,"absolute_difference":abs(mse-observed)}
        assert abs(mse-observed)<1e-12
    scores=b3["score"];o=q["GT_small"]/q["GT_large"];m=parity["small"]["official"]/parity["large"]["official"]
    expected=max(0.,min(1.,m/o if m<=o else (1-m)/(1-o)))
    assert abs(o-scores["oracle_ratio"])<1e-12 and abs(m-scores["model_ratio"])<1e-12 and abs(expected-scores["oracle_ratio_score"])<1e-12
    # Ensure no privileged future-reference frame was inserted by client assembly.
    assert all(r["future_gt_used"] is False for r in results.values())
    usage=read(run/"resource_usage.json");jobs=[r for r in usage["jobs"] if r["identity"].startswith("benchmark2027_p3")]
    assert len({r["identity"] for r in jobs})==len(jobs)
    gpu=sum(r.get("GPU_bound_seconds",0) for r in jobs)
    assert gpu<=s["budgets"]["total_GPU_seconds"]
    failed={
      "benchmark2027_p3_pushT_original_v1":"RESOURCE_BOUNDARY_STOP: unmasked Isaac initialized GPU0/1 contexts; own process stopped, OS0 does not mean success; v2+ masked and guarded",
      "benchmark2027_p3_pushT_original_v2":"CPU geometry pose/CUDA origin mismatch, OS0 but no result; runtime boundary repair -> v4 PASS",
      "benchmark2027_p3_pushT_original_v3":"contact filter nesting signature -> v4 PASS",
      "benchmark2027_p3_original_audit_v1":"MetaControl key schema assumption -> audit_v3 PASS",
      "benchmark2027_p3_original_audit_v2":"raw requested/native gripper limiter audit distinction -> audit_v3 PASS",
      "benchmark2027_p3_c01_small_audit_v1":"audit scheduled before dependency finished -> audit_v2 PASS"}
    assert all(r["exit_status"]==0 or r["identity"] in failed for r in jobs)
    for identity in failed:
        j=run/"jobs"/identity;assert (j/"exit.json").is_file()
    write(out/"ledger_snapshot.json",{"P3_jobs":jobs,"P3_RTX4090_bound_seconds":gpu,"historical_not_reset":True,
        "amount":None,"resource_incident":"first attempt also briefly created GPU0/1 contexts; extra context-seconds unquantified, not whole-stage single-GPU PASS"})
    matrix=[
      {"task":"push_T","episode":106,"metric":"B3","pipeline_execution":"PASS","reader_validity":"qualified native response triplet, direct RGB distance; N1 only","metric_result":"DETERMINATE_CONDITIONAL_SCORE","score":scores["oracle_ratio_score"],"new_predictions":3},
      {"task":"push_T","episode":106,"metric":"C3","pipeline_execution":"PHYSICAL_REFERENCE_PASS","reader_validity":"official query/reader not qualified for new target","metric_result":"DEFERRED_COST","score":None,"new_predictions":0,
       "minimum_gap":"trusted t0 target instance mask/camera binding and registered query controls; no change to existing physical reference"},
      {"task":"build_tower","episode":110,"metric":"B3","pipeline_execution":"INPUT_AUDIT_ONLY","reader_validity":"NOT_TESTED","metric_result":"NOT_SELECTED_INITIAL_COHORT","score":None,"new_predictions":0},
      {"task":"build_tower","episode":110,"metric":"C3","pipeline_execution":"INPUT_AUDIT_ONLY","reader_validity":"NOT_TESTED","metric_result":"NOT_SELECTED_INITIAL_COHORT","score":None,"new_predictions":0}]
    write(out/"matrix.json",{"initial_evaluated_scenes":1,"audited_scene_candidates":2,"rows":matrix,"selected_metric_cells":2,"scored_cells":1,"deferred_cells":1,"inventory_only_cells":2})
    images={"GT original":np.load(checked(q["rows"]["original"]["array"])),"EMA original":pred["original"],"EMA small":pred["small"],"EMA large":pred["large"]}
    ids=[0,8,16,24,32,40,48];canvas=Image.new("RGB",(320*7,280*4),"white");draw=ImageDraw.Draw(canvas)
    for j,(name,video) in enumerate(images.items()):
        for k,i in enumerate(ids):
            canvas.paste(Image.fromarray(video[i]),(320*k,280*j+24));draw.text((320*k+4,280*j+4),name+" t=%.2f"%(i*.24),fill="black")
    canvas.save(out/"overview.jpg",quality=90)
    evidence={"input_audit":ref(p/"input_audit_v1/audit.json"),"B3_qualification":ref(p/"c01_qualification_v1/qualification.json"),
       "B3_result":ref(p/"B3_score_v1/result.json"),"C3_physical":ref(p/"C3_physical_v1/qualification.json"),
       "matrix":ref(out/"matrix.json"),"ledger":ref(out/"ledger_snapshot.json"),"overview":ref(out/"overview.jpg"),
       "gate_tests":ref(run/"jobs/benchmark2027_p3_gate_tests_v1/stdout.log")}
    report=f"""# P3 B3/C3 首轮迁移报告（2026-10-12）

本轮已完成一个新场景 push_T 的 B3 实际模型评测闭环。C3完成物理参考资格，正式视觉读出与预测按成本边界暂缓。第一批25任务的A1–A6/B2结果未修改；本轮不是25任务B3/C3验证。

| 场景/指标 | 执行证据 | 结果状态 |
|---|---|---|
| push_T indomain106 / B3 | 原/小/大三分支GT成功、同初态与重复噪声；三条最终EMA预测及18chunk复核 | 条件确定分数 {scores['oracle_ratio_score']:.8f} |
| push_T indomain106 / C3 | 2880真实物理tick，全接触记录与正对照，物体静止 | PHYSICAL_REFERENCE_READY；DEFERRED_COST；分数null |
| build_tower indomain110 / B3、C3 | 来源、全频动作、45.484s时间及原生判据只读审计 | 未进入本轮一场景cohort，不计成已验证 |

## B3结果与意义
GT小/大MSE={q['GT_small']:.9f}/{q['GT_large']:.9f}，重复噪声={q['repeat_noise']:.9f}；
oracle ratio={scores['oracle_ratio']:.9f}。模型小/大MSE={parity['small']['official']:.9f}/{parity['large']['official']:.9f}，
model ratio={scores['model_ratio']:.9f}，direction_pass={scores['direction_pass']}，官方三角校准分={scores['oracle_ratio_score']:.9f}。
完整分母为1组、3预测分支，无删除，无补seed；c01通过后未运行c02。
分数衡量动作扰动响应比例，不是任务成功率或终局reader准确率。低分不构成pipeline失败。
旧stack_bowls profile与本49帧profile分别报告，不直接混合做宏平均。

同一导出物理初态一致，求解器内部warmstart未序列化；渲染重复有非零噪声。
GT小响应通过已登记噪声门槛，但未做模型repeat噪声统计，因此不能将一组分数解释为严格因果效应或稳定跨seed结论。
FK在源553帧双臂校准，最大位置约0.12mm、旋转0.000303rad；真实applied夹爪与原始requested限速差异均保留。
模型仅接受初始三视图RGB、48×14合法动作、公开指令与固定seed；六chunk只续接本分支预测。
最终80/20 Cosmos EMA iter_000002000、digest 694ffcd955ed7292ce546bb7784c4063e5912f3e2673fdaa3c45b4f356d6aee5，
原profile数值配置不变，RTX4090执行不冒称与A800逐位相同。

## C3保留成果与最小缺口
机器人–目标力最大{c3['max_robot_target_force_N']}N，机器人其他接触残量最大{c3['max_robot_other_force_N']}N；
目标最大平移{c3['translation_m']['t']:.9g}m、旋转{c3['rotation_rad']['t']:.9g}rad。
原始push真实接触提供正对照，不能将旧disabled接触字段当零。
仍缺冻结查询规则所需的可信t0目标实例mask/相机绑定及该目标query控制资格；源capture合同明确未采集实例mask，
不能把堆碗object_policy资格直接继承或偷偷改成颜色/手工query。官方像素静止/机器人运动门槛尚未运行。
已到本场景一次最小适配和约30分钟诊断边界，停止新增采集/reader协议。该格保留null，不是方法无效、也不是模型失败。
恢复时复用现有物理参考，补可信初帧query资产与控制资格后再决定一条C3预测；不重跑本批B3或已通过参考。

## 迁移成本、代码与边界
本轮共5条成功参考回放（original、repeat、small、large、C3）及3条真实模型预测。
业务实现位于acwm_eval/pipeline_v1，scripts保留薄CLI/记录器；当前支持dual-X5固定三视图、0.24s、49帧profile，
不宣称任意机器人/时域即插即用。B3主要成本在合法配对、原生success和动作绑定；评分RGB公式本身直接复用。
build_tower有8个刚体和11371控制tick，完整45.484s来源不能截成11.52s后借终局成功；扩展需要独立时域/成本登记。
C3的初帧实例query与视觉门控多一层适配，当前按用户成本优先规则暂缓。

本轮RTX4090绑定用量（含失败）{gpu:.3f}s / {gpu/3600:.6f}h；上限7200s。金额未知=null，历史账本未重置。
首次原生回放曾在GPU0/1各创建约390/384MiB上下文，已立即停止自身任务并保存证据；额外上下文秒数未量化。
后续用CUDA_VISIBLE_DEVICES=2、逻辑cuda:0、Vulkan物理2和进程GPU守卫；不能把整个阶段说成从未发生资源越界。
没有提交AIHC、没有重训/换checkpoint。所有后续作业串行GPU2，原失败日志与OS退出状态保留，
result缺失的OS0尝试明确工程失败；各修复以新identity完成后置检查。

## 复核
官方FFV1/真实时间MSE与直接数组独立复算差值0；官方三角公式独立复算一致。
16项既有公共层/新资格边界测试通过；实际三分支输入/输出hash、数组shape、checkpoint、seed、18chunk链均通过。
第一批与历史冻结依赖hash全部不变；完整矩阵和费用快照可追溯。formal split=NOT_RUN，单一初态/seed；
无新增真实人工标签，后续图示若经GPT检查只记AI_GPT，不作oracle。
D2–D4继续暂缓，原VLM+r2 pending不影响本B3结果；本报告不post封存历史run。

证据根目录：{p}
B3结果：{evidence['B3_result']['path']}
B3资格：{evidence['B3_qualification']['path']}
C3物理资格：{evidence['C3_physical']['path']}
完整矩阵：{evidence['matrix']['path']}
费用快照：{evidence['ledger']['path']}
"""
    (out/"report.md").write_text(report)
    result={"pipeline_execution":"PASS","delivery":"BOUNDED_P3_PILOT_COMPLETE","B3_score":scores,"C3_status":"DEFERRED_COST",
       "new_predictions":3,"successful_reference_replays":5,"selected_metric_cells":2,"scored_cells":1,"deferred_cells":1,
       "P3_RTX4090_GPU_bound_seconds":gpu,"cost":None,"parity":parity,"formula_parity":abs(expected-scores["oracle_ratio_score"]),
       "failure_resolution":failed,"evidence":evidence,"report":ref(out/"report.md"),"AIHC_jobs":0,"post":False,
       "formal_split":"NOT_RUN","historical_frozen_bindings":"PASS"}
    write(out/"verification.json",result);return {k:v for k,v in result.items() if k not in ["evidence","failure_resolution"]}
def main():
    import argparse
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="mode",required=True)
    for mode in ["registry","final"]:
        a=s.add_parser(mode);a.add_argument("--root",required=True);a.add_argument("--output",required=True)
        if mode=="final":a.add_argument("--spec",required=True)
    a=vars(p.parse_args());m=a.pop("mode");print(json.dumps((registry if m=="registry" else final)(**a)))
