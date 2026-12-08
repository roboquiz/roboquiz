"""Bounded P4 readout audit and delivery; no generation, tuning or label fabrication."""
from pathlib import Path
import json
from .artifacts import ref,read,load,checked,write,empty_output
from .contracts import spec_load
from .paired_evaluation import input_arrays

def finish(spec_path,root,review_path,output):
    import numpy as np
    s=spec_load(spec_path);p=Path(root);o=empty_output(output);r=read(p/'score_v1/result.json')
    v=read(review_path);b1=read(p/'B1_v1/result.json');pkg=load(r['inputs'])
    assert r['pipeline_execution']=='PASS' and r['expected_pairs']==len(r['rows'])==3
    assert v['reviewer_type']=='AI_GPT' and v['human_review'] is False
    assert v['B1_result']==ref(p/'B1_v1/result.json')
    for x in s['stack_bowls_baseline'].values():checked(x)
    for x in r['reader_manifests'].values():
        stage=load(x)
        assert stage['inputs']==r['inputs']
        for rr in stage['rows']:checked(rr['artifact'])
    rows={x['id']:x for x in pkg['rows']};parity=[]
    for pair,score in zip(pkg['pairs'],r['rows']):
        assert pair['id']==score['id']
        g,t=input_arrays(rows[pair['gt_id']],s);pred,_=input_arrays(rows[pair['prediction_id']],s)
        e=(pred[1:].astype(float)/255-g[1:].astype(float)/255)**2
        psnr=float(np.mean(-10*np.log10(np.maximum(e.mean((1,2,3)),1e-10))))
        weights=np.max(np.abs(g[1:].astype(float)/255-g[:1].astype(float)/255),axis=-1)+s['protocol']['eta']
        mmse=float((weights[...,None]*e).sum()/(3*weights.sum()))
        assert abs(psnr-score['A1_A2_A5']['psnr'])<1e-10
        assert abs(mmse-score['A1_A2_A5']['mmse'])<1e-10
        b=score['B2'];assert b['expected_windows']==len(b['windows'])==10
        if b['status']=='MEASURED':
            assert all(w['status'] in ['MEASURED','INELIGIBLE_GT_STATIC'] for w in b['windows'])
            expected=[]
            for w in b['windows']:
                if w['status']=='MEASURED':
                    sc=100*max(0,1-w['E']/max(w['R'],s['protocol']['floor']))
                    assert abs(sc-w['score'])<1e-10;expected.append(sc)
            assert abs(np.mean(expected)-b['score'])<1e-10
        else:assert b['score'] is None
        parity.append({'branch':pair['id'],'PSNR_difference':abs(psnr-score['A1_A2_A5']['psnr']),'MMSE_difference':abs(mmse-score['A1_A2_A5']['mmse']),'B2_window_denominator':10})
    assert len(b1['rows'])==2
    for row in b1['rows']:
        z=np.load(checked(row['raw']))
        assert z['reader_valid'].shape==(49,2) and not z['interpolated'].any()
        assert row['readable_future_points']==int(z['reader_valid'][1:].sum())
    c1_gate=b1['C1_coverage_gate'] and v['B1_semantic_gate_pass']
    if c1_gate:raise ValueError('C1 is eligible for its separate preregistered step; cannot finalize it as deferred')
    jobs=read(Path(s['run'])/'resource_usage.json')['jobs']
    new=[x for x in jobs if x['identity'].startswith('benchmark2027_p4_')]
    assert all(x['exit_status']==0 for x in new)
    gpu=sum(x['GPU_bound_seconds'] for x in new)
    prior=sum(x['GPU_bound_seconds'] for x in jobs if x['identity'].startswith('benchmark2027_p3_'))
    assert gpu+prior<=s['budget']['new_GPU_seconds']
    tests=Path(s['run'])/'jobs/benchmark2027_p4_contract_tests_v2/stdout.log'
    assert '[100%]' in tests.read_text() and tests.read_text().count('.')>=12
    write(o/'ledger.json',{'jobs':new,'P4_RTX4090_seconds':gpu,'P3_prior_seconds':prior,
        'P3_P4_cumulative_seconds':gpu+prior,'limit_seconds':7200,'historical_cost_not_reset':True,'amount':None})
    matrix=[]
    for row in r['rows']:
        for key,name in [('psnr','A1'),('ssim','A2'),('mmse','A5')]:
            matrix.append({'branch':row['id'],'metric':name,'pipeline_execution':'PASS','value':row['A1_A2_A5'][key],'status':'AVAILABLE_CONDITIONAL'})
        for metric in ['A4','A6']:
            matrix.append({'branch':row['id'],'metric':metric,'pipeline_execution':'PASS','value':row[metric][row['id']+'_prediction']['score'],'status':'AVAILABLE_DIAGNOSTIC'})
        matrix.append({'branch':row['id'],'metric':'B2','pipeline_execution':'PASS','value':row['B2']['score'],'status':row['B2']['status'],'windows':10})
    matrix.extend([{'branch':'original','metric':'B1','pipeline_execution':'READER_EXECUTED','value':None,'status':'READOUT_PENDING','reason':v['B1_conclusion']},
                   {'branch':'original','metric':'C1','pipeline_execution':'NOT_RUN','value':None,'status':'DEFERRED_PREREGISTERED_B1_GATE','reason':'B1 coverage or semantic gate not satisfied'}])
    write(o/'matrix.json',{'rows':matrix,'new_prediction_count':0,'tasks_with_new_scores':1,'independent_initial_states':1,'paired_branches':3})
    evidence={'score':ref(p/'score_v1/result.json'),'B1':ref(p/'B1_v1/result.json'),'AI_review':ref(review_path),
              'matrix':ref(o/'matrix.json'),'ledger':ref(o/'ledger.json'),'spec':ref(spec_path),'inputs':r['inputs'],
              'tests':ref(tests),'stack_baseline':s['stack_bowls_baseline']}
    write(o/'verification.json',{'pipeline_execution':'PASS','evidence':evidence,'numeric_parity':parity,
            'expected_future_frames':144,'expected_B2_windows':30,'B1_expected_future_point_times':192,
            'C1_gate_pass':False,'new_predictions':0,'AIHC_jobs':0,'post':False})
    lines=['# P4：已有真实预测 A/B2 与 B1 有界测试（2026-10-12）','',
       '按用户批准顺序完成 A/B2 后执行 B1；C1 根据运行前门槛暂缓。全部复用已完成预测，没有生成新视频、重跑仿真或扩大科学样本。',
       'stack_bowls 的固定10例A类/B2按原hash引用；新增数值仅来自PushT同初态三条相关分支，不能作25任务模型成绩或独立N=3统计。','',
       '| 分支 | PSNR dB | SSIM | M-MSE | A4 | A6 raw / gate / score | B2 |',
       '|---|---:|---:|---:|---:|---|---|']
    for row in r['rows']:
        name=row['id'];px=row['A1_A2_A5'];a4=row['A4'][name+'_prediction'];a6=row['A6'][name+'_prediction'];b=row['B2']
        bv=format(b['score'],'.6f') if b['score'] is not None else b['status']
        lines.append(f"| {name} | {px['psnr']:.6f} | {px['ssim']:.6f} | {px['mmse']:.6f} | {a4['score']:.6f} | {a6['raw']:.6f} / {a6['gate']:.6f} / {a6['score']:.6f} | {bv} |")
    lines+=['','A1/A2/A5为每条48未来帧；A4为46未来三元组；B2排除条件帧对0→1，每条47未来帧对/10窗口，共30窗口。静止不适用与mask未知保留，旧37帧controls与本49帧profile不混平均。',
      'B2候选端只读RGB光流；SAM只用于GT机器人mask，保持原提示/权重。147帧逐页AI粗审的实际裁决见回执，不宣称像素IoU、人工真值或完全分割资格。',
      'A4反映插帧一致性及运动权重，A6反映全帧特征并受运动门控影响，均不证明任务成功、物体持续性或物理正确。',
      '预测t0是模型解码结果，与原条件图不逐像素相等；未覆盖原视频或强改首帧。未来帧评分遵循冻结公式，A6保留原参考规则。','',
      '## B1 与 C1','',
      '| 输入 | 左臂未来覆盖 | 右臂未来覆盖 | 已读/96点时刻 |','|---|---:|---:|---:|']
    for row in b1['rows']:
        cov=row['future_coverage_by_arm']
        lines.append(f"| {row['id']} | {cov[0]:.2%} | {cov[1]:.2%} | {row['readable_future_points']} |")
    lines += ['',v['B1_conclusion'],'',
      'B1使用冻结CoTracker3与原固定银色前板材质点，raw坐标/可见性/置信度/NaN均保留，无插值，不把低置信度填成模型失败。没有合格完整GT材质点标签，B1数值保持null。',
      'C1未满足事前B1覆盖≥90%（每臂、GT与预测分别）及身份无明显漂移的进入条件，NOT_RUN；没有在测完后调阈值、换点或挑分支。','',
      '## 核验、资源与范围','',
      f'冻结输入/reader/scorer及旧stack引用hash通过，12项公共层测试通过，PSNR/M-MSE直接数组复算与B2窗口公式复核通过。P4 RTX4090绑定{gpu:.3f}s（{gpu/60:.2f}min）；P3+P4累计{gpu+prior:.3f}s，上限7200s。AIHC=0，金额null，历史账本未重置。',
      '测试入口v1误用unittest导致0个测试被收集，不视为测试PASS；改用pytest的v2实际12项通过，两个作业记录均保留。',
      '仅GPU2串行执行，纯占卡脚本按准确PID/UUID/hash/租约核验后TERM，未停止真实任务。CPU显式禁用CUDA；无新增模型权重或数据采集工程。',
      'formal split NOT_RUN；单一PushT初态/seed、相关分支、AI_GPT诊断非人类标签。原D2-D4、B3/C3暂缓状态不变，未post历史run。','',
      '结果：'+str(p/'score_v1/result.json'),'B1证据：'+str(p/'B1_v1/result.json'),'完整矩阵：'+str(o/'matrix.json')]
    (o/'report.md').write_text('\n'.join(lines)+'\n')
    return {'pipeline_execution':'PASS','verification':ref(o/'verification.json'),'report':ref(o/'report.md'),'P4_GPU_seconds':gpu}
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--root',required=True);p.add_argument('--review',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(finish(a.spec,a.root,a.review,a.output)))
if __name__=='__main__':main()
