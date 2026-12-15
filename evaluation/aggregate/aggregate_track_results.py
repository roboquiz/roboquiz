"""Rebuild six-tag tables from released episode scores; no model execution.

Usage: python aggregate_track_results.py CACHE REFERENCE_JSONL CONDITIONAL_JSON PAPER
CACHE contains vlm/, vlm-cases.json, policy.json, policy-button-states.json.
VLM inputs come from the 391-case diagnostic panel export (e.g. 1,955 complete
episodes / 575 task--setting rows, or earlier snapshots), while full 600-case
T1 TSR counts are tallied in analyze_capability_contrasts.py.
"""
import csv, hashlib, json, sys
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean

SETTINGS = ['ID', 'V', 'S', 'B', 'REC']
# Preserve the frozen result schema: internal T is displayed as S (Order & stages).
TAGS = list('GRFPTM')
VLM = ['gpt-6.1-sol-xhigh', 'deepseek-v4.1-flash-high', 'minimax-m3.1-flash-high', 'glm-5.3-flash-high', 'gpt-6-luna-xhigh']
POLICY = ['G05', 'HyVLA', 'XVLA', 'Pi_05', 'OpenDM']

def readcsv(p):
    return list(csv.DictReader(p.open()))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def f(x):
    return float(x) if x not in ['', None, 'NA'] else None

def profile(rows, key='success'):
    out = {}
    for tag in TAGS + ['Overall']:
        rr = [r for r in rows if (tag=='Overall' or tag in r['tags']) and r.get(key) is not None]
        groups = defaultdict(list)
        for r in rr: groups[(r['setting'],r['task'])].append(r[key])
        by_setting = {}
        for setting in SETTINGS:
            vals = [mean(v) for (s,t),v in groups.items() if s==setting]
            if vals: by_setting[setting] = mean(vals)
        out[tag] = dict(value=mean(by_setting.values()) if by_setting else None,
                        n=len(rr), settings=by_setting,
                        task_cells=len(groups), numerator=sum(r[key] for r in rr))
    return out

def main():
    cache, reference, conditional, paper = map(Path, sys.argv[1:])
    outdir=paper/'data/track_results_20261112';outdir.mkdir(exist_ok=True)
    tasks={}
    for line in (paper/'tables/task_capability_mapping.tex').read_text().splitlines():
        cells=line.split('&')
        if len(cells)==8 and any('checkmark' in c for c in cells[1:7]):
            tasks[cells[0].strip().lower().replace(' ','_')]=[t for t,c in zip(TAGS,cells[1:7]) if 'checkmark' in c]
    assert len(tasks)==24
    def tags(task, eligible=True):
        z=tasks[task.lower()].copy()
        if task.lower() in ['solve_equation','set_button_colors'] and not eligible:z.remove('M')
        return z
    cases=json.loads((cache/'vlm-cases.json').read_text())
    vlm_rows=readcsv(cache/'vlm/tables/episodes.csv')
    task_rows=readcsv(cache/'vlm/tables/tasks.csv')
    assert vlm_rows and task_rows
    assert set(VLM) <= {r['model'] for r in vlm_rows}
    assert set(VLM) <= {r['model'] for r in task_rows}
    rows=[]
    for r in vlm_rows:
        c=cases[r['case_id']];task=r['task'];eligible=True
        success={'True':1,'False':0,'':None}[r['success']]
        if success is None and r['status'] in ['success','failure']:
            success=int(r['status']=='success')
        if task=='solve_equation':
            eligible='three equations' in (c.get('instruction') or '').lower()
        if task=='set_button_colors':
            if r['used_layout']:
                cc=[v for v in cases.values() if v['task_name']==task and v['layout_id']==int(r['used_layout'])]
                assert len(cc)==1;c=cc[0]
            state=c['state'];eligible=all(x!=y for x,y in zip(state['start_colors'],state['target_colors']))
        rows.append(dict(track='T1',model=r['model'],task=task.lower(),setting=r['setting'],case_id=r['case_id'],
                         success=success,success_source='success' if r['success'] else 'status',tags=tags(task,eligible),
                         native_score=f(r['subtask_native']),progress=f(r['subtask_progress_v1']),
                         vqa_components={k:f(r[k]) for k in ['v1_A','v1_B','v1_C1','v3_A5','v3_A6','v3_C4']}))
    # Confirm episode success aggregation against the released task rows, without
    # treating sparse per-episode C2/C3 fields as the full process assessment.
    for r in task_rows:
        group=[x for x in rows if x['model']==r['model'] and x['task']==r['task'].lower() and x['setting']==r['setting']]
        assert len(group)==int(r['cases'])
        scored=[x['success'] for x in group if x['success'] is not None]
        if r['Success']:
            assert abs(mean(scored)-float(r['Success']))<1e-10
        # Four GLM rows have no numeric success but explicitly say status=failure.
        # Use that recorded terminal status; do not discard their entire task.
    pol=json.loads((cache/'policy.json').read_text())
    states=json.loads((cache/'policy-button-states.json').read_text())
    for model in POLICY:
        for r in pol['models'][model]['episodes']:
            task=r['task'];eligible=True
            if task=='solve_equation':eligible='three equations' in r['source_case'].get('prompt','').lower()
            if task=='set_button_colors':
                st=states[r['_path']];eligible=all(a!=b for a,b in zip(st['start_colors'],st['target_colors']))
            setting={'id':'ID','visual':'V','semantic':'S','behavior':'B','recovery':'REC'}[r['split']]
            assert isinstance(r['success'],bool) and 0<=r['score_0to100']<=100
            rows.append(dict(track='T3',model=model,task=task.lower(),setting=setting,
                             case_id=f"{task}/{r['split']}/{r['episode']}",success=int(r['success']),
                             subtask=r['score_0to100']/100,tags=tags(task,eligible),source=r['_path']))
        idrows=[r for r in rows if r['model']==model and r['setting']=='ID']
        assert abs(mean(r['success'] for r in idrows)-pol['models'][model]['summaries']['overall']['task_success_rate'])<1e-10
    special={r['identity']:r['eligible_for_M'] for r in json.loads(conditional.read_text())['conditional_M']}
    rr=[json.loads(l) for l in reference.read_text().splitlines()]
    for r in rr:
        rows.append(dict(track='reference',model='ours_'+r['condition'],task=r['task'].lower(),
                         setting='B' if r['setting']=='behavior' else r['setting'],case_id=r['case_key'],
                         success=r['metrics']['task_success']['value'],subtask=r['metrics']['native_execution']['value'],
                         tags=tags(r['task'],special.get(r['identity'],True))))
    assert len({(r['model'], r['case_id']) for r in rows}) == len(rows)
    report=dict(aggregation='Mean episodes within task and setting; mean tasks within setting; mean settings. Overall counts each task/case once. Conditional M uses scenario requirements; no performance-based selection.',models={})
    for model in VLM+POLICY+['ours_B','ours_C']:
        rs=[r for r in rows if r['model']==model]
        item=dict(n=len(rs),by_setting=dict(Counter(r['setting'] for r in rs)),capabilities=profile(rs),subtask=profile(rs,'subtask'))
        if model in VLM:
            tr=[r for r in task_rows if r['model']==model]
            item['vqa_by_tag']={}
            for tag in TAGS+['Overall']:
                # VQA/process scores are released at task x setting granularity;
                # report design-task groups rather than invent per-episode C2/C3.
                item['vqa_by_tag'][tag]={}
                for key in ['VQA','A','B','C','A5','A6','C1','C2','C3','C4','Subtask']:
                    scopes={}
                    for setting in SETTINGS:
                        vals=[f(t[key]) for t in tr if t['setting']==setting and (tag=='Overall' or tag in tasks[t['task'].lower()]) and f(t[key]) is not None]
                        if vals:scopes[setting]=mean(vals)
                    item['vqa_by_tag'][tag][key]=dict(value=mean(scopes.values()) if scopes else None,settings=scopes)
            item['source_leaderboard']=next(r for r in readcsv(cache/'vlm/tables/leaderboard.csv') if r['model']==model)
        report['models'][model]=item
        print(model,len(rs),[round(item['capabilities'][t]['value']*100,2) for t in TAGS+['Overall']])
    old=json.loads((paper/'data/reference_results_20261112/capability_tsr.json').read_text())
    full='All'
    for c in 'BC':
        for t in TAGS+['Overall']:
            a=report['models']['ours_'+c]['capabilities'][t]['value'];b=old['scopes'][full][c][t]['tsr']
            assert abs(a-b)<1e-12,(full,c,t,a,b)
    inputs=[cache/'vlm/tables/episodes.csv',cache/'vlm/tables/tasks.csv',cache/'vlm/tables/leaderboard.csv',cache/'vlm-cases.json',cache/'policy.json',cache/'policy-button-states.json',reference,conditional,paper/'tables/task_capability_mapping.tex']
    report['inputs']=[dict(path=str(p),sha256=sha(p)) for p in inputs]
    for name,obj in [('summary.json',report),('episodes.json',rows),('vlm_task_scores.json',task_rows)]:
        (outdir/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    (outdir/'policy_source_manifest.json').write_text(json.dumps(pol['sources'],indent=2)+'\n')
    (outdir/'conditional_membership.json').write_text(json.dumps(dict(vlm={k:v for k,v in cases.items() if v['task_name'] in ['solve_equation','set_button_colors']},policy_buttons=states),indent=2)+'\n')

if __name__=='__main__':main()
