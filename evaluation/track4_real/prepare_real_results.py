"""Freeze the reviewed T4 inclusion ledger and render T4-only tables.

No model calls or rescoring. Original scores and the previous snapshot remain
unchanged. Input is the independently checked real-record audit directory.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get('ROBOQUIZ_DATA_ROOT') or os.environ.get('ROBOQUIZ_PAPER_ROOT') or os.environ.get('ROBOEXAM_DATA_ROOT') or os.environ.get('ROBOEXAM_PAPER_ROOT') or Path(__file__).resolve().parents[1])
MODELS = ['X-VLA', 'HyVLA', 'FastWAM', 'OpenWAM', 'pi0.5']
TASKS = {'T2': 'Towel', 'T3': 'Puzzle'}
CONDITIONS = ['ID', 'V', 'S', 'B', 'Continuation']
HUMAN = ['executionQuality', 'efficiency', 'safety', 'recoveryRobustness']
METRICS = ['path_length_m', 'end_displacement_mean_m', 'sparc_mean']


def label(model):
    return {'pi0.5': r'$\pi_{0.5}$', 'FastWAM': 'Fast-WAM'}.get(model, model)


def texrow(values):
    return ' & '.join(map(str, values)) + r' \\' + '\n'


def fmt(value, digits=2):
    return '--' if value is None else f'{value:.{digits}f}'


def group_model_rows(text):
    """Show each model once across its adjacent task or catalog rows."""
    if r'\multirow' in text:
        return text
    model_labels = {label(model) for model in MODELS}
    lines = text.splitlines()
    output, index, groups = [], 0, 0
    while index < len(lines):
        fields = lines[index].split(' & ')
        model = fields[0].strip()
        if len(fields) < 2 or model not in model_labels:
            output.append(lines[index])
            index += 1
            continue
        end = index + 1
        while end < len(lines) and lines[end].split(' & ')[0].strip() == model:
            end += 1
        if groups and output[-1] != r'\midrule':
            output.append(r'\midrule')
        for row in range(index, end):
            fields = lines[row].split(' & ')
            fields[0] = (r'\multirow{' + str(end - index) + r'}{*}{' + model + '}'
                         if row == index else '')
            output.append(' & '.join(fields))
        groups += 1
        index = end
    return '\n'.join(output) + '\n'


def aggregate(rows):
    versions = Counter(r['score_version'] for r in rows)
    result = dict(n=len(rows), successes=sum(r['success'] for r in rows),
                  tsr=100 * mean(r['success'] for r in rows),
                  subtask=mean(r['subtask_exported'] for r in rows) if len(versions) == 1 else None,
                  score_versions=dict(versions), stop_counts=dict(Counter(r['stop_reason'] for r in rows)))
    for key in METRICS + HUMAN:
        vals = [r[key] for r in rows if r[key] is not None]
        result[key] = mean(vals) if vals else None
        result[key + '_n'] = len(vals)
    return result


def table_start(caption, table_label, columns, headers, wide=True):
    env = 'table*' if wide else 'table'
    return ('\\begin{' + env + '}[!tp]\n\\centering\\footnotesize\n'
            '\\setlength{\\tabcolsep}{4pt}\n\\caption{' + caption + '}\n'
            '\\label{' + table_label + '}\n\\begin{tabular}{' + columns + '}\n\\toprule\n'
            + texrow(headers) + '\\midrule\n')


def finish(text, name, wide=True):
    env = 'table*' if wide else 'table'
    (ROOT / 'tables' / name).write_text(group_model_rows(text) + '\\bottomrule\n\\end{tabular}\n\\end{' + env + '}\n')


def finish_panel(text, name):
    text=text.replace('\\begin{table}[!tp]',r'\begin{minipage}[t]{.48\textwidth}\vspace{0pt}',1)
    (ROOT/'tables'/name).write_text(group_model_rows(text)+'\\bottomrule\n\\end{tabular}\n\\end{minipage}\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/real_results_20261116')
    args = parser.parse_args()
    audit, out = args.audit, args.output
    source_bytes = (audit / 'source_projection.json').read_bytes()
    source = json.loads(source_bytes)
    by_id = {r['run_id']: r for r in source['runs']}
    with (audit / 'inclusion_candidates.csv').open() as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == len(by_id) == 234
    rows, provenance = [], []
    for entry in ledger:
        s = by_id[entry['run_id']]
        obj, config = s['score']['objective'], s['server_config']
        assert int(entry['success_raw']) == int(entry['success_accepted']) == obj['taskSuccess']
        assert int(entry['k']) == obj['completedSubgoals'] == sum(g['completed'] for g in obj['subgoals'])
        assert abs(obj['subgoalProgress'] - obj['completedSubgoals'] / obj['totalSubgoals']) <= 0.5e-6 + 1e-12
        provenance.append(dict(run_id=entry['run_id'], source_directory=entry['source_directory'],
                               included=entry['selected_candidate'] == 'True', hashes=s['hashes'],
                               objective=obj, model=s['manifest_summary']['model'],
                               instruction=s['reset']['instruction'], setting=s['reset']['setting'],
                               client_profile=config['clientProfile'], media=s['media_records']))
        if entry['selected_candidate'] != 'True':
            continue
        assert s['package_complete'] is True
        row = dict(run_id=entry['run_id'], session_id=entry['session_id'], model=entry['model'],
                   source_task_id=entry['task_id'], task=TASKS[entry['task_id']], case=entry['case'],
                   condition=entry['condition'], scope='Continuation' if entry['condition']=='Continuation' else 'Ordinary',
                   success=obj['taskSuccess'], completed_subgoals=obj['completedSubgoals'],
                   total_subgoals=obj['totalSubgoals'], subtask_exported=100*obj['subgoalProgress'],
                   score_version=entry['score_version'], checkpoint=entry['checkpoint'],
                   interface=entry['interface'], attempt=entry['attempt'],
                   stop_reason=entry['stop_reason'], stop_detail=entry['stop_detail'],
                   retry_count=obj['retryCount'], intervention_count=obj['interventionCount'],
                   annotation_adjudication=entry['terminal_label_status'],
                   **{k:s['metrics']['aggregate'][k]['value'] for k in METRICS},
                   **{k:s['score']['humanEvaluation']['dimensionAverages'][k] for k in HUMAN})
        rows.append(row)
    assert len(rows) == len({(r['model'],r['task'],r['case']) for r in rows}) == 230
    summary = dict(n=230, archived_packages=234, model_order=MODELS, models={},
                   overall_two_tasks=None, scoring_adjudication_id='T4_SUCCESS_LABEL_PRECEDENCE_20261116',
                   stop_counts=dict(Counter(r['stop_reason'] for r in rows)),
                   failure_details=dict(Counter(r['stop_detail'] for r in rows if r['stop_reason']=='client_failed')))
    for model in MODELS:
        tasks = {}
        for task in TASKS.values():
            rr = [r for r in rows if r['model']==model and r['task']==task]
            assert Counter(r['condition'] for r in rr)=={'ID':5,'V':5,'S':5,'B':5,'Continuation':3}
            scopes = {scope:aggregate([r for r in rr if r['scope']==scope]) for scope in ['Ordinary','Continuation']}
            versions = defaultdict(list)
            for r in rr:
                versions[(r['score_version'],r['scope'])].append(r)
            tasks[task] = dict(**aggregate(rr), scopes=scopes,
                               conditions={c:aggregate([r for r in rr if r['condition']==c]) for c in CONDITIONS},
                               versioned=[dict(version=k[0],scope=k[1],**aggregate(v)) for k,v in sorted(versions.items())])
        summary['models'][model] = dict(tasks=tasks)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'source_manifest.json').write_text(json.dumps(dict(source_root=source['source_root'],
        audit_projection_sha256=hashlib.sha256(source_bytes).hexdigest(), metadata_snapshot_sha256=source['snapshot_sha256'],
        inclusion_basis='Author-approved current audit-v2 ledger for the T4 paper update, 2026-11-16',
        raw_scores_preserved=True, whole_mcap_hashes_recomputed=False, runs=provenance),indent=2,ensure_ascii=False)+'\n')
    for name in ['inclusion_candidates.csv','duplicate_decisions.csv','deployment_versions.csv','SCORING_ADJUDICATION.json','metric_cache_discrepancies.json']:
        shutil.copy2(audit/name,out/name)

    result=table_start(r'\textbf{T4 task outcomes.} Success counts (successes/cases) underlie the SR percentages in \cref{tab:capabilities}. Ordinary combines five cases each for ID, V-, S-, and B-OOD; Continuation (Cont.) has three separate cases per model and task. Subtask (\%) uses the common four-item puzzle catalog. Towel catalogs are reported separately in \cref{tab:real-towel-catalogs}.',
                       'tab:real-results','llrrrrrrrr',['Model','Task','ID','V-OOD','S-OOD','B-OOD','Ordinary','Cont.','Ord. Sub.','Cont. Sub.'])
    catalogs=table_start(r'\textbf{Towel Subtask by scoring catalog.} Each row averages the original Subtask percentages of $n$ recordings using the same catalog and scope. The four-item catalog adds flexible-state re-observation/adjustment to the three common items defined in \cref{app:real-scoring}. Cont. denotes continuation.',
                         'tab:real-towel-catalogs','lllrr',['Model','Catalog','Scope','$n$','Subtask'],False)
    motion=table_start(r'\textbf{Measured motion on ordinary T4 cases.} Each row includes 20 cases. Path length sums both arms; displacement and SPARC average them. Parentheses give valid SPARC counts. These summaries cover variable recording windows and do not define task success or an efficiency ranking.',
                       'tab:real-motion','llrrr',['Model','Task','Path (m)','Displ. (cm)','SPARC (valid $n$)'])
    ratings=table_start(r'\textbf{On-site ratings on ordinary cases (1--3).} Each row averages 20 saved ratings, one on-site evaluator per run. Q/E/S/R are execution quality, efficiency, safety, and the exported recovery-robustness rating; the latter is not a simulation REC measurement.',
                        'tab:real-ratings','llrrrr',['Model','Task','Q','E','S','R'],False)
    for model in MODELS:
        for task in TASKS.values():
            a=summary['models'][model]['tasks'][task];ordinary=a['scopes']['Ordinary'];cont=a['scopes']['Continuation']
            counts=[f"{a['conditions'][c]['successes']}/{a['conditions'][c]['n']}" for c in CONDITIONS[:4]]
            result+=texrow([label(model),task]+counts+[f"{ordinary['successes']}/20",f"{cont['successes']}/3",fmt(ordinary['subtask']) if task=='Puzzle' else '--',fmt(cont['subtask']) if task=='Puzzle' else '--'])
            motion+=texrow([label(model),task,fmt(ordinary['path_length_m']),fmt(100*ordinary['end_displacement_mean_m']),f"{fmt(ordinary['sparc_mean'])} ({ordinary['sparc_mean_n']})"])
            ratings+=texrow([label(model),task]+[fmt(ordinary[k]) for k in HUMAN])
            if task=='Towel':
                for v in a['versioned']:
                    catalogs+=texrow([label(model),'3 items' if v['version'].startswith('t2_three') else '4 items','Cont.' if v['scope']=='Continuation' else 'Ordinary',v['n'],fmt(v['subtask'])])
    finish(result,'real_results.tex');finish_panel(catalogs,'real_towel_catalogs.tex')
    finish(motion,'real_motion.tex');finish_panel(ratings,'real_ratings.tex')
    print(json.dumps({'n':len(rows),'output':str(out),'stop_counts':summary['stop_counts'],'failure_details':summary['failure_details']}))

if __name__=='__main__':
    main()
