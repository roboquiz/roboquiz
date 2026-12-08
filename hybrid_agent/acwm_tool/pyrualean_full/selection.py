"""The VLM reports evidence and scores; only the harness selects an action."""
import json,math

LABELS=('A','B','C')
TIE_RULE='highest score; exact ties use displayed ID order A, then B, then C'

def resolve_scores(assessments):
    if not isinstance(assessments,list) or len(assessments)!=3:raise ValueError('Exactly three scored assessments required')
    items={}
    for a in assessments:
        if not isinstance(a,dict) or set(a)!={'candidate_id','score','evidence'}:raise ValueError('Assessment fields are candidate_id, score, evidence only')
        label=a['candidate_id'];score=a['score'];evidence=a['evidence']
        if label not in LABELS or label in items:raise ValueError('Score each of A,B,C exactly once')
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=5:raise ValueError('Scores must be finite numbers in [0,5]; invalid is never replaced with zero')
        if not isinstance(evidence,str) or not evidence.strip():raise ValueError('Each score requires nonempty visible-outcome evidence')
        items[label]=dict(candidate_id=label,score=float(score),evidence=evidence)
    ordered=[items[k] for k in LABELS];scores=[a['score'] for a in ordered]
    winner=max(LABELS,key=lambda k:(items[k]['score'],-LABELS.index(k)))
    tied=[k for k in LABELS if items[k]['score']==items[winner]['score']]
    return dict(candidate_id=winner,scores=scores,evidence=[a['evidence'] for a in ordered],
        assessments=ordered,tied_max_ids=tied,tie_rule=TIE_RULE,harness_selection=True,
        reason='Deterministic harness argmax of VLM scores; '+TIE_RULE)

def assessment_from_call(function,bundle,*,allow_legacy=False,validate=True):
    """Decode audited submissions; use exactly the production argmax for v2."""
    try:a=json.loads(function.get('arguments',''))
    except (ValueError,TypeError):return None
    if not isinstance(a,dict) or a.get('bundle_id')!=bundle:return None
    if function.get('name')=='score_candidates':
        if set(a)!={'bundle_id','assessments'}:return None
        try:return dict(bundle_id=bundle,**resolve_scores(a['assessments']))
        except (ValueError,KeyError,TypeError):return None
    if not allow_legacy or function.get('name')!='execute_selected' or a.get('candidate_id') not in LABELS:return None
    if validate:
        try:
            values=a['scores']
            if len(values)!=3 or any(isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) or not 0<=s<=5 for s in values):return None
            if len(a['evidence'])!=3 or not isinstance(a['reason'],str) or values[LABELS.index(a['candidate_id'])]<max(values):return None
        except (ValueError,KeyError,TypeError):return None
    return a
