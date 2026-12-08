"""Persist Codex's actual selected-frame observations, never human ground truth."""
import argparse
from pathlib import Path
from .common import read,write,ref,checked
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args();c=read(a.config);out=Path(a.output);out.mkdir()
notes={
 'stack_bowls_01':'Five overview times: broad arm and bowl layout agrees visually; no gross whole-arm collapse seen in these selected stills. Not a full-video or pose accuracy label.',
 'cover_blocks_01':'Five overview times: covering, later uncovering and return motions broadly appear in both lanes. Fine held-object/gripper edges differ; no pixel accuracy claim.',
 'imitate_sorting_sequence_01':'The external demonstration arm is visible in addition to the two evaluated agent arms. At17.84s the prediction has a blurred/different demonstration-arm appearance over the far tray. AnyPos B1 scores only the two agent EE labels, not this extra arm.',
 'pick_from_conveyor_by_image_01':'Initial conveyor does not contain later objects. Later overview frames depict incoming objects and basket placement after causal GT history updates. This does not demonstrate prediction of unseen future object identity from the initial frame.',
 'classify_objects_by_language_01':'The31.84,95.60,127.44s overview rows are visibly marked NOT PREDICTED for invalid-command gaps;63.72s has a valid paired prediction. Black placeholders are availability display, not generated model failures.'}
rows=[]
for sid,note in notes.items():
 p=Path(c['output_root'])/'predictions'/sid/'result.json';r=read(p);checked(r['overview']);n=r['N_frames'];frames=sorted(set([0,n//4,n//2,3*n//4,n-1]));rows.append({'id':sid,'overview':r['overview'],'frame_indices':frames,'physical_times_s':[f/25 for f in frames],'observation':note})
write(out/'result.json',{'pipeline_execution':'PASS','reviewer_type':'AI_GPT','human_ground_truth':False,'selection':'first registered episode per task; fixed quarter-time overview frames','N_overviews':5,'N_paired_timestamps':25,'rows':rows,'used_for_scores_or_filtering':False,'boundary':'selected stills only; not temporal, pixel-mask, pose or generated-domain reader qualification'})
