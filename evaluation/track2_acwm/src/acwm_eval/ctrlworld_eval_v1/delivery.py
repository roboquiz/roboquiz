"""CPU visual delivery from immutable readouts; does not rerun any reader."""
import argparse,csv,html,shutil
from pathlib import Path
from .common import read,write,ref,checked
from .score import mean_complete

def deliver(config,score_path,manifest,output):
 import numpy as np
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 c=read(config);s=read(score_path);m=read(manifest);assert s['pipeline_execution']=='PASS' and s['N_registered']==15
 out=Path(output);out.mkdir();assets=out/'media';assets.mkdir()
 def number(x):return '—' if x is None else f'{x:.4f}'
 def e(x):return html.escape(str(x))
 names={'stack_bowls':'堆碗','imitate_sorting_sequence':'模仿排序序列','classify_objects_by_language':'按语言分类','cover_blocks':'覆盖积木','pick_from_conveyor_by_image':'按图像从传送带取物'}
 css='body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172534;background:#f4f6f8}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d8dfe8;text-align:right}th:first-child,td:first-child{text-align:left}article{background:white;padding:18px;margin:20px 0;border-radius:10px}video,img{width:100%;max-width:920px;display:block}video{aspect-ratio:640/410;object-fit:contain;background:#000}small{color:#4a5d72}h1,h2{line-height:1.3}details{margin:14px 0}a{color:#174a9b}'
 parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Ctrl-World 五场景 A/B1</title><style>'+css+'</style><body><h1>Ctrl-World 五场景 A / B1 对照</h1>', '<p>固定 POSTTRAIN050000；现有 native test 每场景 3 条。视频左 GT、右预测。每 32 帧用已观测 GT 历史更新条件，预测未来 1.28 秒；不是从首帧生成整段。B1 不使用视觉 gate，统计全部未来帧；A 仅测开头 8.64 秒的固定 37 帧。</p>','<p>B1 是 AnyPos 读数与仿真实际 EE 的误差，包含 reader 误差；GT-reader 误差作诊断。未知保留完整分母。语言分类缺失源动作所对应区段标为 NOT PREDICTED，不参与 reader 推理；全体误差为未知，另列可观测子集误差。</p>','<table><tr><th>场景 (各3条)</th><th>B1 全体位置 mm</th><th>B1 全体旋转 °</th><th>可观测位置 mm</th><th>可观测旋转 °</th><th>覆盖率</th><th>GT reader mm</th></tr>']
 for t in s['task_rows']:
  gt=t['GT_reader_error']['arms'];g=np.mean([gt[a]['position']['all_frame_metrics']['MAE_mm'] for a in ['left','right']]);parts.append('<tr><td>'+e(names[t['task']])+'</td>'+''.join('<td>'+number(v)+'</td>' for v in [t['B1_position_MAE_mm'],t['B1_rotation_MAE_deg'],t['B1_observed_position_MAE_mm'],t['B1_observed_rotation_MAE_deg']])+f'<td>{t["B1_position_coverage"]:.1%}</td><td>{number(g)}</td></tr>')
 parts.append('</table><h2>A 类指标 · 头部视角</h2><table><tr><th>场景</th><th>A1 PSNR ↑</th><th>A2 SSIM ↑</th><th>A3 JEPA ↑</th><th>A4 Smooth ↑</th><th>A5 MMSE ↓</th><th>A6 Consistency ↑</th></tr>')
 for t in s['task_rows']:
  v=t['A_views']['head'];parts.append('<tr><td>'+e(names[t['task']])+'</td>'+''.join('<td>'+number(x)+'</td>' for x in [v['A1_PSNR_dB'],v['A2_SSIM'],t['A3']['jepa_similarity'],t['A4']['prediction']['score'],v['A5_MMSE'],t['A6']['prediction']['score']])+'</tr>')
 parts.append('</table><p><small>A3 是每场景 3 条视频的集合统计，小样本无偏估计可大于 1，不做稳定排名。A6 保留原公式中的运动权重；它不筛除 B1 视频。三视角原生输入，AnyPos 只读头部 RGB。腕部 A1/A2/A5 在完整 JSON 中列示。</small></p>')
 outputs=[]
 for row in s['rows']:
  sid=row['id'];p=read(checked(m['rows'][sid]['prediction']));err=np.load(checked(row['errors']));b=read(checked(m['rows'][sid]['B1']));ee=np.load(checked(p['actual_ee']));poses={key:np.load(checked(b['lanes'][key]['artifact']))['pose'] for key in ['GT','prediction']}
  from acwm_eval.action_following_v2 import compare
  _,gerr=compare(ee['pose'],poses['GT'],ee['time'],ee['time'])
  fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
  for i,arm in enumerate(['left','right']):
   color=['#2563eb','#d97706'][i]
   for ax,k in zip(axes,['position_mm','rotation_deg']):
    ax.plot(err['time'],err[k][:,i],color=color,lw=1,label=f'Prediction {arm}')
    ax.plot(gerr['time'],gerr[k][:,i],color=color,lw=.8,alpha=.5,linestyle=':',label=f'GT reader {arm}')
  axes[0].set_ylabel('EE position error (mm)');axes[1].set_ylabel('EE rotation error (deg)');axes[1].set_xlabel('Physical time (s)')
  for ax in axes:ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8)
  fig.suptitle(sid+' | no visual gates | missing input remains NaN');fig.tight_layout();plot=assets/(sid+'_errors.png');fig.savefig(plot,dpi=140);plt.close(fig)
  vp=assets/(sid+'.mp4');shutil.copyfile(checked(p['comparison']),vp);op=assets/(sid+'_overview.jpg');shutil.copyfile(checked(p['overview']),op)
  b1=row['B1_actual_EE'];arms=b1['arms'];stat=' / '.join(f'{arm}: {number(arms[arm]["position"]["observed_subset_metrics"]["MAE_mm"])} mm, {number(arms[arm]["rotation"]["observed_subset_metrics"]["MAE_deg"])}°' for arm in ['left','right'])
  parts += [f'<article id="{e(sid)}"><h2>{e(names[row["task"]])} · {e(sid[-2:])}</h2><p>{e(stat)}。可用未来帧 {row["N_available_future"]}/{row["N_frames"]-1}；A: {e(row["A_status"])}</p>',f'<video controls preload="none" poster="media/{e(op.name)}" src="media/{e(vp.name)}"></video>',f'<details><summary>逐帧误差与 GT reader 诊断</summary><img src="media/{e(plot.name)}"></details></article>']
  outputs.append({'id':sid,'video':ref(vp),'overview':ref(op),'errors_plot':ref(plot)})
 parts.append('<p>工程通畅不等于 reader 生成域全面可靠；共享机器人/相机和小样本限制保留；15条中14条来源曾用于AnyPos训练、1条用于其测试，因此不是独立AnyPos跨场景验证。缺失标签/输入造成的未知与 reader 误判不是同一种不确定性。</p></body></html>')
 (out/'index.html').write_text('\n'.join(parts));shutil.copyfile(score_path,out/'scores.json');shutil.copyfile(Path(score_path).parent/'scores.csv',out/'scores.csv')
 write(out/'result.json',{'pipeline_execution':'PASS','N_pairs':len(outputs),'outputs':outputs,'report':ref(out/'index.html'),'score':ref(score_path),'manifest':ref(manifest)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scores',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();deliver(a.config,a.scores,a.manifest,a.output)
