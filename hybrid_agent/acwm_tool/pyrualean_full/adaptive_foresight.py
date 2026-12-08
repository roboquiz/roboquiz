"""Complete-candidate forecasts; fixed evidence geometry and explicit timing assumptions."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .foresight import predict,current_frames
from pyrualean_acwm.planning import CAMS

def anchor_display_frames(snapshot,frames):
    # The first displayed tile is exact current RGB in both groups. Raw VAE
    # reconstruction remains in window_0.npz; future prediction pixels stay intact.
    anchored={c:v.copy() for c,v in frames.items()}
    for c in CAMS:
        size=(320,256) if c==CAMS[0] else (160,128)
        anchored[c][0]=np.asarray(Image.fromarray(snapshot.images[c]).resize(size,Image.Resampling.BILINEAR))
    return anchored

def evidence(snapshot,plan,out,synthetic):
    windows=len(plan.ee20)//32
    if synthetic:
        frames,records=predict(snapshot,plan,windows,out/'prediction')
        frames=anchor_display_frames(snapshot,frames)
        (out/'display_anchor.json').write_text(json.dumps(dict(initial_frame='exact resized current real RGB; same for none/adaptive',future_frames='unmodified ACWM outputs',raw_decoder_initial_preserved_in='prediction/window_0.npz'),indent=2)+'\n')
    else:
        frames=current_frames(snapshot,windows);records=[]
    # Always store the full forecast, not just the review tiles.
    if synthetic:
        import imageio.v2 as iio
        for camera in CAMS:
            iio.mimwrite(out/(camera+'_prediction.mp4'),frames[camera],fps=6.25,macro_block_size=None)
    return frames,records

def keyframes(plan):
    last=len(plan.ee20)//4
    # Native operation endpoints precede uniform filler. No outcome-based selection.
    important=[0,last]
    for b in plan.boundaries:
        for key in ('body_end','end'):
            k=min(last,max(0,round(b[key]/4)))
            if k not in important:important.append(k)
    important=sorted(set(important))
    if len(important)>8:
        important=[important[round(i*(len(important)-1)/7)] for i in range(8)]
    for k in [round(last*i/7) for i in range(8)]+list(range(last+1)):
        if len(important)>=8:break
        if k not in important:important.append(k)
    while len(important)<8:important.append(last)
    return sorted(important)

def panels(frames,label,bundle_id,out,plan,*,synthetic):
    indices=keyframes(plan);out=Path(out);result=[];layouts=[]
    for name,height in [('head',568),('wrists',312),('workspace',568)]:
        image=Image.new('RGB',(1280,height),'black');draw=ImageDraw.Draw(image);tiles=[]
        tileh=284 if name!='wrists' else 156
        for i,k in enumerate(indices):
            x,y=(i%4)*320,(i//4)*tileh
            kind='REAL ANCHOR' if k==0 else 'PREDICTED' if synthetic else 'CURRENT REAL; NO FUTURE'
            draw.text((x+2,y+2),f'{label} {kind} t={k*.16:.2f}s',fill='white')
            if name=='head':array=frames[CAMS[0]][k]
            elif name=='workspace':array=np.asarray(Image.fromarray(frames[CAMS[0]][k][64:192,80:240]).resize((320,256)))
            else:array=np.concatenate([frames[CAMS[1]][k],frames[CAMS[2]][k]],axis=1)
            image.paste(Image.fromarray(array),(x,y+26))
            tiles.append(dict(frame_index=k,time_s=k*.16,rgb_box=[x,y+26,x+320,y+26+array.shape[0]],future=k>0))
        draw.text((4,image.height-12),bundle_id[:12]+' | full candidate; feedback timing is a hypothesis',fill='white')
        p=out/f'{label}_{name}.png';image.save(p);result.append(p.read_bytes())
        layouts.append(dict(file=p.name,candidate_id=label,view=name,tiles=tiles))
    (out/f'{label}_panel_layout.json').write_text(json.dumps(layouts,indent=2)+'\n')
    return result
