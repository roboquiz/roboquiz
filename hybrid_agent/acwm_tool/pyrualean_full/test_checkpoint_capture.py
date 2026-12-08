from pyrualean_full.test_native_harness import harness
from pyrualean_full.native_harness import NativeHorizonToolkit
from pyrualean_full.toolkit import HorizonToolkit
from pyrualean.arms import ArmResult
from PIL import Image
from io import BytesIO

def png(color):
    b=BytesIO();Image.new('RGB',(8,8),color).save(b,format='PNG');return b.getvalue()

def test_external_home_returns_real_three_cameras_plus_requested_crop(tmp_path,monkeypatch):
    h=harness(tmp_path);names=('head','left','right');type(h.robo).ON_MOTION_IMAGES=names
    pics={x:png((i+1,0,0)) for i,x in enumerate(names)};h.robo.artifact=lambda name:pics[name]
    crop=png((9,0,0))
    def native_call(self,name,args):
        h.env.step_n+=1;return ArmResult(dict(stdout='home, then requested crop'),[crop])
    monkeypatch.setattr(HorizonToolkit,'execute_tool',native_call)
    r=h.execute_tool('python',{'code':'home then crop'})
    assert len(r.images)==4 and r.images[0]==crop
    assert r.images[1:]==list(pics.values())
    assert r.result['visual_batch']['image_roles']==['real_evidence']+['real_checkpoint']*3
    assert r.result['native_control_status']['step']==1

def test_external_motion_does_not_duplicate_already_returned_three_cameras(tmp_path,monkeypatch):
    h=harness(tmp_path);names=('head','left','right');type(h.robo).ON_MOTION_IMAGES=names
    pics={x:png((i+1,0,0)) for i,x in enumerate(names)};h.robo.artifact=lambda name:pics[name]
    def native_call(self,name,args):
        h.env.step_n+=1;return ArmResult(dict(stdout='home and all views'),list(pics.values()))
    monkeypatch.setattr(HorizonToolkit,'execute_tool',native_call)
    r=h.execute_tool('python',{})
    assert r.images==list(pics.values()) and r.result['visual_batch']['image_roles']==['real_checkpoint']*3
