"""Exact native RGB/PTS equivalence for sparse, repeated and long-GOP queries."""
from pathlib import Path
import sys

import av
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Hy-Embodied-0.5-VLA'))
from hy_vla.data.benchmark2027_video import decode_selected_rgb
from lerobot.datasets.video_utils import decode_video_frames_torchvision


@pytest.mark.parametrize('gop',[1,12,50])
def test_decoder_preserves_RGB_and_float32_nearest_PTS(tmp_path,gop):
    torch.set_num_threads(1)
    path=tmp_path/'synthetic.mp4'
    with av.open(str(path),'w') as container:
        stream=container.add_stream('libx264',rate=25)
        stream.width=64;stream.height=48;stream.pix_fmt='yuv420p';stream.gop_size=gop
        for i in range(70):
            image=np.zeros((48,64,3),np.uint8)
            image[...,0]=(i*3)%256;image[...,1]=np.arange(64)[None,:];image[...,2]=np.arange(48)[:,None]
            frame=av.VideoFrame.from_ndarray(image,format='rgb24')
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    for query in ([0.,0.,0.,.04],[.4,1.2,2.],[2.68,.4,1.2,.4],[.421,.779,1.981]):
        expected=decode_video_frames_torchvision(path,query,.04)
        for sparse in (False,True):
            actual=decode_selected_rgb(path,query,.04,sparse=sparse)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
