"""Pure real-reader HyVLA pose conversion, with no ROS or model loading.

Wire: per-arm native-base XYZ, contiguous first-two rotation columns, opening
fraction. Training: UMI XYZ, first-two rotation rows, gripper in physical metres.
Relative actions are measured against the chunk's initial wrist transform,
never accumulated across adjacent actions. Grippers remain absolute metres.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

WIDTH_M = .08
W = np.array([[0,1,0],[-1,0,0],[0,0,1]],dtype=float)
P = np.array([[0,0,1],[1,0,0],[0,1,0]],dtype=float)


def _array(value, width):
    result=np.asarray(value)
    if result.ndim not in (1,2) or result.shape[-1]!=width or result.dtype.kind not in 'ifu':
        raise ValueError(f'expected a finite {width}-vector or matrix of such vectors')
    result=result.astype(float,copy=True)
    if not np.isfinite(result).all():raise ValueError('non-finite pose')
    return result


def _matrix(d6, rows=False):
    v=np.asarray(d6,float);a=v[:3];b=v[3:]
    na=np.linalg.norm(a)
    if na<1e-8:raise ValueError('degenerate first rotation axis')
    a=a/na;b=b-a*np.dot(a,b);nb=np.linalg.norm(b)
    if nb<1e-8:raise ValueError('degenerate second rotation axis')
    b=b/nb;c=np.cross(a,b)
    return np.stack((a,b,c),axis=0 if rows else 1)


def wire_to_posquat16(wire):
    wire=_array(wire,20)
    if wire.ndim!=1:raise ValueError('one wire state required')
    if np.any(wire[[9,19]]<0) or np.any(wire[[9,19]]>1):raise ValueError('wire opening must lie in [0,1]')
    out=[]
    for i in (0,10):
        out.extend(wire[i:i+3]);out.extend(Rotation.from_matrix(_matrix(wire[i+3:i+9])).as_quat())
        out.append(wire[i+9]*WIDTH_M)
    return np.asarray(out)


def _coordinate_transform(poses,inverse=False):
    original=_array(poses,16);v=np.atleast_2d(original).copy()
    for i in (0,8):
        matrix=Rotation.from_quat(v[:,i+3:i+7]).as_matrix()
        if inverse:
            v[:,i:i+3]=v[:,i:i+3]@W
            matrix=W.T@matrix@P.T
        else:
            v[:,i:i+3]=v[:,i:i+3]@W.T
            matrix=W@matrix@P
        v[:,i+3:i+7]=Rotation.from_matrix(matrix).as_quat()
    return v[0] if original.ndim==1 else v


def native_to_umi(poses):return _coordinate_transform(poses)
def umi_to_native(poses):return _coordinate_transform(poses,True)


def pose_to_row6d20(poses):
    original=_array(poses,16);v=np.atleast_2d(original);out=np.empty((len(v),20))
    for i,j in ((0,0),(8,10)):
        matrix=Rotation.from_quat(v[:,i+3:i+7]).as_matrix()
        out[:,j:j+3]=v[:,i:i+3];out[:,j+3:j+9]=matrix[:,:2,:].reshape(-1,6);out[:,j+9]=v[:,i+7]
    return out[0] if original.ndim==1 else out


def posquat16_to_wire(poses):
    original=_array(poses,16);v=np.atleast_2d(original);out=np.empty((len(v),20))
    for i,j in ((0,0),(8,10)):
        matrix=Rotation.from_quat(v[:,i+3:i+7]).as_matrix()
        out[:,j:j+3]=v[:,i:i+3];out[:,j+3:j+6]=matrix[:,:,0];out[:,j+6:j+9]=matrix[:,:,1]
        out[:,j+9]=v[:,i+7]/WIDTH_M
    # Do not hide predicted gripper overshoot. Caller records its range and
    # decides whether the output can enter the separate hardware contract.
    return out[0] if original.ndim==1 else out


def relative_to_absolute(relative,initial_umi16):
    """Decode chunk-relative UMI targets to native-base absolute PosQuat16."""
    relative=_array(relative,20);initial=_array(initial_umi16,16)
    if relative.ndim!=2 or not len(relative) or initial.ndim!=1:raise ValueError('chunk and one initial state required')
    out=np.empty((len(relative),16))
    for j,i in ((0,0),(10,8)):
        r0=Rotation.from_quat(initial[i+3:i+7]).as_matrix();p0=initial[i:i+3]
        rotations=np.stack([_matrix(row[j+3:j+9],rows=True) for row in relative])
        out[:,i:i+3]=relative[:,j:j+3]@r0.T+p0
        out[:,i+3:i+7]=Rotation.from_matrix(r0@rotations).as_quat()
        out[:,i+7]=relative[:,j+9]
    return umi_to_native(out)
