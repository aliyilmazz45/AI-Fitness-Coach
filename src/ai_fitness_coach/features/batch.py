"""Vectorized offline implementation of the unchanged live feature schema.

Native previous-frame velocities are computed before causal resampling.
Processed per recording, so no pose, timestamp or velocity crosses sources.
"""
import numpy as np
from ai_fitness_coach.features.world import FEATURE_DIM,ANGLE_TRIPLETS


def encode_sequence_batch(world,timestamps_s,*,coordinate_space,visibility=.7,max_gap_s=.2):
    if coordinate_space!='world_xyz':raise ValueError('Only world_xyz is supported')
    p=np.asarray(world,dtype=np.float32);times=np.asarray(timestamps_s,dtype=np.float64)
    if p.ndim!=3 or p.shape[1:]!=(33,4) or times.shape!=(len(p),):raise ValueError('Pose/time shape mismatch')
    if (not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.isfinite(visibility) or not 0<=visibility<=1
            or not np.isfinite(max_gap_s) or max_gap_s<=0):raise ValueError('Invalid feature timing or visibility')
    if not len(p):return np.empty((0,FEATURE_DIM),np.float32)
    finite=np.isfinite(p).all(axis=2)
    vis=np.where(finite,np.clip(p[:,:,3],0,1),0)
    mask=finite&(vis>=visibility)
    side_lengths=[];side_valid=[]
    for shoulder,hip in [(11,23),(12,24)]:
        good=mask[:,shoulder]&mask[:,hip]
        length=np.linalg.norm(p[:,shoulder,:3]-p[:,hip,:3],axis=1)
        side_lengths.append(np.where(good,length,0));side_valid.append(good)
    count=side_valid[0].astype(int)+side_valid[1].astype(int)
    scale=np.divide(side_lengths[0]+side_lengths[1],count,out=np.zeros(len(p),np.float32),where=count>0)
    normalized=mask[:,23]&mask[:,24]&np.isfinite(scale)&(scale>1e-6)
    mask &= normalized[:,None]
    root=(p[:,23,:3]+p[:,24,:3])/2
    xyz=np.zeros((len(p),33,3),np.float32)
    raw=np.divide(p[:,:,:3]-root[:,None,:],scale[:,None,None],
                  out=np.zeros_like(xyz),where=normalized[:,None,None])
    xyz[mask]=raw[mask]
    velocity=np.zeros_like(xyz);vmask=np.zeros_like(mask)
    if len(p)>1:
        dt=np.diff(times);vmask[1:]=mask[1:]&mask[:-1]&(dt[:,None]<=max_gap_s)
        diff=np.divide(xyz[1:]-xyz[:-1],dt[:,None,None]).astype(np.float32)
        velocity[1:][vmask[1:]]=diff[vmask[1:]]
    angles=np.zeros((len(p),8),np.float32);amask=np.zeros((len(p),8),bool)
    for i,(a,b,c) in enumerate(ANGLE_TRIPLETS):
        u,v=xyz[:,a]-xyz[:,b],xyz[:,c]-xyz[:,b]
        denominator=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        good=mask[:,[a,b,c]].all(axis=1)&(denominator>1e-8)
        cosine=np.divide(np.sum(u*v,axis=1),denominator,out=np.zeros(len(p),np.float32),where=good)
        angles[good,i]=np.arccos(np.clip(cosine[good],-1,1))/np.pi
        amask[:,i]=good
    result=np.concatenate((xyz.reshape(-1,99),vis,mask,velocity.reshape(-1,99),vmask,angles,amask,normalized[:,None]),axis=1).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Nonfinite batch features')
    return result
