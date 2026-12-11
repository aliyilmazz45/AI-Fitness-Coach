"""Rigid-transform invariant local geometry and masked temporal differences."""
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX as J

ANGLE_TRIPLETS=[
    ('left_shoulder','left_elbow','left_wrist'),('right_shoulder','right_elbow','right_wrist'),
    ('left_hip','left_knee','left_ankle'),('right_hip','right_knee','right_ankle'),
    ('left_elbow','left_shoulder','left_hip'),('right_elbow','right_shoulder','right_hip'),
    ('left_shoulder','left_hip','left_knee'),('right_shoulder','right_hip','right_knee'),
    ('left_shoulder','left_hip','left_ankle'),('right_shoulder','right_hip','right_ankle')]
DISTANCE_PAIRS=[
    ('left_wrist','left_shoulder'),('right_wrist','right_shoulder'),
    ('left_wrist','left_hip'),('right_wrist','right_hip'),
    ('left_ankle','left_hip'),('right_ankle','right_hip'),
    ('left_ankle','right_hip'),('right_ankle','left_hip'),
    ('left_wrist','right_wrist'),('left_ankle','right_ankle'),
    ('left_knee','right_knee'),('left_elbow','right_elbow')]
CHANNELS=22
FEATURE_DIM=88


def encode_invariant_form(features,times):
    x=np.asarray(features);times=np.asarray(times,dtype=float)
    if (x.ndim!=2 or x.shape[1]!=314 or times.shape!=(len(x),) or not np.isfinite(x).all()
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)):
        raise ValueError('Expected finite world314 sequence and increasing timestamps')
    xyz=x[:,:99].reshape(-1,33,3).astype(float);valid=(x[:,132:165]>.5)&(x[:,313:314]>.5)
    values=np.zeros((len(x),CHANNELS));mask=np.zeros_like(values,dtype=bool)
    for k,names in enumerate(ANGLE_TRIPLETS):
        a,b,c=[J[n] for n in names];u=xyz[:,a]-xyz[:,b];v=xyz[:,c]-xyz[:,b]
        denominator=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        good=valid[:,[a,b,c]].all(1)&(denominator>1e-8)
        values[good,k]=np.arccos(np.clip((u[good]*v[good]).sum(1)/denominator[good],-1,1))/np.pi;mask[:,k]=good
    lengths=[];length_masks=[]
    for side in ['left','right']:
        a,b=J[side+'_shoulder'],J[side+'_hip'];lengths.append(np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1));length_masks.append(valid[:,a]&valid[:,b])
    denom=np.asarray(length_masks).sum(0);scale=np.divide((np.asarray(lengths)*np.asarray(length_masks)).sum(0),denom,out=np.zeros(len(x)),where=denom>0)
    for k,names in enumerate(DISTANCE_PAIRS,len(ANGLE_TRIPLETS)):
        a,b=[J[n] for n in names];good=valid[:,[a,b]].all(1)&(scale>1e-8)
        values[good,k]=np.linalg.norm(xyz[good,a]-xyz[good,b],axis=1)/scale[good];mask[:,k]=good
    velocity=np.zeros_like(values);velocity_mask=np.zeros_like(mask)
    if len(x)>1:
        dt=np.diff(times);velocity_mask[1:]=mask[1:]&mask[:-1]&(dt[:,None]<=.2)
        delta=(values[1:]-values[:-1])/dt[:,None]
        velocity[1:]=np.where(velocity_mask[1:],delta,0.)
    return np.concatenate([values,velocity,mask,velocity_mask],axis=1).astype(np.float32)


def reset_window_derivative(window):
    x=np.asarray(window,dtype=np.float32).copy()
    if x.ndim!=2 or x.shape[1]!=FEATURE_DIM or not len(x):raise ValueError('Expected nonempty invariant window')
    x[0,CHANNELS:2*CHANNELS]=0;x[0,3*CHANNELS:4*CHANNELS]=0
    return x


class InvariantFormScaler:
    """Mask-aware fold-train statistics; masks and missing zeros remain explicit."""
    def __init__(self,clip=8.):
        if not np.isfinite(clip) or clip<=0:raise ValueError('Invalid scaling clip')
        self.clip=clip;self.count=np.zeros(44,np.int64);self.total=np.zeros(44);self.squares=np.zeros(44);self.mean=None;self.std=None

    def fit_recording(self,x,*,partition):
        x=np.asarray(x)
        if partition!='train' or self.mean is not None:raise ValueError('Fit only unfrozen fold TRAIN records')
        if x.ndim!=2 or x.shape[1]!=88 or not np.isfinite(x).all():raise ValueError('Invalid invariant features')
        mask=x[:,44:88]>.5;values=np.where(mask,x[:,:44],0).astype(float)
        self.count+=mask.sum(0);self.total+=values.sum(0);self.squares+=(values**2).sum(0)

    def freeze(self):
        self.mean=np.divide(self.total,self.count,out=np.zeros(44),where=self.count>0)
        variance=np.divide(self.squares,self.count,out=np.zeros(44),where=self.count>0)-self.mean**2
        self.std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-4);return self

    def transform(self,x):
        x=np.asarray(x,dtype=np.float32)
        if self.mean is None or x.shape[-1]!=88 or not np.isfinite(x).all():raise ValueError('Invalid/unfitted invariant transform')
        result=x.copy();mask=x[...,44:88]>.5
        result[...,:44]=np.where(mask,np.clip((x[...,:44]-self.mean)/self.std,-self.clip,self.clip),0)
        return result

    def to_dict(self):
        if self.mean is None:raise ValueError('Unfrozen scaler')
        return dict(schema='invariant_form_scaler_v1',mean=self.mean.tolist(),std=self.std.tolist(),counts=self.count.tolist(),clip=self.clip,fit_partition='train')

    @classmethod
    def from_dict(cls,data):
        if data.get('schema')!='invariant_form_scaler_v1' or data.get('fit_partition')!='train':raise ValueError('Invalid invariant scaler')
        result=cls(data['clip']);result.mean=np.asarray(data['mean'],float);result.std=np.asarray(data['std'],float);result.count=np.asarray(data['counts'],np.int64)
        if any(v.shape!=(44,) for v in [result.mean,result.std,result.count]) or not np.isfinite(result.mean).all() or not np.isfinite(result.std).all() or (result.std<=0).any() or (result.count<0).any():raise ValueError('Invalid scaler parameters')
        return result
