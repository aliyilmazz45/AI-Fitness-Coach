"""Train-only continuous feature scaling with explicit missing-value masks."""
import numpy as np
from ai_fitness_coach.features.world import FEATURE_DIM


def continuous_mask(x):
    mask=np.zeros(x.shape,dtype=bool)
    mask[...,:99]=np.repeat(x[...,132:165]>.5,3,axis=-1)
    mask[...,165:264]=np.repeat(x[...,264:297]>.5,3,axis=-1)
    mask[...,297:305]=x[...,305:313]>.5
    return mask


class MaskedStandardizer:
    def __init__(self,*,clip=8.):
        if not np.isfinite(clip) or clip<=0:raise ValueError('Invalid scaling clip')
        self.clip=clip;self.count=np.zeros(FEATURE_DIM,np.int64)
        self.sum=np.zeros(FEATURE_DIM,np.float64);self.squared_sum=np.zeros(FEATURE_DIM,np.float64)
        self.mean=None;self.std=None

    def fit_recording(self,features,*,partition):
        if partition!='train':raise ValueError('Only training observations may fit normalization')
        if self.mean is not None:raise ValueError('Scaler already frozen')
        x=np.asarray(features)
        if x.ndim!=2 or x.shape[1]!=FEATURE_DIM or not np.isfinite(x).all():raise ValueError('Invalid feature matrix')
        # Bounded chunks avoid copying an entire corpus or weighting overlapping
        # windows repeatedly. Each native-resampled source row contributes once.
        for start in range(0,len(x),2048):
            part=x[start:start+2048].astype(np.float64);mask=continuous_mask(part)
            values=np.where(mask,part,0)
            self.count+=mask.sum(axis=0);self.sum+=values.sum(axis=0)
            self.squared_sum+=(values*values).sum(axis=0)

    def freeze(self):
        self.mean=np.divide(self.sum,self.count,out=np.zeros(FEATURE_DIM),where=self.count>0)
        variance=np.divide(self.squared_sum,self.count,out=np.zeros(FEATURE_DIM),where=self.count>0)-self.mean**2
        self.std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-4)
        return self

    def transform(self,features):
        if self.mean is None:raise ValueError('Scaler must be fitted and frozen')
        x=np.asarray(features,dtype=np.float32)
        if x.shape[-1]!=FEATURE_DIM or not np.isfinite(x).all():raise ValueError('Invalid feature values')
        mask=continuous_mask(x)
        result=x.copy()
        result[mask]=np.clip(((x-self.mean)/self.std)[mask],-self.clip,self.clip)
        # Missing positions, speeds and angles remain zero after centering.
        continuous=np.zeros(FEATURE_DIM,bool);continuous[:99]=True;continuous[165:264]=True;continuous[297:305]=True
        result[...,continuous]=np.where(mask[...,continuous],result[...,continuous],0)
        return result

    def to_dict(self):
        if self.mean is None:raise ValueError('Scaler is not frozen')
        return dict(schema='masked_standardizer_v1',clip=self.clip,mean=self.mean.tolist(),std=self.std.tolist(),
                    observed_counts=self.count.tolist(),fit_partition='train')

    @classmethod
    def from_dict(cls,data):
        if data['schema']!='masked_standardizer_v1' or data['fit_partition']!='train':raise ValueError('Unsupported scaler')
        result=cls(clip=data['clip']);result.mean=np.asarray(data['mean'],float);result.std=np.asarray(data['std'],float)
        result.count=np.asarray(data['observed_counts'],np.int64)
        if (result.mean.shape!=(FEATURE_DIM,) or result.std.shape!=(FEATURE_DIM,) or result.count.shape!=(FEATURE_DIM,)
                or not np.isfinite(result.mean).all() or not np.isfinite(result.std).all() or (result.std<=0).any()):
            raise ValueError('Invalid scaler parameters')
        return result
