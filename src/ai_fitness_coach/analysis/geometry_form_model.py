"""Research-only complete-video geometry model, with explicit abstention."""
import numpy as np
from ai_fitness_coach.analysis.form_tolerance import tolerance_decisions


def fit_video_scaler(vectors, *, partition):
    x=np.asarray(vectors,float)
    if partition!='train' or x.ndim!=2 or not len(x) or np.isinf(x).any():
        raise ValueError('Fit geometry normalization on nonempty TRAIN videos only')
    median=np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
    filled=np.where(np.isfinite(x),x,median)
    return dict(median=median.tolist(),mean=filled.mean(0).tolist(),
                std=np.maximum(filled.std(0),1e-4).tolist(),fit_partition='train')


def scale_videos(vectors, scaler):
    x=np.asarray(vectors,float)
    median,mean,std=[np.asarray(scaler[k],float) for k in ['median','mean','std']]
    if (scaler['fit_partition']!='train' or x.ndim!=2 or x.shape[1:]!=median.shape
            or median.shape!=mean.shape or mean.shape!=std.shape or (std<=0).any()
            or not np.isfinite(np.r_[median,mean,std]).all() or np.isinf(x).any()):
        raise ValueError('Invalid video geometry/scaler dimensions or values')
    return np.clip((np.where(np.isfinite(x),x,median)-mean)/std,-8,8)


def correct_probabilities(vectors, model):
    x=scale_videos(vectors,model['scaler']);coef=np.asarray(model['coefficient'],float)
    if coef.shape!=(x.shape[1],) or not np.isfinite(coef).all() or not np.isfinite(model['intercept']):
        raise ValueError('Invalid binary geometry coefficients')
    # sklearn coefficient is the class-1 (incorrect) logit.
    return 1/(1+np.exp(np.clip(x@coef+model['intercept'],-40,40)))


class VideoGeometryFormModel:
    def __init__(self, artifact, *, allow_research=False):
        if not allow_research:raise ValueError('Geometry video model has no live acceptance')
        if (artifact.get('schema')!='geometry_video_form_v1' or artifact.get('runtime_activation_allowed') is not False
                or artifact.get('output_unit')!='complete_source_video' or artifact.get('class_schema_version')!=3
                or artifact.get('source_domain')!='current_rgb_full_world'
                or set(artifact.get('models',{}))!={f'E{i:02d}' for i in range(1,8)}):
            raise ValueError('Unsupported source geometry model contract')
        self.artifact=artifact

    def predict_vectors(self, vectors, observable, exercise_id, *, source_domain):
        if source_domain!=self.artifact['source_domain']:raise ValueError('Unvalidated pose domain')
        if exercise_id not in self.artifact['models']:raise ValueError('Unsupported source exercise')
        model=self.artifact['models'][exercise_id];x=np.asarray(vectors,float);mask=np.asarray(observable,bool)
        if x.ndim!=2 or mask.shape!=(len(x),) or x.shape[1]!=len(model['feature_names']):
            raise ValueError('Invalid complete-video geometry vectors')
        p=correct_probabilities(x,model);p[~mask]=np.nan
        return p,tolerance_decisions(p,model['policy'])
