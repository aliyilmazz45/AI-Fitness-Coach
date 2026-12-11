"""Conservative form abstention and causal persistence, separate from counting."""
import math
import numpy as np


def select_abstention_policy(truth, probabilities, settings):
    """Fit only on grouped TRAIN out-of-fold probabilities, supplied by caller."""
    y=np.asarray(truth);p=np.asarray(probabilities,float)
    if y.shape!=p.shape or y.ndim!=1 or not np.isin(y,[0,1]).all():
        raise ValueError('Expected binary video labels and OOF probabilities')
    valid=np.isfinite(p)
    if ((p[valid]<0)|(p[valid]>1)).any():raise ValueError('Invalid probabilities')
    minimum=settings['minimum_decisions_per_label']
    high=None;low=None
    for threshold in settings['correct_threshold_candidates']:
        accepted=valid&(p>=threshold);n=int(accepted.sum())
        precision=float((y[accepted]==0).mean()) if n else 0.
        false_correct=int((accepted&(y==1)).sum())/max(1,int((y==1).sum()))
        if (n>=minimum and precision>=settings['minimum_correct_precision']
                and false_correct<=settings['maximum_false_correct_rate']):
            high=float(threshold);break
    for threshold in settings['incorrect_threshold_candidates']:
        if high is not None and threshold>=high:continue
        accepted=valid&(p<=threshold);n=int(accepted.sum())
        precision=float((y[accepted]==1).mean()) if n else 0.
        if n>=minimum and precision>=settings['minimum_incorrect_precision']:
            low=float(threshold);break
    return dict(correct_min=high,incorrect_max=low,calibration_unit='train_group_out_of_fold_video',
                runtime_activation_allowed=False)


def tolerance_decisions(probabilities, policy):
    p=np.asarray(probabilities,float)
    if p.ndim!=1:raise ValueError('Expected probability vector')
    valid=np.isfinite(p)
    if ((p[valid]<0)|(p[valid]>1)).any():raise ValueError('Invalid probability')
    high,low=policy['correct_min'],policy['incorrect_max']
    if ((high is not None and (not math.isfinite(high) or not .5<high<=1))
            or (low is not None and (not math.isfinite(low) or not 0<=low<.5))):
        raise ValueError('Correct/incorrect thresholds must leave an uncertainty band')
    result=np.full(len(p),2,int)
    if high is not None:result[valid&(p>=high)]=0
    if low is not None:result[valid&(p<=low)]=1
    return result


class SustainedFormDecision:
    """Generic software primitive; requires separately validated frame evidence.

    Source-video form classifiers must not be passed off as frame classifiers.
    """
    def __init__(self,correct_hold_s=.5,incorrect_hold_s=.3,max_gap_s=.2):
        if not all(math.isfinite(v) and v>0 for v in [correct_hold_s,incorrect_hold_s,max_gap_s]):
            raise ValueError('Positive finite persistence times required')
        self.holds={0:correct_hold_s,1:incorrect_hold_s};self.max_gap=max_gap_s
        self.last=None;self.candidate=None;self.since=None

    def update(self,label,now_s,*,measurement_allowed=True):
        if label not in {0,1,2}:raise ValueError('Expected correct/incorrect/unknown')
        if not math.isfinite(now_s) or self.last is not None and now_s<=self.last:
            raise ValueError('Observation time must increase')
        gap=self.last is not None and now_s-self.last>self.max_gap
        self.last=now_s
        if gap or not measurement_allowed or label==2:
            self.candidate=None;self.since=None;return 2
        if label!=self.candidate:self.candidate=label;self.since=now_s
        return label if now_s-self.since>=self.holds[label] else 2
