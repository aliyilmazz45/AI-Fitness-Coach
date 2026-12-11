"""Observable side-view posture geometry and causal time accounting.

Source-calibrated geometry is an experimental classification aid, not a medical
assessment. Unobserved/ambiguous anatomy never becomes a posture verdict.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import hashlib
import logging
import numpy as np

LABELS=('suitable','forward_lean','backward_lean')


@dataclass(frozen=True)
class PostureGeometry:
    valid: bool
    reason: str
    side: str | None = None
    torso_lean_deg: float | None = None
    head_lean_deg: float | None = None

    @property
    def vector(self):
        return np.array([self.torso_lean_deg,self.head_lean_deg],dtype=float) if self.valid else None


def posture_geometry(points, image_size, *, visibility=.7):
    if not math.isfinite(visibility) or not 0<visibility<=1:raise ValueError('Invalid visibility')
    if len(image_size)!=2 or not all(math.isfinite(x) and x>0 for x in image_size):
        raise ValueError('Expected positive image width and height')
    if points is None:return PostureGeometry(False,'no_person')
    p=np.asarray(points,dtype=float)
    if p.shape!=(33,4):raise ValueError('Expected normalized image Pose33')
    good=(np.isfinite(p).all(axis=1)&(p[:,3]>=visibility)&(p[:,3]<=1)
          &(p[:,:2]>=.015).all(axis=1)&(p[:,:2]<=.985).all(axis=1))
    # Image x/y have different units on non-square frames. Correct the aspect
    # ratio before any angle computation. Depth is not mixed with image pixels.
    xy=p[:,:2]*np.asarray(image_size,dtype=float)
    candidates=[]
    for side,ear,shoulder,hip in [('left',7,11,23),('right',8,12,24)]:
        if not good[[0,ear,shoulder,hip]].all():continue
        torso=xy[shoulder]-xy[hip];head=xy[ear]-xy[shoulder]
        length=np.linalg.norm(torso)
        if length<.04*min(image_size) or -torso[1]<.3*length:continue
        if good[[11,12]].all() and abs(xy[11,0]-xy[12,0])>.65*length:continue
        # Need a clear face direction; a frontal face must not flip the sign of
        # forward/backward lean arbitrarily. Side choice uses pose confidence.
        facing_dx=xy[0,0]-xy[ear,0]
        if abs(facing_dx)<.04*length or np.linalg.norm(head)<.05*length:continue
        facing=1 if facing_dx>0 else -1
        torso_angle=math.degrees(math.atan2(facing*torso[0],-torso[1]))
        head_angle=math.degrees(math.atan2(facing*head[0],-head[1]))
        if not -80<torso_angle<80 or not -100<head_angle<100:continue
        candidates.append((float(p[[0,ear,shoulder,hip],3].min()),
                           PostureGeometry(True,'observable',side,torso_angle,head_angle)))
    return max(candidates,key=lambda r:r[0])[1] if candidates else PostureGeometry(False,'head_torso_or_view_unmeasurable')


class PostureClassifier:
    """Small train-calibrated nearest-centroid model over two geometry angles."""
    def __init__(self,artifact):
        if artifact['schema']!='posture_geometry_centroids_v1' or tuple(artifact['labels'])!=LABELS:
            raise ValueError('Unsupported posture geometry artifact')
        self.artifact=artifact
        self.centroids=np.asarray(artifact['centroids'],float)
        self.scale=np.asarray(artifact['scale'],float)
        self.radii=np.asarray(artifact['radii'],float)
        self.margin=float(artifact['minimum_margin'])
        if (self.centroids.shape!=(3,2) or self.scale.shape!=(2,) or self.radii.shape!=(3,)
                or not np.isfinite(self.centroids).all() or not np.isfinite(self.scale).all()
                or not np.isfinite(self.radii).all() or (self.scale<=0).any() or (self.radii<=0).any()
                or not math.isfinite(self.margin) or not 0<=self.margin<1):
            raise ValueError('Invalid posture classifier parameters')

    def predict(self,geometry):
        if not geometry.valid:return 'unknown',0.
        distances=np.linalg.norm((geometry.vector-self.centroids)/self.scale,axis=1)
        order=np.argsort(distances);best,second=order[:2]
        confidence=float((distances[second]-distances[best])/max(distances[second],1e-8))
        if distances[best]>self.radii[best] or confidence<self.margin:return 'unknown',confidence
        return LABELS[best],confidence


def load_posture_classifier(root,pose_model_path=None):
    config=json.loads((Path(root)/'configs/posture.json').read_text(encoding='utf-8'))
    if not config.get('geometry_rules_calibrated') or not config.get('trained_classifier_available'):return None
    path=Path(root)/'models/posture_geometry.json'
    if not path.is_file():return None
    artifact=json.loads(path.read_text(encoding='utf-8'))
    # A failed calibration may exist as evidence; it cannot become a live rule.
    if artifact.get('source_validation_passed') is not True:return None
    expected=artifact.get('provenance_sha256',{}).get('src/ai_fitness_coach/analysis/posture.py')
    if expected!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        logging.warning('Posture geometry artifact needs recalibration after code change')
        return None
    pose_path=Path(pose_model_path) if pose_model_path is not None else Path(root)/'models/pose_landmarker_full.task'
    if (not pose_path.is_file() or artifact.get('pose_spec',{}).get('model_sha256')!=hashlib.sha256(pose_path.read_bytes()).hexdigest()):
        logging.warning('Posture geometry artifact does not match the active pose model')
        return None
    return PostureClassifier(artifact)


class PostureMonitor:
    def __init__(self,classifier=None,*,stable_s=.8,max_gap_s=.5,alert_after_s=5.,cooldown_s=15.,ema_tau_s=.25):
        if (not all(math.isfinite(x) for x in [stable_s,max_gap_s,alert_after_s,cooldown_s,ema_tau_s])
                or stable_s<0 or min(max_gap_s,alert_after_s,cooldown_s,ema_tau_s)<=0):raise ValueError('Invalid posture timing')
        self.classifier=classifier;self.stable_s=stable_s;self.max_gap_s=max_gap_s
        self.alert_after_s=alert_after_s;self.cooldown_s=cooldown_s
        self.last_time=None;self.last_side=None;self.candidate=None;self.since=None
        self.state='unmeasurable';self.bad_since=None;self.last_alert=None
        self.durations={k:0. for k in ['suitable','unsuitable','unmeasurable','paused']}
        self.last_geometry=PostureGeometry(False,'waiting')
        self.alert_count=0
        self.ema_tau_s=ema_tau_s;self.filtered=None;self.last_center=None

    def _bucket(self,state):
        return 'unsuitable' if state in {'forward_lean','backward_lean'} else state

    def update(self,points,now_s,image_size,*,paused=False):
        if not math.isfinite(now_s) or (self.last_time is not None and now_s<=self.last_time):
            raise ValueError('Posture time must strictly increase')
        gap=False;dt=None
        if self.last_time is not None:
            dt=now_s-self.last_time;gap=dt>self.max_gap_s
            # We cannot assign an unseen long interval to the last good frame.
            self.durations['paused' if self.state=='paused' else 'unmeasurable' if gap else self._bucket(self.state)]+=dt
        self.last_time=now_s
        geometry=posture_geometry(points,image_size)
        self.last_geometry=geometry
        changed_side=self.last_side is not None and geometry.side is not None and geometry.side!=self.last_side
        self.last_side=geometry.side
        center=None
        if geometry.valid:
            side_ids=[11,23] if geometry.side=='left' else [12,24]
            center=np.asarray(points)[side_ids,:2].mean(axis=0)
        jump=center is not None and self.last_center is not None and np.linalg.norm(center-self.last_center)>.3
        self.last_center=center
        invalid=paused or gap or changed_side or jump or not geometry.valid
        if invalid:self.filtered=None
        elif self.filtered is None:self.filtered=geometry.vector
        else:
            alpha=1-math.exp(-dt/self.ema_tau_s) if dt is not None else 1.
            self.filtered=self.filtered+alpha*(geometry.vector-self.filtered)
        filtered_geometry=(PostureGeometry(True,'causal_ema',geometry.side,*self.filtered)
                           if self.filtered is not None else PostureGeometry(False,'filter_reset'))
        label,confidence=self.classifier.predict(filtered_geometry) if self.classifier else ('unknown',0.)
        if invalid or label=='unknown':
            self.state='paused' if paused else 'unmeasurable'
            self.candidate=None;self.since=None;self.bad_since=None
        else:
            if self.candidate!=label:self.candidate=label;self.since=now_s
            if now_s-self.since>=self.stable_s:self.state=label
            else:self.state='unmeasurable'
            if self.state in {'forward_lean','backward_lean'}:
                if self.bad_since is None:self.bad_since=now_s
            else:self.bad_since=None
        alert=(self.bad_since is not None and now_s-self.bad_since>=self.alert_after_s
               and (self.last_alert is None or now_s-self.last_alert>=self.cooldown_s))
        if alert:self.last_alert=now_s;self.alert_count+=1
        return self.snapshot(alert=alert,confidence=confidence)

    def snapshot(self,*,alert=False,confidence=0.):
        g=self.last_geometry
        return dict(state=self.state,durations=dict(self.durations),alert=alert,alert_count=self.alert_count,
                    warning_active=bool(self.bad_since is not None and self.last_time-self.bad_since>=self.alert_after_s),
                    geometry=dict(valid=g.valid,reason=g.reason,side=g.side,
                                  torso_lean_deg=g.torso_lean_deg,head_lean_deg=g.head_lean_deg),
                    confidence=confidence,classifier_available=self.classifier is not None,
                    experimental=True,medical_assessment=False)
