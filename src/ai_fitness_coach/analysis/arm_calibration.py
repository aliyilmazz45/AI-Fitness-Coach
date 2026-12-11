"""Vectorized source-only arm calibration, matching the live raw geometry.

No pixel/sensor coordinate conversion, anatomical guarantees or live activation.
"""
import math
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.analysis.repetitions import CycleSettings


def arm_angle_sequence(world, exercise_id, *, coordinate_space, visibility=.7, signal_kind='signed_plane', joint_policy='full_chain'):
    if coordinate_space!='world_xyz':raise ValueError('Only estimated world_xyz is supported')
    if exercise_id not in {'E10','E13'}:raise ValueError('Unsupported arm exercise')
    if signal_kind not in {'signed_plane','elevation'}:raise ValueError('Unsupported arm signal')
    if joint_policy not in {'full_chain','count_without_wrist'}:raise ValueError('Unsupported joint policy')
    if not math.isfinite(visibility) or not 0<visibility<=1:raise ValueError('Invalid visibility')
    p=np.asarray(world,dtype=np.float32)
    if p.ndim!=3 or p.shape[1:]!=(33,4):raise ValueError('Expected (T,33,4) MediaPipe world data')
    names=['right_shoulder','right_elbow','right_wrist','right_hip','left_hip']
    # The wrist is needed for detailed arm form/framing, but neither upper-arm
    # angle uses its coordinates. This opt-in research mask changes count only.
    # Default/live raw geometry and every remaining geometric guard stay intact.
    if joint_policy=='count_without_wrist':names.remove('right_wrist')
    ids=[JOINT_INDEX[n] for n in names]
    valid=np.isfinite(p[:,ids]).all(axis=(1,2))&(p[:,ids,3]>=visibility).all(axis=1)&(p[:,ids,3]<=1).all(axis=1)
    p=p.astype(np.float64)
    def at(name):return p[:,JOINT_INDEX[name],:3]
    up=at('right_shoulder')-at('right_hip')
    lengths=np.linalg.norm(up,axis=1)
    valid &= lengths>1e-8
    up=np.divide(up,lengths[:,None],out=np.zeros_like(up),where=lengths[:,None]>1e-8)
    pelvis=at('right_hip')-at('left_hip')
    right=pelvis-up*np.sum(pelvis*up,axis=1)[:,None]
    lengths=np.linalg.norm(right,axis=1)
    valid &= lengths>1e-8
    right=np.divide(right,lengths[:,None],out=np.zeros_like(right),where=lengths[:,None]>1e-8)
    backward=np.cross(right,up)
    lengths=np.linalg.norm(backward,axis=1)
    valid &= lengths>1e-8
    backward=np.divide(backward,lengths[:,None],out=np.zeros_like(backward),where=lengths[:,None]>1e-8)
    arm=at('right_elbow')-at('right_shoulder')
    lengths=np.linalg.norm(arm,axis=1)
    valid &= lengths>1e-8
    axis,unused=(right,backward) if exercise_id=='E10' else (backward,right)
    x,y=np.sum(arm*axis,axis=1),np.sum(arm*-up,axis=1)
    angle=np.full(len(p),np.nan)
    if signal_kind=='signed_plane':
        valid &= np.hypot(x,y)>1e-8
        angle[valid]=np.degrees(np.arctan2(x[valid],y[valid]))
    else:
        # Direction-agnostic excursion can count a wrong-plane full cycle.
        # Plane identity remains separate form/recognition evidence.
        angle[valid]=np.degrees(np.arccos(np.clip(y[valid]/lengths[valid],-1,1)))
    out_plane=np.full(len(p),np.nan)
    out_plane[valid]=np.abs(np.sum(arm[valid]*unused[valid],axis=1)/lengths[valid])
    valid &= np.isfinite(angle)&np.isfinite(out_plane)
    angle[~valid]=np.nan;out_plane[~valid]=np.nan
    return angle,valid,out_plane


def fit_arm_candidates(training_ranges, settings):
    """Positive signed arm phase, fitted from source-correct and incorrect train.

    No absolute angle or sign reversal to force another motion into the target.
    """
    if len(training_ranges)<settings['minimum_training_ranges']:raise ValueError('Insufficient training ranges')
    low=np.asarray([r['p10'] for r in training_ranges],dtype=float)
    high=np.asarray([r['p90'] for r in training_ranges],dtype=float)
    if not np.isfinite(low).all() or not np.isfinite(high).all() or (high<=low).any():
        raise ValueError('Invalid training ranges')
    inset=settings['hysteresis_inset_fraction']
    if not math.isfinite(inset) or not 0<inset<.5:raise ValueError('Invalid inset')
    minimum=settings['minimum_train_span_deg']
    if not math.isfinite(minimum) or minimum<=0:raise ValueError('Invalid minimum span')
    candidates=[]
    for bq in settings['baseline_quantiles']:
        for tq in settings['target_quantiles']:
            if not 0<=bq<=1 or not 0<=tq<=1:raise ValueError('Invalid train quantile')
            baseline,target=float(np.quantile(low,bq)),float(np.quantile(high,tq))
            span=target-baseline
            if span<minimum:continue
            candidate=dict(id=f'baseline{bq:.2f}_target{tq:.2f}',baseline_threshold=baseline+inset*span,
                           target_threshold=target-inset*span,direction=1,
                           phase_hold_s=settings['phase_hold_s'],min_cycle_s=settings['min_cycle_s'],
                           max_cycle_s=settings['max_cycle_s'],train_baseline_quantile=bq,train_target_quantile=tq)
            CycleSettings(**{k:candidate[k] for k in ['baseline_threshold','target_threshold','direction',
                                                   'phase_hold_s','min_cycle_s','max_cycle_s']})
            candidates.append(candidate)
    if not candidates:raise ValueError('No separated train arm phases')
    return candidates
