"""Source-specific calibration utilities; no final test or automatic activation."""
import math
import numpy as np
from ai_fitness_coach.features.quality import JOINT_INDEX,normalization_available


def knee_angle_sequence(world, side, *, visibility=0.7, require_world_anchors=True):
    if side not in {'left','right'}:raise ValueError('Invalid knee side')
    points=np.asarray(world,dtype=np.float32)
    if points.ndim!=3 or points.shape[1:]!=(33,4):raise ValueError('Expected (T,33,4) MediaPipe world data')
    names=[side+'_'+name for name in ['shoulder','hip','knee','ankle']]
    ids=[JOINT_INDEX[n] for n in names]
    mask=(np.isfinite(points[:,ids]).all(axis=(1,2))
          &(points[:,ids,3]>=visibility).all(axis=1)&(points[:,ids,3]<=1).all(axis=1))
    hip,knee,ankle=[points[:,JOINT_INDEX[side+'_'+name],:3].astype(np.float64) for name in ['hip','knee','ankle']]
    u,v=hip-knee,ankle-knee
    a,b=np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
    mask &= (a>1e-8)&(b>1e-8)
    if require_world_anchors:mask &= normalization_available(points,visibility)
    values=np.full(len(points),np.nan,np.float64)
    values[mask]=np.degrees(np.arccos(np.clip(np.sum(u[mask]*v[mask],axis=1)/(a[mask]*b[mask]),-1,1)))
    mask &= np.isfinite(values)
    return values,mask


def fit_squat_candidates(training_rep_ranges):
    """Use train repetition-view ranges, including source-correct and incorrect.

    Return review candidates only. These are counting phase thresholds, not
    ideal squat-depth or learned form decisions.
    """
    if len(training_rep_ranges)<10:raise ValueError('Insufficient observable training repetitions')
    baseline=float(np.median([r['p90'] for r in training_rep_ranges]))
    targets=np.array([r['p10'] for r in training_rep_ranges])
    candidates=[]
    for q in (.5,.75,.9,.97):
        shallow=float(np.quantile(targets,q));span=baseline-shallow
        if not math.isfinite(span) or span<3:continue
        for hold in (.08,.12):
            candidates.append(dict(id=f'q{q:.2f}_hold{hold:.2f}',
                                   baseline_threshold=baseline-.12*span,
                                   target_threshold=shallow+.12*span,direction=-1,
                                   phase_hold_s=hold,min_cycle_s=.6,max_cycle_s=12,
                                   train_target_quantile=q))
    if not candidates:raise ValueError('Training ranges do not separate baseline and movement')
    return candidates


def match_events_to_repetitions(events, references, fps=30, tolerance_s=.5):
    """One-to-one chronological interval matching, independent of form prediction.

    Matches require observed event midpoints in the annotated interval and a
    completion near the interval. Unmatched events remain false positives.
    """
    if fps<=0 or tolerance_s<0:raise ValueError('Invalid matching time parameters')
    matched=set();pairs=[];false_positive=[]
    for event in events:
        midpoint=(event.started_s+event.completed_s)/2
        eligible=[]
        for i,ref in enumerate(references):
            if i in matched:continue
            start,end=int(ref['first_frame'])/fps,int(ref['last_frame'])/fps
            if start-tolerance_s<=midpoint<=end+tolerance_s and start<=event.completed_s<=end+tolerance_s:
                eligible.append((abs(event.completed_s-end),i))
        if not eligible:false_positive.append(event.id);continue
        _,index=min(eligible);matched.add(index)
        pairs.append((event.id,index))
    return dict(pairs=pairs,tp=len(pairs),fp=len(false_positive),fn=len(references)-len(matched))


def fit_relaxed_squat_candidates(train_quantiles, settings):
    """Independent train baseline/target quantiles, with a minimum signal band.

    Review candidates only: no runtime activation, form judgement or test access.
    Quantiles must have been calculated from training recordings exclusively.
    """
    inset=settings['hysteresis_inset_fraction']
    if not math.isfinite(inset) or not 0<inset<.5:raise ValueError('Invalid hysteresis inset')
    minimum=settings['minimum_train_span_deg']
    if not math.isfinite(minimum) or minimum<=0:raise ValueError('Invalid minimum span')
    candidates=[]
    for bq in settings['baseline_quantiles']:
        for tq in settings['target_quantiles']:
            if not 0<=bq<=1 or not 0<=tq<=1:raise ValueError('Invalid train quantile')
            baseline=float(train_quantiles['p90'][str(bq)])
            target=float(train_quantiles['p10'][str(tq)])
            if not math.isfinite(baseline) or not math.isfinite(target):raise ValueError('Non-finite training range')
            span=baseline-target
            if span<minimum:continue
            candidate=dict(id=f'baseline{bq:.2f}_target{tq:.2f}',
                           baseline_threshold=baseline-inset*span,target_threshold=target+inset*span,
                           direction=-1,phase_hold_s=settings['phase_hold_s'],
                           min_cycle_s=settings['min_cycle_s'],max_cycle_s=settings['max_cycle_s'],
                           train_baseline_quantile=bq,train_target_quantile=tq)
            # Keep the same timing/order validation as the deployed engine.
            from ai_fitness_coach.analysis.repetitions import CycleSettings
            CycleSettings(**{k:candidate[k] for k in ['baseline_threshold','target_threshold','direction',
                                                    'phase_hold_s','min_cycle_s','max_cycle_s']})
            candidates.append(candidate)
    if not candidates:raise ValueError('No sufficiently separated training thresholds')
    return candidates
