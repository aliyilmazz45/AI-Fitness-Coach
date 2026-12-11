"""Bounded count-only research proposals; no form or runtime activation."""
import math
import numpy as np

from ai_fitness_coach.features.quality import JOINT_INDEX
from ai_fitness_coach.analysis.repetitions import CycleSettings

ARM_JOINTS=('right_shoulder','right_elbow','right_wrist','right_hip','left_hip')


def joint_loss_summary(world, visibility):
    """Per-joint losses overlap; never interpret their sum as unique frames."""
    if not math.isfinite(visibility) or not 0<visibility<=1:raise ValueError('Invalid visibility')
    p=np.asarray(world)
    if p.ndim!=3 or p.shape[1:]!=(33,4):raise ValueError('Expected world Pose33')
    valid={};bands={}
    for name in ARM_JOINTS:
        q=p[:,JOINT_INDEX[name]]
        valid[name]=np.isfinite(q).all(axis=1)&(q[:,3]>=visibility)&(q[:,3]<=1)
        finite=np.isfinite(q).all(axis=1)&(q[:,3]>=0)&(q[:,3]<=1)
        bands[name]={
            'invalid':int((~finite).sum()),
            'below_0_50':int((finite&(q[:,3]<.5)).sum()),
            'from_0_50_to_0_65':int((finite&(q[:,3]>=.5)&(q[:,3]<.65)).sum()),
            'from_0_65_to_0_70':int((finite&(q[:,3]>=.65)&(q[:,3]<.7)).sum()),
            'at_least_0_70':int((finite&(q[:,3]>=.7)).sum())}
    others=np.logical_and.reduce([v for k,v in valid.items() if k!='right_wrist'])
    return dict(frames=len(p),missing_by_joint={k:int((~v).sum()) for k,v in valid.items()},
                visibility_bands_by_joint=bands,
                wrist_only_missing_frames=int((others&~valid['right_wrist']).sum()),
                all_chain_visible_frames=int(np.logical_and.reduce(list(valid.values())).sum()))


def phase_variants(baseline, review):
    """Freeze a small, explicit candidate family before validation is opened."""
    fraction=review['phase_margin_fraction_per_end'];cap=review['phase_margin_max_deg']
    hold=review['shorter_dwell_s']
    if not all(math.isfinite(x) for x in (fraction,cap,hold)):raise ValueError('Nonfinite margin')
    if not 0<fraction<=.05 or not 0<cap<=2 or not 0<hold<=baseline['phase_hold_s']:
        raise ValueError('Unbounded research tolerance')
    if baseline['direction']!=1:raise ValueError('Expected increasing upper-arm signal')
    gap=baseline['target_threshold']-baseline['baseline_threshold']
    if gap<=0:raise ValueError('Invalid phase order')
    delta=min(cap,gap*fraction)
    variants=[dict(baseline,variant='unchanged'),
              dict(baseline,variant='small_phase_margin',
                   baseline_threshold=baseline['baseline_threshold']+delta,
                   target_threshold=baseline['target_threshold']-delta),
              dict(baseline,variant='shorter_dwell',phase_hold_s=hold)]
    for c in variants:
        CycleSettings(**{k:c[k] for k in ['baseline_threshold','target_threshold','direction',
                                        'phase_hold_s','min_cycle_s','max_cycle_s']})
    return variants


def improves_count_baseline(baseline, candidate):
    return (candidate['event_f1']>baseline['event_f1']
            and candidate['fp']<=baseline['fp']
            and candidate['count_mae']<=baseline['count_mae'])
