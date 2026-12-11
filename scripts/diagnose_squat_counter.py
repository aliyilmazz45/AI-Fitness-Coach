"""Train-only failure evidence for the frozen first squat counting candidate.

Reference intervals are used after continuous replay, never to reset the engine.
Evidence flags describe observed conditions, not anatomical error ground truth.
"""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from calibrate_squat_counter import read
import numpy as np
from ai_fitness_coach.analysis.calibration import knee_angle_sequence,match_events_to_repetitions
from ai_fitness_coach.analysis.repetitions import CycleCounter,CycleSettings
from ai_fitness_coach.analysis.side_selection import StableSideSelector
from ai_fitness_coach.data.pose_cache import sha256


def longest_dwell(mask, fps=30):
    """Observed span of consecutive qualifying samples, not sample count/fps."""
    if not np.isfinite(fps) or fps<=0:raise ValueError('Invalid FPS')
    longest=current=0
    for value in mask:
        current=current+1 if value else 0
        longest=max(longest,current)
    return max(0,longest-1)/fps


def interval_evidence(values, candidate, *, fps=30):
    """Heuristic local diagnostics; interval bounds can omit return/dwell frames."""
    values=np.asarray(values,dtype=float)
    valid=np.isfinite(values)
    baseline=valid&(values>=candidate['baseline_threshold'])
    target=valid&(values<=candidate['target_threshold'])
    hold=candidate['phase_hold_s']
    flags=[]
    if not valid.all():flags.append('measurement_missing')
    if longest_dwell(baseline,fps)<hold:flags.append('baseline_dwell_absent_in_interval')
    if longest_dwell(target,fps)<hold:flags.append('target_dwell_absent_in_interval')
    if not flags:flags.append('timing_alignment_or_phase_history_review')
    return dict(flags=flags,valid_fraction=float(valid.mean()) if len(valid) else 0,
                baseline_dwell_s=longest_dwell(baseline,fps),target_dwell_s=longest_dwell(target,fps))


def trace_sequence(sequence,candidate):
    keys=['baseline_threshold','target_threshold','direction','phase_hold_s','min_cycle_s','max_cycle_s']
    engine=CycleCounter(CycleSettings(**{k:candidate[k] for k in keys}),event_prefix='diagnostic')
    selector=StableSideSelector(mode='tracking')
    values=np.full(sequence['frames'],np.nan)
    phases=[];reasons=[]
    for i in range(sequence['frames']):
        side=selector.update_tracking({s:float(sequence[s][1][i]) for s in ['left','right']},i/30,
                                     cycle_active=engine.phase in {'outbound','returning'})
        value=sequence[side.side][0][i] if side.side else None
        if value is not None and not side.reset_measurements:values[i]=value
        engine.update(value,i/30,measurement_allowed=side.side is not None,reset_measurements=side.reset_measurements)
        phases.append(engine.phase);reasons.append(side.reason)
    matched=match_events_to_repetitions(engine.repetitions,sequence['references'])
    indices={i for _,i in matched['pairs']}
    missed=[]
    for index,ref in enumerate(sequence['references']):
        if index in indices:continue
        start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
        evidence=interval_evidence(values[start:stop],candidate)
        evidence.update(physical_rep_id=ref['physical_rep_id'],source_form=ref['form_label'],
                        first_frame=start,last_frame=stop-1,
                        phase_frames=dict(Counter(phases[start:stop])),
                        side_reasons=dict(Counter(reasons[start:stop])),
                        overlapping_partial_reasons=dict(Counter(p.reason for p in engine.partials
                            if p.started_s<stop/30 and p.stopped_s>=start/30)))
        missed.append(evidence)
    return dict(source_path=sequence['row']['local_path'],source_sha256=sequence['sha256'],
                tp=matched['tp'],fp=matched['fp'],fn=matched['fn'],missed=missed,
                partial_reasons=dict(Counter(p.reason for p in engine.partials)))


def run():
    original=ROOT/'results/squat_calibration/latest.json'
    prior=json.loads(original.read_text(encoding='utf-8'))
    roles={r['local_path']:r['proposed_partition'] for r in read('results/g6_group_review/source_local_proposals.csv')
           if r['source_id']=='rehab26' and r['class_id']=='E01'}
    arrays=[r for r in read('results/g4_data_audit/pose_array_manifest.csv')
            if r['exercise_id']=='E01' and r['coordinate_space']=='world_xyz' and roles[r['local_path']]=='train']
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    records=[];ranges=[]
    for row in arrays:
        world=np.load(ROOT/row['local_path'],mmap_mode='r',allow_pickle=False)
        sequence=dict(row=row,frames=len(world),sha256=sha256(ROOT/row['local_path']),
                      references=[r for r in refs if r['local_path']==row['local_path'] and r['interval_check']=='in_bounds'],
                      left=knee_angle_sequence(world,'left'),right=knee_angle_sequence(world,'right'))
        records.append(trace_sequence(sequence,prior['selected_candidate']))
        for ref in sequence['references']:
            start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
            sides=[]
            for side in ['left','right']:
                values,mask=sequence[side];part=values[start:stop][mask[start:stop]]
                if len(part)<6 or len(part)/(stop-start)<.8:continue
                p10,p90=np.quantile(part,[.1,.9])
                if p90-p10>=3:sides.append(dict(p10=float(p10),p90=float(p90),valid_frames=len(part)))
            if sides:ranges.append(max(sides,key=lambda p:p['valid_frames']))
    misses=[r for record in records for r in record['missed']]
    result=dict(scope='train_only_local_evidence_not_verified_root_causes',
                parent_report_sha256=sha256(original),candidate=prior['selected_candidate'],
                records=records,opened_train_arrays=len(records),opened_validation_arrays=0,opened_test_arrays=0,
                missed_total=len(misses),flags=dict(Counter(f for r in misses for f in r['flags'])),
                flags_by_source_form={label:dict(Counter(f for r in misses if r['source_form']==label for f in r['flags']))
                                      for label in ['correct','incorrect']},
                train_range_quantiles={key:{str(q):float(np.quantile([r[key] for r in ranges],q))
                                           for q in [.1,.25,.5,.75,.9]} for key in ['p10','p90']},
                limitations=['Flags overlap; local interval may omit baseline before or after annotation',
                             'References are diagnostic only; no per-repetition reset',
                             'Counter-only legacy world data; not live validation'])
    out=ROOT/'results/squat_diagnostics';out.mkdir(parents=True,exist_ok=True)
    (out/'train.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))


if __name__=='__main__':run()
