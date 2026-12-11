"""REHAB26-only squat count calibration; train fit, validation selection, test closed."""
from collections import Counter
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.analysis.calibration import knee_angle_sequence,fit_squat_candidates,match_events_to_repetitions
from ai_fitness_coach.analysis.repetitions import CycleSettings,CycleCounter
from ai_fitness_coach.analysis.side_selection import StableSideSelector
from ai_fitness_coach.data.pose_cache import sha256


def read(path):
    with (ROOT/path).open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))


def replay(sequence,candidate):
    keys=['baseline_threshold','target_threshold','direction','phase_hold_s','min_cycle_s','max_cycle_s']
    engine=CycleCounter(CycleSettings(**{k:candidate[k] for k in keys}),event_prefix='calibration')
    selector=StableSideSelector(mode='tracking')
    transitions=0
    for i in range(sequence['frames']):
        now=i/30
        qualities={s:float(sequence[s][1][i]) for s in ['left','right']}
        side=selector.update_tracking(qualities,now,cycle_active=engine.phase in {'outbound','returning'})
        transitions+=side.reason=='acquired_rearm_required'
        value=sequence[side.side][0][i] if side.side else None
        engine.update(value,now,measurement_allowed=side.side is not None,reset_measurements=side.reset_measurements)
    matched=match_events_to_repetitions(engine.repetitions,sequence['references'])
    by_form={label:dict(reference=sum(r['form_label']==label for r in sequence['references']),matched=0)
             for label in ['correct','incorrect']}
    for _,index in matched['pairs']:by_form[sequence['references'][index]['form_label']]['matched']+=1
    return dict(source_path=sequence['row']['local_path'],subject_id=sequence['row']['subject_id'],
                recording_group=sequence['row']['capture_group_id'],source_sha256=sequence['sha256'],
                reference=len(sequence['references']),predicted=len(engine.repetitions),
                tp=matched['tp'],fp=matched['fp'],fn=matched['fn'],by_source_form=by_form,
                counter_summary=engine.summary(),tracking_acquisitions=transitions)


def aggregate(records):
    tp,fp,fn=[sum(r[k] for r in records) for k in ['tp','fp','fn']]
    errors=np.array([r['predicted']-r['reference'] for r in records],dtype=float)
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    by_form={}
    for label in ['correct','incorrect']:
        reference=sum(r['by_source_form'][label]['reference'] for r in records)
        matched=sum(r['by_source_form'][label]['matched'] for r in records)
        by_form[label]=dict(reference_rep_views=reference,matched_rep_views=matched,
                            recall=matched/reference if reference else None)
    return dict(recording_views=len(records),reference_rep_views=sum(r['reference'] for r in records),
                predicted=sum(r['predicted'] for r in records),tp=tp,fp=fp,fn=fn,
                event_precision=precision,event_recall=recall,event_f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                count_mae=float(np.abs(errors).mean()),count_rmse=float(np.sqrt((errors**2).mean())),by_source_form=by_form)


def run():
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    roles={r['local_path']:r['proposed_partition'] for r in proposals if r['source_id']=='rehab26' and r['class_id']=='E01'}
    arrays=[r for r in read('results/g4_data_audit/pose_array_manifest.csv') if r['exercise_id']=='E01' and r['coordinate_space']=='world_xyz']
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    subject_roles={}
    for row in arrays:subject_roles.setdefault(row['subject_id'],set()).add(roles[row['local_path']])
    if any(len(v)!=1 for v in subject_roles.values()):raise ValueError('Subject crosses calibration splits')
    if Counter(next(iter(v)) for v in subject_roles.values())!=Counter(train=3,validation=1,test=1):
        raise ValueError('Expected 3/1/1 source-subject calibration proposal')
    loaded={'train':[],'validation':[]};training_ranges=[];excluded=Counter()
    for row in arrays:
        role=roles[row['local_path']]
        if role=='test':continue  # Never open or calculate test skeleton values.
        world=np.load(ROOT/row['local_path'],mmap_mode='r',allow_pickle=False)
        if len(world)!=int(row['frames']):raise ValueError('Source shape differs from audit')
        references=[r for r in refs if r['local_path']==row['local_path'] and r['interval_check']=='in_bounds']
        sequence=dict(row=row,frames=len(world),sha256=sha256(ROOT/row['local_path']),references=references,
                      left=knee_angle_sequence(world,'left'),right=knee_angle_sequence(world,'right'))
        loaded[role].append(sequence)
        if role=='train':
            for ref in references:
                start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
                if not 0<=start<stop<=len(world):raise ValueError('Invalid annotated range')
                # Both side ranges are train-only statistics, not online side inference.
                candidates=[]
                for side in ['left','right']:
                    values,mask=sequence[side];part=values[start:stop][mask[start:stop]]
                    if len(part)<6 or len(part)/(stop-start)<.8:continue
                    p10,p90=np.quantile(part,[.1,.9])
                    if p90-p10<3:continue
                    candidates.append(dict(p10=float(p10),p90=float(p90),side=side,valid_frames=len(part)))
                if not candidates:excluded['low_coverage_or_flat']+=1;continue
                sample=max(candidates,key=lambda c:c['valid_frames'])
                sample.update(form_label=ref['form_label'],physical_rep_id=ref['physical_rep_id'],subject_id=row['subject_id'])
                training_ranges.append(sample)
        print('Loaded',role,row['camera_view'],len(world),flush=True)
    if set(r['form_label'] for r in training_ranges)!={'correct','incorrect'}:
        raise ValueError('Training calibration must include source-correct and incorrect repetitions')
    candidates=fit_squat_candidates(training_ranges)
    evaluations=[]
    for candidate in candidates:
        records=[replay(s,candidate) for s in loaded['validation']]
        result=dict(candidate=candidate,validation=aggregate(records),validation_records=records)
        evaluations.append(result)
        print(candidate['id'],json.dumps(result['validation']),flush=True)
    best=max(evaluations,key=lambda r:(r['validation']['event_f1'],-r['validation']['count_mae']))
    train_records=[replay(s,best['candidate']) for s in loaded['train']]
    report=dict(status='source_validation_review_candidate_not_live',exercise_id='E01',source='rehab26_only',
                selected_candidate=best['candidate'],selected_by='validation_event_f1_then_count_mae',
                train=aggregate(train_records),validation=best['validation'],validation_records=best['validation_records'],
                candidate_comparison=evaluations,train_records=train_records,
                train_source_form_range_counts=dict(Counter(r['form_label'] for r in training_ranges)),
                train_excluded_ranges=dict(excluded),test_sources_opened=0,test_evaluation_performed=False,
                subject_roles={k:next(iter(v)) for k,v in subject_roles.items()},
                matching_tolerance_s=.5,rep_frame_indexing='REHAB26 documented 0-based inclusive',
                selector='causal observed chain hold 0.2s, reset/rearm on side loss/change',
                frame_bounds_checked=False,form_predictions='all_unknown',live_counter_enabled=False,
                limitations=['Validation uses one source participant and three correlated camera streams',
                             'Training ranges use annotated repetitions; validation replays continuous recordings without GT resets',
                             'No GUI ready/countdown warmup or exercise-recognition gate in this counter-only evaluation',
                             'Legacy pose source, live extractor equivalence not established',
                             'No claim about other exercises, final global identity split or clinical angle accuracy'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/squat_calibration';(out/'runs').mkdir(parents=True,exist_ok=True)
    (out/'runs'/(run_id+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'latest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('SELECTED',json.dumps(dict(candidate=best['candidate'],validation=best['validation'])))


if __name__=='__main__':run()
