"""REHAB26 E10/E13 train fit, continuous validation and source-angle diagnostics."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from calibrate_squat_counter import read,aggregate
from ai_fitness_coach.analysis.arm_calibration import arm_angle_sequence,fit_arm_candidates
from ai_fitness_coach.analysis.calibration import match_events_to_repetitions
from ai_fitness_coach.analysis.repetitions import CycleCounter,CycleSettings
from ai_fitness_coach.data.pose_cache import sha256


def replay(sequence,candidate,settings):
    keys=['baseline_threshold','target_threshold','direction','phase_hold_s','min_cycle_s','max_cycle_s']
    engine=CycleCounter(CycleSettings(**{k:candidate[k] for k in keys}),side='right',event_prefix='arm')
    for i,value in enumerate(sequence['values']):
        engine.update(float(value) if sequence['mask'][i] else None,i/settings['fps'])
    return record_result(engine,sequence,settings)


def record_result(engine,sequence,settings):
    refs=sequence['references']
    matched=match_events_to_repetitions(engine.repetitions,refs,fps=settings['fps'],
                                      tolerance_s=settings['matching_tolerance_s'])
    indices={i for _,i in matched['pairs']}
    by_form={label:dict(reference=sum(r['form_label']==label for r in refs),
                        matched=sum(i in indices and r['form_label']==label for i,r in enumerate(refs)))
             for label in ['correct','incorrect']}
    by_angle=defaultdict(lambda:dict(reference=0,matched=0,valid_frames=0,frames=0))
    for i,ref in enumerate(refs):
        bucket=by_angle[ref['relative_camera_angle_deg']]
        start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
        bucket['reference']+=1;bucket['matched']+=i in indices
        bucket['valid_frames']+=int(sequence['mask'][start:stop].sum());bucket['frames']+=stop-start
    return dict(source_path=sequence['row']['local_path'],source_sha256=sequence['sha256'],
                subject_id=sequence['row']['subject_id'],recording_group=sequence['row']['capture_group_id'],
                reference=len(refs),predicted=len(engine.repetitions),tp=matched['tp'],fp=matched['fp'],fn=matched['fn'],
                by_source_form=by_form,by_relative_angle=dict(by_angle),counter_summary=engine.summary(),
                partial_reasons=dict(Counter(p.reason for p in engine.partials)))


def summarize_angles(records):
    bins=defaultdict(lambda:dict(reference=0,matched=0,valid_frames=0,frames=0))
    for record in records:
        for angle,stats in record['by_relative_angle'].items():
            for k,v in stats.items():bins[angle][k]+=v
    return {angle:{**s,'recall':s['matched']/s['reference'],
                   'measurement_coverage':s['valid_frames']/s['frames']}
            for angle,s in sorted(bins.items(),key=lambda p:float(p[0]))}


def load_sources(exercise_id,settings,proposals,arrays,all_refs,signal_kind='signed_plane',partitions=('train','validation'),joint_policy='full_chain'):
    if not partitions or set(partitions)-{'train','validation'}:raise ValueError('Only train/validation coordinates may be loaded')
    roles={r['local_path']:r['proposed_partition'] for r in proposals
           if r['source_id']=='rehab26' and r['class_id']==exercise_id}
    rows=[r for r in arrays if r['source_id']=='rehab26' and r['exercise_id']==exercise_id and r['coordinate_space']=='world_xyz']
    people=defaultdict(set);captures=defaultdict(set)
    for r in rows:
        people[r['subject_id']].add(roles[r['local_path']]);captures[r['capture_group_id']].add(roles[r['local_path']])
    if any(len(v)!=1 for v in list(people.values())+list(captures.values())):raise ValueError('Subject or camera group crosses folds')
    if Counter(next(iter(v)) for v in people.values())!=Counter(train=3,validation=1,test=1):raise ValueError('Expected source-local 3/1/1 subjects')
    loaded={'train':[],'validation':[]};ranges=[];excluded=Counter();range_angles=defaultdict(list)
    for row in rows:
        role=roles[row['local_path']]
        if role not in partitions:continue  # No test skeleton read, even for angle QA.
        world=np.load(ROOT/row['local_path'],mmap_mode='r',allow_pickle=False)
        if world.shape!=(int(row['frames']),33,4):raise ValueError('Unexpected source shape')
        values,mask,out_plane=arm_angle_sequence(world,exercise_id,coordinate_space='world_xyz',visibility=settings['visibility_threshold'],signal_kind=signal_kind,joint_policy=joint_policy)
        refs=[r for r in all_refs if r['source_id']=='rehab26' and r['local_path']==row['local_path'] and r['interval_check']=='in_bounds']
        if not refs:raise ValueError('Missing source intervals')
        for ref in refs:
            if ref['frame_indexing']!='0_based_inclusive':raise ValueError('Unknown interval convention')
            if not 0<=int(ref['first_frame'])<=int(ref['last_frame'])<len(world):raise ValueError('Invalid source interval')
        sequence=dict(row=row,sha256=sha256(ROOT/row['local_path']),values=values,mask=mask,references=refs)
        loaded[role].append(sequence)
        if role=='train':
            for ref in refs:
                start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
                part=values[start:stop][mask[start:stop]]
                if len(part)<settings['minimum_range_frames'] or len(part)/(stop-start)<settings['minimum_range_coverage']:
                    excluded['low_coverage']+=1;continue
                p10,p90=np.quantile(part,[.1,.9])
                if p90-p10<settings['minimum_train_span_deg']:excluded['flat_plane_signal']+=1;continue
                ranges.append(dict(p10=float(p10),p90=float(p90),form_label=ref['form_label']))
                range_angles[ref['relative_camera_angle_deg']].append(float(p90-p10))
    if 'train' in partitions and {r['form_label'] for r in ranges}!={'correct','incorrect'}:raise ValueError('Both form types required in train calibration')
    return loaded,ranges,dict(excluded),{p:next(iter(v)) for p,v in people.items()},range_angles


def run():
    settings_path=ROOT/'configs/arm_calibration.json'
    settings=json.loads(settings_path.read_text(encoding='utf-8'))
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    arrays=read('results/g4_data_audit/pose_array_manifest.csv');refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    results={}
    for exercise_id in settings['exercises']:
        evaluations=[];loaded_by_kind={};train_details={}
        for signal_kind in settings['signal_kinds']:
            loaded,ranges,excluded,people,range_angles=load_sources(exercise_id,settings,proposals,arrays,refs,signal_kind)
            loaded_by_kind[signal_kind]=loaded
            train_details[signal_kind]=dict(excluded_training_ranges=excluded,
                training_ranges_by_source_form=dict(Counter(r['form_label'] for r in ranges)),
                train_range_angles={a:dict(rep_views=len(v),median_span_deg=float(np.median(v))) for a,v in range_angles.items()})
            for candidate in fit_arm_candidates(ranges,settings):
                candidate={**candidate,'signal_kind':signal_kind}
                records=[replay(s,candidate,settings) for s in loaded['validation']]
                evaluations.append(dict(candidate=candidate,validation=aggregate(records),validation_records=records))
        best=max(evaluations,key=lambda r:(r['validation']['event_f1'],-r['validation']['count_mae']))
        kind=best['candidate']['signal_kind'];loaded=loaded_by_kind[kind]
        train_records=[replay(s,best['candidate'],settings) for s in loaded['train']]
        result=dict(status='source_review_candidate_not_live',selected=best,comparisons=evaluations,
                    train=aggregate(train_records),train_records=train_records,
                    validation_by_relative_angle=summarize_angles(best['validation_records']),
                    **train_details[kind],train_details_by_signal=train_details,
                    subject_roles=people,opened_train_arrays=len(loaded['train']),opened_validation_arrays=len(loaded['validation']),
                    opened_test_arrays=0,test_evaluation_performed=False,live_counter_enabled=False,form_predictions='all_unknown')
        results[exercise_id]=result
        print(exercise_id,json.dumps(dict(selected=best['candidate'],validation=best['validation'],angle_bins=result['validation_by_relative_angle'])),flush=True)
    report=dict(schema='arm_counter_calibration_v1',source='rehab26_only',settings=settings,
                settings_sha256=sha256(settings_path),results=results,
                provenance_sha256={p:sha256(ROOT/p) for p in ['results/g6_group_review/source_local_proposals.csv',
                    'results/g4_data_audit/pose_array_manifest.csv','results/g4_data_audit/repetition_view_manifest.csv',
                    'src/ai_fitness_coach/analysis/arm_calibration.py','src/ai_fitness_coach/analysis/repetitions.py',
                    'src/ai_fitness_coach/analysis/calibration.py','scripts/calibrate_arm_counters.py']},
                limitations=['One validation subject with three correlated synchronized cameras per exercise',
                             'Angles are source labels, not a live camera-angle classifier; angle bins report recall and coverage, not FP or MAE',
                             'Train ranges use intervals; validation is continuous with no GT or angle resets',
                             'Signed-plane geometry preserved; separate unsigned 3D elevation is count-only, never plane/form recognition',
                             'Legacy world only: no verified normalized image bounds, no current live pose domain validation',
                             'No exercise-recognition or readiness gate; no negative non-exercise benchmark',
                             'Final global subject overlap/split remains unresolved; no final product success claim'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/arm_calibration';(out/'runs').mkdir(parents=True,exist_ok=True)
    (out/'runs'/(run_id+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'latest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':run()
