"""Four train-derived alternatives versus frozen baseline; test arrays unopened."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from calibrate_squat_counter import read,replay,aggregate
from ai_fitness_coach.analysis.calibration import knee_angle_sequence,fit_relaxed_squat_candidates
from ai_fitness_coach.data.pose_cache import sha256


def run():
    parent=ROOT/'results/squat_calibration/latest.json'
    diagnostic=ROOT/'results/squat_diagnostics/train.json'
    prior=json.loads(parent.read_text(encoding='utf-8'))
    evidence=json.loads(diagnostic.read_text(encoding='utf-8'))
    if evidence['parent_report_sha256']!=sha256(parent):raise ValueError('Diagnostic baseline changed')
    if evidence['opened_test_arrays'] or evidence['opened_validation_arrays']:raise ValueError('Expected train-only diagnostic')
    settings=json.loads((ROOT/'configs/squat_calibration.json').read_text(encoding='utf-8'))
    # Freeze alternatives before loading validation coordinates.
    candidates=[prior['selected_candidate']]+fit_relaxed_squat_candidates(evidence['train_range_quantiles'],settings)
    roles={r['local_path']:r['proposed_partition'] for r in read('results/g6_group_review/source_local_proposals.csv')
           if r['source_id']=='rehab26' and r['class_id']=='E01'}
    arrays=[r for r in read('results/g4_data_audit/pose_array_manifest.csv')
            if r['exercise_id']=='E01' and r['coordinate_space']=='world_xyz']
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    loaded={'train':[],'validation':[]}
    for row in arrays:
        role=roles[row['local_path']]
        if role=='test':continue
        if prior['subject_roles'][row['subject_id']]!=role:raise ValueError('Split differs from frozen experiment')
        world=np.load(ROOT/row['local_path'],mmap_mode='r',allow_pickle=False)
        if len(world)!=int(row['frames']):raise ValueError('Source changed shape')
        loaded[role].append(dict(row=row,frames=len(world),sha256=sha256(ROOT/row['local_path']),
            references=[r for r in refs if r['local_path']==row['local_path'] and r['interval_check']=='in_bounds'],
            left=knee_angle_sequence(world,'left'),right=knee_angle_sequence(world,'right')))
    results=[]
    for candidate in candidates:
        records=[replay(s,candidate) for s in loaded['validation']]
        result=dict(candidate=candidate,validation=aggregate(records),validation_records=records)
        results.append(result)
        print(json.dumps(dict(candidate=candidate,validation=result['validation'])),flush=True)
    best=max(results,key=lambda r:(r['validation']['event_f1'],-r['validation']['count_mae']))
    # Training score is descriptive, never substituted for validation selection.
    train_records=[replay(s,best['candidate']) for s in loaded['train']]
    baseline=results[0]['validation']
    if baseline!=prior['validation']:raise ValueError('Frozen baseline replay did not reproduce')
    result=dict(schema='squat_counter_comparison_v2',status='review_candidate_not_live',
                parent_report_sha256=sha256(parent),train_diagnostic_sha256=sha256(diagnostic),
                settings=settings,settings_sha256=sha256(ROOT/'configs/squat_calibration.json'),
                implementation_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [
                    ROOT/'src/ai_fitness_coach/analysis/calibration.py',ROOT/'scripts/compare_squat_calibration.py',
                    ROOT/'scripts/calibrate_squat_counter.py',ROOT/'src/ai_fitness_coach/analysis/repetitions.py',
                    ROOT/'src/ai_fitness_coach/analysis/side_selection.py']},
                baseline=results[0],selected=best,train=aggregate(train_records),train_records=train_records,
                comparisons=results,selected_by='validation_event_f1_then_count_mae',
                subject_roles=prior['subject_roles'],opened_test_arrays=0,test_evaluation_performed=False,
                live_counter_enabled=False,form_predictions='all_unknown',
                limitations=prior['limitations']+['Repeated tuning uses the same one-person validation; no unbiased final score',
                                                'Local diagnostic flags are not verified causal explanations'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/squat_comparison';(out/'runs').mkdir(parents=True,exist_ok=True)
    (out/'runs'/(run_id+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'latest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('SELECTED',json.dumps(dict(candidate=best['candidate'],validation=best['validation'])),flush=True)


if __name__=='__main__':run()
