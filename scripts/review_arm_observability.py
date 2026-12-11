"""Train-only joint diagnosis followed by a frozen, small validation comparison."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from calibrate_arm_counters import read,load_sources,replay,aggregate,summarize_angles
from ai_fitness_coach.analysis.observability import joint_loss_summary,phase_variants,improves_count_baseline
from ai_fitness_coach.data.pose_cache import sha256


def run():
    parent_path=ROOT/'results/arm_calibration/latest.json'
    prior=json.loads(parent_path.read_text(encoding='utf-8'));settings=prior['settings']
    review_path=ROOT/'configs/arm_observability_review.json'
    review=json.loads(review_path.read_text(encoding='utf-8'))
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    arrays=read('results/g4_data_audit/pose_array_manifest.csv')
    refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    results={}
    # Finish BOTH exercises' train diagnosis and freeze candidates before any
    # validation coordinates in this run. No threshold is fitted to validation.
    prepared={}
    for exercise in ['E10','E13']:
        baseline=prior['results'][exercise]['selected'];kind=baseline['candidate']['signal_kind']
        candidates=phase_variants(baseline['candidate'],review)
        trains={};diagnostics=[];people=None
        for policy in review['joint_policies']:
            loaded,_,_,people,_=load_sources(exercise,settings,proposals,arrays,refs,kind,
                                             partitions=('train',),joint_policy=policy)
            trains[policy]=loaded['train']
        for old,new in zip(trains['full_chain'],trains['count_without_wrist']):
            if old['row']!=new['row']:raise ValueError('Source alignment changed')
            world=np.load(ROOT/old['row']['local_path'],mmap_mode='r',allow_pickle=False)
            stats=joint_loss_summary(world,settings['visibility_threshold'])
            common=old['mask']&new['mask']
            if np.any(old['mask']&~new['mask']):raise ValueError('Count mask unexpectedly lost valid frames')
            if not np.array_equal(old['values'][common],new['values'][common]):raise ValueError('Angle geometry changed')
            stats.update(source_path=old['row']['local_path'],
                         source_sha256=old['sha256'],
                         restored_count_frames=int((new['mask']&~old['mask']).sum()),
                         old_valid_frames=int(old['mask'].sum()),new_valid_frames=int(new['mask'].sum()))
            diagnostics.append(stats)
        train_results=[]
        for policy in review['joint_policies']:
            for candidate in candidates:
                train_results.append(dict(joint_policy=policy,candidate=candidate,
                    train=aggregate([replay(s,candidate,settings) for s in trains[policy]])))
        prepared[exercise]=dict(baseline=baseline,candidates=candidates,diagnostics=diagnostics,
                                train_results=train_results,people=people)
        print('TRAIN',exercise,json.dumps(dict(
            missing_by_joint=dict(sum((Counter(s['missing_by_joint']) for s in diagnostics),Counter())),
            restored_count_frames=sum(s['restored_count_frames'] for s in diagnostics)),ensure_ascii=False),flush=True)

    for exercise,prep in prepared.items():
        baseline=prep['baseline'];kind=baseline['candidate']['signal_kind'];comparisons=[]
        for policy in review['joint_policies']:
            val,_,_,people,_=load_sources(exercise,settings,proposals,arrays,refs,kind,
                                          partitions=('validation',),joint_policy=policy)
            if people!=prep['people'] or people!=prior['results'][exercise]['subject_roles']:
                raise ValueError('Subject roles changed')
            for candidate in prep['candidates']:
                records=[replay(s,candidate,settings) for s in val['validation']]
                metrics=aggregate(records)
                if policy=='full_chain' and candidate['variant']=='unchanged' and metrics!=baseline['validation']:
                    raise ValueError('Frozen baseline did not reproduce')
                train=next(t['train'] for t in prep['train_results']
                           if t['joint_policy']==policy and t['candidate']['variant']==candidate['variant'])
                comparisons.append(dict(joint_policy=policy,candidate=candidate,validation=metrics,
                                         validation_records=records,train=train))
        eligible=[c for c in comparisons if improves_count_baseline(baseline['validation'],c['validation'])]
        best=max(eligible,key=lambda c:(c['validation']['event_f1'],-c['validation']['count_mae'])) if eligible else None
        results[exercise]=dict(baseline=baseline,comparisons=comparisons,selected=best,
            recommendation='retain_static_research_baseline' if best is None else 'improved_count_only_research_candidate',
            train_joint_diagnostics=prep['diagnostics'],subject_roles=prep['people'],
            validation_by_relative_angle=summarize_angles(best['validation_records']) if best else {},
            opened_test_arrays=0,test_evaluation_performed=False,live_counter_enabled=False,form_predictions='all_unknown')
        print('RESULT',exercise,json.dumps(dict(recommendation=results[exercise]['recommendation'],
            selected={k:best[k] for k in ['joint_policy','candidate','validation','train']} if best else None)),flush=True)
    paths=['configs/arm_observability_review.json','scripts/review_arm_observability.py',
           'scripts/calibrate_arm_counters.py','src/ai_fitness_coach/analysis/observability.py',
           'src/ai_fitness_coach/analysis/arm_calibration.py','src/ai_fitness_coach/analysis/repetitions.py',
           'src/ai_fitness_coach/analysis/calibration.py','results/g6_group_review/source_local_proposals.csv',
           'results/g4_data_audit/pose_array_manifest.csv','results/g4_data_audit/repetition_view_manifest.csv']
    report=dict(schema='arm_observability_review_v1',settings=settings,review=review,results=results,
        parent_report_sha256=sha256(parent_path),provenance_sha256={p:sha256(ROOT/p) for p in paths},
        limitations=prior['limitations']+[
            'Repeated validation development on one person per exercise, not final independent success',
            'Wrist excluded only from count measurement; form/framing requirements are unchanged',
            'No interpolation, visibility decrease, GT reset, new capture or test-array reading',
            'Count-only elevation can count wrong-plane motion; no exercise/negative-motion accuracy claim',
            'Candidates frozen before validation: unchanged or <=2deg/5percent per-end margin or .06s dwell',
            'Promotion requires higher event F1, no additional false positives and no worse count MAE'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/arm_observability';(out/'runs').mkdir(parents=True,exist_ok=True)
    data=json.dumps(report,indent=2)
    with (out/'runs'/(run_id+'.json')).open('x',encoding='utf-8') as f:f.write(data)
    (out/'latest.json').write_text(data,encoding='utf-8')


if __name__=='__main__':run()
