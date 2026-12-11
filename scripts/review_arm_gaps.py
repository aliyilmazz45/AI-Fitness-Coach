"""Continuous train diagnosis and bounded grace comparison, never test data."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from calibrate_arm_counters import read,load_sources,aggregate,record_result,summarize_angles
from diagnose_squat_counter import longest_dwell
from ai_fitness_coach.analysis.repetitions import CycleSettings
from ai_fitness_coach.analysis.gap_counter import GapAwareCycleCounter
from ai_fitness_coach.analysis.calibration import match_events_to_repetitions
from ai_fitness_coach.analysis.observability import improves_count_baseline
from ai_fitness_coach.data.pose_cache import sha256


def replay(sequence,candidate,settings,grace):
    keys=['baseline_threshold','target_threshold','direction','phase_hold_s','min_cycle_s','max_cycle_s']
    engine=GapAwareCycleCounter(CycleSettings(**{k:candidate[k] for k in keys}),missing_grace_s=grace)
    for i,value in enumerate(sequence['values']):
        engine.update(float(value) if sequence['mask'][i] else None,i/settings['fps'])
    record=record_result(engine,sequence,settings);record['held_missing_frames']=engine.held_frames
    return record,engine


def diagnose(sequence,candidate,settings):
    record,engine=replay(sequence,candidate,settings,0.)
    pairs=match_events_to_repetitions(engine.repetitions,sequence['references'],fps=settings['fps'],tolerance_s=settings['matching_tolerance_s'])
    found={i for _,i in pairs['pairs']};misses=[]
    for i,ref in enumerate(sequence['references']):
        if i in found:continue
        a,b=int(ref['first_frame']),int(ref['last_frame'])+1
        mask=sequence['mask'][a:b];values=sequence['values'][a:b]
        longest_missing=longest_dwell(~mask,settings['fps'])+(1/settings['fps'] if (~mask).any() else 0)
        base=longest_dwell(mask&(values<=candidate['baseline_threshold']),settings['fps'])
        target=longest_dwell(mask&(values>=candidate['target_threshold']),settings['fps'])
        flags=[]
        if not mask.all():flags.append('short_loss_only' if longest_missing<=.15+1e-9 else 'long_loss_present')
        if base<candidate['phase_hold_s']:flags.append('baseline_dwell_absent')
        if target<candidate['phase_hold_s']:flags.append('target_dwell_absent')
        if mask.all() and (base<candidate['phase_hold_s'] or target<candidate['phase_hold_s']):flags.append('fully_observed_phase_range_problem')
        misses.append(dict(physical_rep_id=ref['physical_rep_id'],source_relative_angle=ref['relative_camera_angle_deg'],
            source_form=ref['form_label'],flags=flags,max_missing_run_s=longest_missing,
            valid_fraction=float(mask.mean()),baseline_dwell_s=base,target_dwell_s=target,
            p10_p90_deg=[float(v) for v in np.quantile(values[mask],[.1,.9])] if mask.any() else None))
    return dict(source_path=sequence['row']['local_path'],source_sha256=sequence['sha256'],missed=misses,
                partial_reasons=record['partial_reasons'])


def run():
    parent=ROOT/'results/arm_observability/latest.json';prior=json.loads(parent.read_text())
    settings=prior['settings'];config=json.loads((ROOT/'configs/gap_arm_review.json').read_text())
    proposals=read('results/g6_group_review/source_local_proposals.csv')
    arrays=read('results/g4_data_audit/pose_array_manifest.csv');refs=read('results/g4_data_audit/repetition_view_manifest.csv')
    prepared={};results={}
    for ex in ['E10','E13']:
        baseline=prior['results'][ex]['selected'];candidate=baseline['candidate'];policy=baseline['joint_policy']
        train,_,_,people,_=load_sources(ex,settings,proposals,arrays,refs,candidate['signal_kind'],
                                      partitions=('train',),joint_policy=policy)
        diagnostics=[diagnose(s,candidate,settings) for s in train['train']]
        train_results={str(g):aggregate([replay(s,candidate,settings,g)[0] for s in train['train']])
                       for g in config['missing_grace_candidates_s']}
        prepared[ex]=(baseline,candidate,policy,people,diagnostics,train_results)
        print('TRAIN',ex,json.dumps(dict(Counter(f for d in diagnostics for m in d['missed'] for f in m['flags']))),flush=True)
    for ex,(baseline,candidate,policy,people,diagnostics,train_results) in prepared.items():
        val,_,_,roles,_=load_sources(ex,settings,proposals,arrays,refs,candidate['signal_kind'],
                                    partitions=('validation',),joint_policy=policy)
        if roles!=people or roles!=prior['results'][ex]['subject_roles']:raise ValueError('Roles changed')
        comparisons=[]
        for grace in config['missing_grace_candidates_s']:
            records=[replay(s,candidate,settings,grace)[0] for s in val['validation']];metrics=aggregate(records)
            if grace==0 and metrics!=baseline['validation']:raise ValueError('Baseline mismatch')
            comparisons.append(dict(missing_grace_s=grace,validation=metrics,validation_records=records,train=train_results[str(grace)]))
        eligible=[c for c in comparisons if improves_count_baseline(baseline['validation'],c['validation'])]
        best=max(eligible,key=lambda c:(c['validation']['event_f1'],-c['validation']['count_mae'])) if eligible else comparisons[0]
        results[ex]=dict(candidate=candidate,joint_policy=policy,selected=best,comparisons=comparisons,
            train_diagnostics=diagnostics,validation_by_relative_angle=summarize_angles(best['validation_records']),
            recommendation='retain_no_grace' if best['missing_grace_s']==0 else 'short_grace_research_candidate',
            opened_test_arrays=0,test_evaluation_performed=False,live_counter_enabled=False,form_predictions='all_unknown')
        print('RESULT',ex,json.dumps({k:best[k] for k in ['missing_grace_s','validation','train']}),flush=True)
    paths=['configs/gap_arm_review.json','scripts/review_arm_gaps.py','src/ai_fitness_coach/analysis/gap_counter.py',
           'scripts/calibrate_arm_counters.py','src/ai_fitness_coach/analysis/arm_calibration.py',
           'src/ai_fitness_coach/analysis/repetitions.py','src/ai_fitness_coach/analysis/calibration.py',
           'results/g6_group_review/source_local_proposals.csv']
    report=dict(schema='short_gap_arm_review_v1',settings=settings,config=config,results=results,
                parent_sha256=sha256(parent),provenance_sha256={p:sha256(ROOT/p) for p in paths},
                limitations=prior['limitations']+['Missing-run interval flags overlap; they are not confirmed causal labels',
                    'Short grace never fills coordinates or produces events while missing; explicit readiness loss aborts',
                    'Reference intervals diagnose results after replay only; no per-reference reset'])
    out=ROOT/'results/arm_gaps';(out/'runs').mkdir(parents=True,exist_ok=True)
    data=json.dumps(report,indent=2);run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    with (out/'runs'/(run_id+'.json')).open('x',encoding='utf-8') as f:f.write(data)
    (out/'latest.json').write_text(data,encoding='utf-8')


if __name__=='__main__':run()
