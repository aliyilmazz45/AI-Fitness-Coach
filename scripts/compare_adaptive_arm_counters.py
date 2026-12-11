"""Train phase diagnostics and causal range adaptation; no test coordinates."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from calibrate_arm_counters import read,aggregate,replay,record_result,load_sources,summarize_angles
from diagnose_squat_counter import longest_dwell
from ai_fitness_coach.analysis.adaptive_range import AdaptiveRangeSettings,CausalRangeCounter,recommend_review_method
from ai_fitness_coach.analysis.repetitions import CycleSettings,CycleCounter
from ai_fitness_coach.analysis.calibration import match_events_to_repetitions
from ai_fitness_coach.data.pose_cache import sha256


def diagnose(sequence,candidate,settings):
    keys=['baseline_threshold','target_threshold','direction','phase_hold_s','min_cycle_s','max_cycle_s']
    engine=CycleCounter(CycleSettings(**{k:candidate[k] for k in keys}))
    for i,value in enumerate(sequence['values']):engine.update(value if sequence['mask'][i] else None,i/settings['fps'])
    matched=match_events_to_repetitions(engine.repetitions,sequence['references'],fps=settings['fps'],tolerance_s=settings['matching_tolerance_s'])
    found={i for _,i in matched['pairs']};misses=[]
    for i,ref in enumerate(sequence['references']):
        if i in found:continue
        start,stop=int(ref['first_frame']),int(ref['last_frame'])+1
        values=sequence['values'][start:stop];mask=sequence['mask'][start:stop]
        flags=[]
        if not mask.all():flags.append('measurement_missing')
        if longest_dwell(mask&(values<=candidate['baseline_threshold']),settings['fps'])<candidate['phase_hold_s']:flags.append('baseline_dwell_absent_in_interval')
        if longest_dwell(mask&(values>=candidate['target_threshold']),settings['fps'])<candidate['phase_hold_s']:flags.append('target_dwell_absent_in_interval')
        if not flags:flags.append('phase_history_or_matching_review')
        misses.append(dict(physical_rep_id=ref['physical_rep_id'],source_form=ref['form_label'],
                           source_relative_angle=ref['relative_camera_angle_deg'],flags=flags))
    return dict(source_path=sequence['row']['local_path'],missed=misses,
                partial_reasons=dict(Counter(p.reason for p in engine.partials)))


def adaptive_replay(sequence,parameters,settings):
    engine=CausalRangeCounter(AdaptiveRangeSettings(**parameters))
    reasons=Counter()
    for i,value in enumerate(sequence['values']):
        engine.update(float(value) if sequence['mask'][i] else None,i/settings['fps'])
        reasons[engine.reason]+=1
    result=record_result(engine.engine,sequence,settings)
    result.update(calibrations=len(engine.calibrations),state_frame_counts=dict(reasons),
                  all_calibrations_strictly_past=all(r['history_last_s']<r['at_s'] for r in engine.calibrations))
    return result


def run():
    parent=ROOT/'results/arm_calibration/latest.json';prior=json.loads(parent.read_text(encoding='utf-8'))
    settings=prior['settings']
    adaptive_path=ROOT/'configs/adaptive_arm_calibration.json'
    research=json.loads(adaptive_path.read_text(encoding='utf-8'))
    candidates=[dict(research['settings'],window_s=w) for w in research['window_candidates_s']]
    proposals=read('results/g6_group_review/source_local_proposals.csv');arrays=read('results/g4_data_audit/pose_array_manifest.csv')
    refs=read('results/g4_data_audit/repetition_view_manifest.csv');results={}
    for exercise in ['E10','E13']:
        baseline=prior['results'][exercise]['selected'];signal_kind=baseline['candidate']['signal_kind']
        # Complete train diagnostics before opening validation skeleton values.
        train,_,_,people,_=load_sources(exercise,settings,proposals,arrays,refs,signal_kind,partitions=('train',))
        diagnostics=[diagnose(s,baseline['candidate'],settings) for s in train['train']]
        misses=[m for r in diagnostics for m in r['missed']]
        val,_,_,val_people,_=load_sources(exercise,settings,proposals,arrays,refs,signal_kind,partitions=('validation',))
        if people!=val_people or people!=prior['results'][exercise]['subject_roles']:raise ValueError('Source roles changed')
        baseline_records=[replay(s,baseline['candidate'],settings) for s in val['validation']]
        if aggregate(baseline_records)!=baseline['validation']:raise ValueError('Frozen baseline did not reproduce')
        comparisons=[]
        for parameters in candidates:
            records=[adaptive_replay(s,parameters,settings) for s in val['validation']]
            comparisons.append(dict(parameters=parameters,validation=aggregate(records),validation_records=records))
        selected=max(comparisons,key=lambda r:(r['validation']['event_f1'],-r['validation']['count_mae']))
        train_records=[adaptive_replay(s,selected['parameters'],settings) for s in train['train']]
        results[exercise]=dict(baseline=baseline,selected=selected,comparisons=comparisons,train=aggregate(train_records),
            recommendation=recommend_review_method(baseline['validation'],selected['validation']),
            train_records=train_records,train_diagnostic_records=diagnostics,
            train_missing_total=len(misses),train_failure_flags=dict(Counter(f for m in misses for f in m['flags'])),
            train_partial_reasons=dict(sum((Counter(r['partial_reasons']) for r in diagnostics),Counter())),
            validation_by_relative_angle=summarize_angles(selected['validation_records']),
            subject_roles=people,opened_test_arrays=0,test_evaluation_performed=False,live_counter_enabled=False,form_predictions='all_unknown')
        print(exercise,json.dumps({k:results[exercise][k] for k in ['train_missing_total','train_failure_flags','train_partial_reasons','train']},ensure_ascii=False),flush=True)
        print('SELECTED',exercise,json.dumps(dict(parameters=selected['parameters'],validation=selected['validation'])),flush=True)
    report=dict(schema='causal_arm_range_review_v1',parent_report_sha256=sha256(parent),research_settings=research,
        results=results,provenance_sha256={p:sha256(ROOT/p) for p in ['configs/adaptive_arm_calibration.json',
            'src/ai_fitness_coach/analysis/adaptive_range.py','src/ai_fitness_coach/analysis/repetitions.py',
            'src/ai_fitness_coach/analysis/arm_calibration.py','scripts/compare_adaptive_arm_counters.py',
            'scripts/calibrate_arm_counters.py','results/g6_group_review/source_local_proposals.csv']},
        limitations=prior['limitations']+['Repeated one-person validation tuning; not an unbiased final score',
            'Warmup cycles and missing measurements are included in reference denominator, never removed',
            'Observed range is not anatomical validity, exercise identity or correct-form evidence',
            'Thresholds frozen per attempt; ranges reset on measurement loss, no reference or source-angle reset',
            'Diagnostic interval flags overlap and are not confirmed causal error labels'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/adaptive_arm';(out/'runs').mkdir(parents=True,exist_ok=True)
    (out/'runs'/(run_id+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'latest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':run()
