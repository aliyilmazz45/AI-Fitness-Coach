"""Reproduce source diagnostics without any new validation/test inference."""
from pathlib import Path
import sys
import json
import csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.form_diagnostics import visibility_diagnosis,match_source_pairs,paired_feature_effect
from ai_fitness_coach.data.form_observation import stable_chain_fractions
from diagnose_form_sources import read_csv,error_counts


def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/form_source_diagnostics/latest.json'
    report=json.loads(path.read_text());out=ROOT/'results/form_source_diagnostics'/report['run_id'];config=report['settings']
    checks=dict(inputs_unchanged=all(sha256(ROOT/p)==d for p,d in report['input_sha256'].items()),
        code_unchanged=all(sha256(ROOT/p)==d for p,d in report['provenance_sha256'].items()),
        protocol_frozen=json.loads((out/'protocol.json').read_text())==config,
        no_validation_coordinates=report['validation_coordinate_arrays_opened']==0,
        no_test_coordinates=report['test_coordinate_arrays_opened']==0,
        no_model_fits=report['new_model_fits']==0,runtime_closed=report['runtime_activation_allowed'] is False)
    if not all(checks.values()):raise ValueError('Diagnostic provenance failed before data reads')
    index=json.loads((ROOT/config['source_index']).read_text())
    geom_path=ROOT/config['geometry_summary'];geom=json.loads(geom_path.read_text())
    descriptors=json.loads((geom_path.parent/'descriptors.json').read_text())
    manifest={r['local_path']:r for r in read_csv(ROOT/config['source_manifest'])}
    rows=[dict(d,source_subject_id=manifest[d['source_path']]['subject_id'],camera_view=manifest[d['source_path']]['camera_view'])
          for d in descriptors if d['partition']=='train']
    pairs,pairqa=match_source_pairs(rows);checks['paired_inventory']=pairqa==report['source_pair_qa']
    checks['train_inventory']={r['bag_id'] for r in rows}=={b['bag_id'] for b in index['bags'] if b['partition']=='train'}
    effects=read_csv(out/'paired_feature_effects.csv');effect_replay=True
    for effect in effects:
        selected=[pair for pair in pairs if pair[0]['exercise_id']==effect['exercise_id']
                  and (effect['camera_view']=='all' or pair[0]['camera_view']==effect['camera_view'])]
        names=next(r['feature_names'] for r in rows if r['exercise_id']==effect['exercise_id'])
        actual=paired_feature_effect(selected,names.index(effect['feature_name']))
        for key,value in actual.items():
            saved=effect[key]
            effect_replay &= saved=='' if value is None else np.isclose(float(saved),value,rtol=1e-10,atol=1e-10)
    checks['all_paired_feature_effects_reproduced']=bool(effect_replay)
    visibility=json.loads((out/'visibility_per_video.json').read_text())
    window_report=json.loads((out/'window_observation.json').read_text())
    window_rows=read_csv(out/'train_window_observation.csv');window_by_id={r['bag_id']:r for r in window_rows}
    checks['window_audit_provenance']=all(sha256(ROOT/p)==d for p,d in window_report['provenance_sha256'].items())
    checks['window_audit_summary_hash']=window_report['diagnostic_summary_sha256']==sha256(out/'summary.json')
    checks['window_audit_no_holdout']=window_report['validation_arrays_opened']==window_report['test_arrays_opened']==0
    checks['window_inventory']=len(window_rows)==len(rows) and set(window_by_id)=={r['bag_id'] for r in rows}
    checks['window_totals']=sum(int(r['recognition_windows']) for r in window_rows)==window_report['training_recognition_windows']
    checks['observed_window_totals']=sum(int(r['observed_form_windows']) for r in window_rows)==window_report['observed_form_windows']
    checks['unobserved_bag_totals']=sum(int(r['observed_form_windows'])==0 for r in window_rows)==window_report['train_bags_without_observed_form_windows']
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    by_bag={b['bag_id']:b for b in index['bags']}
    reconstructed=0
    for cell in report['visibility_cells']:
        row=next(r for r in rows if r['exercise_id']==cell['exercise_id'] and r['camera_view']==cell['camera_view'])
        b=by_bag[row['bag_id']];feature=ROOT/b['feature_path']
        if sha256(feature)!=b['feature_sha256']:raise ValueError('Changed training feature')
        x=np.load(feature,mmap_mode='r',allow_pickle=False)
        actual=visibility_diagnosis(x,profiles[row['exercise_id']],partition='train')
        name=row['exercise_id']+'_'+row['camera_view']
        checks[name+'_real_visibility']=actual==visibility[row['bag_id']]
        fractions,_=stable_chain_fractions(x,profiles[row['exercise_id']],b['windows'])
        checks[name+'_real_form_windows']=int((fractions>=window_report['threshold']).sum())==int(window_by_id[row['bag_id']]['observed_form_windows'])
        reconstructed+=1
    parent=read_csv(ROOT/config['parent_predictions']);parentval=[r for r in parent if r['partition']=='validation']
    checks['parent_frozen_validation']=error_counts(parentval,'parent_prediction')['correct']==61 and len(parentval)==112
    frozen=read_csv(geom_path.parent/'validation_predictions.csv')
    checks['geometry_frozen_validation']=error_counts(frozen,'baseline_prediction')['correct']==47 and error_counts(frozen,'tolerance_prediction')['correct']==4
    errors=read_csv(out/'frozen_errors_by_view.csv');view_sums=True
    for partition in ['train','validation']:
        for eid in profiles:
            for model in ['parent_gru','geometry','geometry_tolerance']:
                cells=[r for r in errors if r['partition']==partition and r['exercise_id']==eid and r['model']==model]
                if not cells:continue
                total=next(r for r in cells if r['camera_view']=='all');views=[r for r in cells if r['camera_view']!='all']
                for key in ['videos','correct','decisions','false_correct']:
                    view_sums &= sum(int(r[key]) for r in views)==int(total[key])
    checks['frozen_error_view_sums']=view_sums
    for visual in report['visual_review']:
        name=visual['exercise_id']+'_'+visual['camera_view']
        checks[name+'_visual_provenance']=all(r['partition']=='train' and r['bag_id'] in by_bag
            and sha256(ROOT/r['source_path'])==r['source_sha256'] for r in visual['records'])
        checks[name+'_visual_file']=(ROOT/visual['image_path']).is_file() and (ROOT/visual['image_path']).stat().st_size>10000
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,real_training_videos_reconstructed=reconstructed,
        paired_features_replayed=len(effects),test_coordinates_opened=0,validation_coordinates_opened=0,new_model_fits=0,
        verifier_sha256=sha256(Path(__file__)),artifact_sha256={p:sha256(out/p) for p in
            ['summary.json','protocol.json','visibility_per_video.json','paired_feature_effects.csv',
             'frozen_errors_by_view.csv','window_observation.json','train_window_observation.csv']})
    (out/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),real_training_videos_reconstructed=reconstructed,paired_features_replayed=len(effects))))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
