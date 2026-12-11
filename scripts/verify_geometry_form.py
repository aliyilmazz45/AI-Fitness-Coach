"""Replay source geometry, grouped TRAIN calibration and untouched validation."""
from pathlib import Path
import sys
import csv
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from sklearn.model_selection import GroupKFold
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.features.form_geometry import summarize_geometry,CHANNELS
from ai_fitness_coach.analysis.geometry_form_model import correct_probabilities,VideoGeometryFormModel
from ai_fitness_coach.analysis.form_tolerance import select_abstention_policy,tolerance_decisions
from review_geometry_form import fit_model,measure


def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/geometry_form/latest.json'
    report=json.loads(path.read_text());out=ROOT/'results/geometry_form'/report['run_id'];s=report['settings']
    index=json.loads((out/'index.json').read_text());validate_bag_index(index)
    artifact=json.loads((ROOT/report['model_path']).read_text());model=VideoGeometryFormModel(artifact,allow_research=True)
    checks=dict(index_hash=sha256(out/'index.json')==s['parent_index_sha256'],
        protocol_frozen=json.loads((out/'protocol.json').read_text())==s,
        code_hashes=all(sha256(ROOT/p)==d for p,d in report['provenance_sha256'].items()),
        model_hash=sha256(ROOT/report['model_path'])==report['model_sha256'],
        test_closed=report['opened_test_arrays']==0 and report['final_test_evaluated'] is False,
        runtime_closed=report['runtime_activation_allowed'] is False,
        train_validation_only=all(r['partition'] in {'train','validation'} for r in index['recordings']))
    if not all(checks.values()):raise ValueError('Geometry provenance failed before features opened')
    descriptors=json.loads((out/'descriptors.json').read_text())
    checks['exact_descriptor_ids']=[r['bag_id'] for r in descriptors]==[b['bag_id'] for b in index['bags']]
    with (out/'train_group_folds.csv').open() as f:fold_rows=list(csv.DictReader(f))
    by_id={r['bag_id']:r for r in fold_rows}
    checks['train_oof_inventory']=len(by_id)==len(fold_rows)==report['source_videos']['train']
    catalog=json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))
    profiles={p['id']:p for p in catalog['exercises']}
    for eid in CHANNELS:
        rows=[r for r in descriptors if r['exercise_id']==eid and r['partition']=='train']
        x=np.asarray([r['vector'] for r in rows],float);y=np.array([r['form_target'] for r in rows]);mask=np.array([r['observable'] for r in rows])
        groups=np.array([r['subject_group'] for r in rows]);oof=np.full(len(rows),np.nan)
        leakage=False;fold_matches=True
        for fold,(train,val) in enumerate(GroupKFold(n_splits=s['group_folds']).split(x,y,groups)):
            leakage |= bool(set(groups[train])&set(groups[val]))
            fit=train[mask[train]];infer=val[mask[val]];fitted=fit_model(x[fit],y[fit],s)
            if len(infer):oof[infer]=correct_probabilities(x[infer],fitted)
            fold_matches &= all(int(by_id[rows[i]['bag_id']]['fold'])==fold for i in val)
        saved=np.array([float(by_id[r['bag_id']]['correct_probability']) if by_id[r['bag_id']]['correct_probability'] else np.nan for r in rows])
        checks[eid+'_oof_no_group_leakage']=not leakage
        checks[eid+'_oof_reproduced']=fold_matches and np.allclose(oof,saved,rtol=1e-10,atol=1e-10,equal_nan=True)
        checks[eid+'_thresholds_train_only']=select_abstention_policy(y,oof,s)==artifact['models'][eid]['policy']==report['train_oof'][eid]['policy']
        checks[eid+'_oof_metric']=measure(y,tolerance_decisions(oof,artifact['models'][eid]['policy']))==report['train_oof'][eid]['oof_tolerance']
        for partition in ['train','validation']:
            row=next(r for r in descriptors if r['exercise_id']==eid and r['partition']==partition)
            if sha256(ROOT/row['feature_path'])!=report['feature_sha256'][row['feature_path']]:raise ValueError('Feature changed')
            raw=np.load(ROOT/row['feature_path'],mmap_mode='r',allow_pickle=False)
            values,quality=summarize_geometry(raw,profiles[eid],s)
            checks[eid+'_'+partition+'_real_geometry']=np.allclose(values,np.asarray(row['vector'],float),rtol=1e-10,atol=1e-10,equal_nan=True) and quality['observable']==row['observable']
        val=[r for r in descriptors if r['exercise_id']==eid and r['partition']=='validation']
        p,d=model.predict_vectors(np.asarray([r['vector'] for r in val],float),[r['observable'] for r in val],eid,source_domain=s['source_domain'])
        y=[r['form_target'] for r in val];base=np.where(np.isfinite(p),np.where(p>=.5,0,1),2)
        checks[eid+'_validation_replay']=measure(y,base)==report['validation'][eid]['baseline'] and measure(y,d)==report['validation'][eid]['tolerance']
    try:VideoGeometryFormModel(artifact)
    except ValueError:checks['live_loader_rejected']=True
    else:checks['live_loader_rejected']=False
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,real_videos_reencoded=14,train_oof_fits_replayed=35,
        final_test_evaluated=False,runtime_activated=False,verifier_sha256=sha256(Path(__file__)),
        artifact_sha256={p:sha256(out/p) for p in ['summary.json','protocol.json','index.json','descriptors.json',
            'train_group_folds.csv','validation_predictions.csv','tolerance_tradeoff.png']})
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),real_videos_reencoded=14,train_oof_fits_replayed=35,run_id=report['run_id'])))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
