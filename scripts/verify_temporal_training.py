"""Reload selected pilot, replay validation and quantify abstention coverage."""
from collections import defaultdict
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_temporal import Windows,evaluate,classification_metrics,sha
from ai_fitness_coach.inference.temporal import TemporalCheckpoint
from ai_fitness_coach.data.training import CATALOG_IDS


def run():
    report=json.loads((ROOT/'results/temporal_training/latest.json').read_text())
    index_path=ROOT/'results/temporal_preparation/latest.json';index=json.loads(index_path.read_text())
    selected=report['results'][report['selected_architecture']]
    checkpoint=ROOT/selected['checkpoint'];model=TemporalCheckpoint(checkpoint,allow_incomplete_research=True)
    torch.set_num_threads(index['settings']['cpu_threads'])
    val_rows=[r for r in index['windows'] if r['partition']=='validation']
    references=[r for r in index['reference_views'] if r['partition']=='validation']
    arrays={}
    for record in index['recordings']:
        if record['partition']!='validation':continue
        features=np.load(ROOT/record['feature_path'],mmap_mode='r',allow_pickle=False)
        arrays[record['feature_path']]=model.scaler.transform(features)
    loader=DataLoader(Windows(val_rows,arrays),batch_size=64,shuffle=False)
    supported=[CATALOG_IDS.index(e) for e in index['supported_exercise_ids']]
    metrics=evaluate(model.model,loader,supported,references)
    checks=dict(checkpoint_replay=metrics==selected['validation'],
        index_matches=sha(index_path)==report['index_sha256'],
        current_training_code=all(sha(ROOT/p)==d for p,d in report['provenance_sha256'].items()),
        test_closed=report['opened_test_arrays']==0 and not report['test_evaluation_performed'],
        all13_output=model.metadata['num_exercise_classes']==13,
        incomplete_coverage_explicit=set(report['trained_exercise_ids'])=={'E01','E10','E13'},
        form_coverage_explicit=set(model.metadata.get('form_trained_exercise_ids',[]))=={'E01','E10','E13'},
        weak_supervision_explicit=model.metadata.get('form_supervision')=='weak_parent_repetition_labels_on_contained_windows',
        runtime_closed=not report['runtime_activation_allowed'])
    try:TemporalCheckpoint(checkpoint)
    except ValueError:checks['runtime_rejects_pilot']=True
    else:checks['runtime_rejects_pilot']=False
    # Offline calibration table only, no threshold silently promoted to runtime.
    probabilities=[]
    with torch.inference_mode():
        for x,y,f in loader:
            _,form=model.model(x,y);probabilities.extend(form.softmax(1).tolist())
    grouped=defaultdict(list)
    for row,prob in zip(val_rows,probabilities):grouped[(row['source_path'],row['physical_rep_id'])].append(prob)
    truth=[];prediction=[];confidence=[]
    for ref in references:
        if ref['form_target']<0:continue
        values=grouped.get((ref['source_path'],ref['physical_rep_id']),[])
        prob=np.mean(values,axis=0) if values else np.array([0.,0.])
        truth.append(ref['form_target']);prediction.append(int(np.argmax(prob)));confidence.append(float(np.max(prob)))
    truth=np.array(truth);prediction=np.array(prediction);confidence=np.array(confidence)
    curve=[]
    for threshold in [.5,.6,.7,.8,.9,.95]:
        allowed=confidence>=threshold
        labels=np.where(allowed,prediction,2)
        all_metrics=classification_metrics(truth.tolist(),labels.tolist(),[0,1])
        curve.append(dict(threshold=threshold,coverage=float(allowed.mean()),classified=int(allowed.sum()),
            classified_accuracy=float((truth[allowed]==prediction[allowed]).mean()) if allowed.any() else None,
            all_reference_accuracy=all_metrics['accuracy'],all_reference_macro_f1=all_metrics['macro_f1'],
            correct_form_precision=all_metrics['per_class']['0']['precision'],
            incorrect_form_precision=all_metrics['per_class']['1']['precision']))
    # Exact live/batch spatial/temporal parity on REAL TRAIN poses, not test data.
    from ai_fitness_coach.features.world import encode_sequence
    from ai_fitness_coach.features.batch import encode_sequence_batch
    import csv
    source=next(r for r in index['recordings'] if r['partition']=='train')
    p=np.load(ROOT/source['source_path'],mmap_mode='r',allow_pickle=False)[:180]
    times=np.arange(len(p))/30
    live=encode_sequence(p,times,coordinate_space='world_xyz')
    batch=encode_sequence_batch(p,times,coordinate_space='world_xyz')
    checks['real_train_feature_parity']=bool(np.allclose(live,batch,atol=2e-5,rtol=5e-5))
    # Compatibility failure happens before a forward pass, so the pilot cannot
    # be used for an untrained movement or the current unvalidated RGB domain.
    first=val_rows[0];raw=np.load(ROOT/first['feature_path'],mmap_mode='r',allow_pickle=False)[first['window_start']:first['window_stop']]
    try:model.predict(raw,source_domain='current_rgb_world')
    except ValueError:checks['unvalidated_domain_rejected']=True
    else:checks['unvalidated_domain_rejected']=False
    try:model.predict(raw,source_domain=index['source_domain'],known_exercise_index=1)
    except ValueError:checks['untrained_manual_exercise_rejected']=True
    else:checks['untrained_manual_exercise_rejected']=False
    results=dict(passed=all(checks.values()),checks=checks,run_id=report['run_id'],selected=report['selected_architecture'],
        form_confidence_curve=curve,confidence_curve_scope='repeated source-local validation, manual known exercise; no runtime threshold selected',
        real_train_feature_max_abs_error=float(np.max(np.abs(live-batch))),opened_test_arrays=0,
        provenance_sha256={p:sha(ROOT/p) for p in ['scripts/verify_temporal_training.py','results/temporal_training/latest.json',
            'results/temporal_preparation/latest.json']})
    out=ROOT/'results/temporal_training'/report['run_id']/'verification.json';out.write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(passed=results['passed'],checks=checks,confidence_curve=curve)),flush=True)
    return 0 if results['passed'] else 1


if __name__=='__main__':raise SystemExit(run())
