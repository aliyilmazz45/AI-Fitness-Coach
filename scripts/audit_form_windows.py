"""TRAIN-only audit of form observation in existing recognition-quality windows."""
from pathlib import Path
import json
import csv
import sys
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.form_observation import stable_chain_fractions
from ai_fitness_coach.data.bags import validate_bag_index


def main():
    summary_path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/form_source_diagnostics/latest.json'
    summary=json.loads(summary_path.read_text());out=ROOT/'results/form_source_diagnostics'/summary['run_id']
    index_path=ROOT/summary['settings']['source_index'];index=json.loads(index_path.read_text());validate_bag_index(index)
    if sha256(index_path)!=summary['input_sha256'][summary['settings']['source_index']]:raise ValueError('Parent index changed')
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    with (ROOT/summary['settings']['source_manifest']).open(encoding='utf-8') as f:manifest={r['local_path']:r for r in csv.DictReader(f)}
    # Same 0.8 fraction as the existing window normalization criterion; observation
    # diagnostic only, never a newly calibrated live form threshold.
    threshold=float(index['settings']['minimum_normalized_fraction'])
    rows=[];cells=defaultdict(lambda:dict(videos=0,windows=0,observed_windows=0,bags_without_observed_windows=0))
    for b in index['bags']:
        if b['partition']!='train':continue
        if sha256(ROOT/b['feature_path'])!=b['feature_sha256']:raise ValueError('Changed source features')
        raw=np.load(ROOT/b['feature_path'],mmap_mode='r',allow_pickle=False)
        fractions,chains=stable_chain_fractions(raw,profiles[b['exercise_id']],b['windows'])
        count=int((fractions>=threshold).sum());view=manifest[b['source_path']]['camera_view']
        rows.append(dict(bag_id=b['bag_id'],exercise_id=b['exercise_id'],camera_view=view,partition='train',
            source_form_target=b['form_target'],recognition_windows=len(fractions),observed_form_windows=count,
            observation_fraction=float((fractions>=threshold).mean()) if len(fractions) else None,
            maximum_chain_fraction=float(fractions.max()) if len(fractions) else None,
            source_video_label_unchanged=True))
        for key in [(b['exercise_id'],view),(b['exercise_id'],'all')]:
            c=cells[key];c['videos']+=1;c['windows']+=len(fractions);c['observed_windows']+=count
            c['bags_without_observed_windows']+=int(count==0)
    report=dict(schema='train_form_window_observation_audit_v1',threshold=threshold,
        threshold_status='diagnostic_not_form_correctness_or_runtime_acceptance',
        run_id=summary['run_id'],training_videos=len(rows),training_recognition_windows=sum(r['recognition_windows'] for r in rows),
        observed_form_windows=sum(r['observed_form_windows'] for r in rows),
        train_bags_without_observed_form_windows=sum(r['observed_form_windows']==0 for r in rows),
        cells=[dict(exercise_id=e,camera_view=v,**c) for (e,v),c in sorted(cells.items())],
        validation_arrays_opened=0,test_arrays_opened=0,labels_changed=False,new_model_fits=0,
        source_index_sha256=sha256(index_path),diagnostic_summary_sha256=sha256(out/'summary.json'),
        provenance_sha256={p:sha256(ROOT/p) for p in ['scripts/audit_form_windows.py','src/ai_fitness_coach/data/form_observation.py']},
        limits=['Passing observation is not good form or proof that a source-video error is visible',
                'One stable full chain per window; opposite partial chains are not stitched together',
                'Recognition windows and source labels remain unchanged; no training/runtime mask applied yet'])
    with (out/'train_window_observation.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'window_observation.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ['training_videos','training_recognition_windows','observed_form_windows','train_bags_without_observed_form_windows']}))


if __name__=='__main__':main()
