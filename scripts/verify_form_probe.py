"""Independent replay and real-video-statistics checks for the frozen form review."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.features.bag_statistics import latent_statistics
from ai_fitness_coach.inference.form_probe import FrozenFormProbe
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from review_seven_form import form_metrics


def main():
    # Passing an immutable summary avoids silently checking a newer experiment.
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/form_probe/latest.json'
    report=json.loads(path.read_text());out=ROOT/'results/form_probe'/report['run_id']
    index_path=out/'index.json'; index=json.loads(index_path.read_text())
    validate_bag_index(index)
    checks=dict(index_hash=sha256(index_path)==report['parent_index_sha256'],
        code_hashes=all(sha256(ROOT/p)==d for p,d in report['provenance_sha256'].items()),
        runtime_closed=report['runtime_activation_allowed'] is False,
        final_test_closed=report['final_test_evaluated'] is False and report['opened_test_arrays']==0,
        train_validation_only=all(b['partition'] in {'train','validation'} for b in index['bags']),
        protocol_frozen=json.loads((out/'protocol.json').read_text())==report['config'])
    parent_path=ROOT/report['config']['parent_summary'];parent=json.loads(parent_path.read_text())
    checks['parent_summary_hash']=sha256(parent_path)==report['parent_summary_sha256']
    chosen=parent['results'][report['config']['parent_architecture']]
    checks['parent_weights_hash']=sha256(ROOT/chosen['checkpoint'])==report['parent_checkpoint_sha256']
    checks['parent_baseline_form_reproduced']=report['parent_form']['validation']['accuracy']==chosen['validation']['manual_form']['accuracy']
    if not all(checks.values()):raise ValueError('Frozen review provenance failed before arrays opened')
    torch.set_num_threads(2)
    with np.load(out/'frozen_statistics.npz',allow_pickle=False) as data:
        ids=data['bag_ids'].tolist();values=data['statistics']
    expected=[b['bag_id'] for b in index['bags'] if b['windows']]
    checks['exact_nonempty_bags']=len(set(ids))==len(ids) and ids==expected
    checks['finite_statistics_shape']=values.shape==(len(ids),144) and np.isfinite(values).all()
    if not all(checks.values()):raise ValueError('Frozen statistics inventory mismatch')
    stats=dict(zip(ids,values))
    source=TemporalBagCheckpoint(ROOT/chosen['checkpoint'],allow_incomplete_research=True)
    for partition in ['train','validation']:
        for eid in index['supported_exercise_ids']:
            bag=next(b for b in index['bags'] if b['partition']==partition and b['exercise_id']==eid and b['windows'])
            if sha256(ROOT/bag['feature_path'])!=bag['feature_sha256']:raise ValueError('Changed source features')
            raw=np.load(ROOT/bag['feature_path'],mmap_mode='r',allow_pickle=False)
            latent=[]
            with torch.inference_mode():
                for start in range(0,len(bag['windows']),128):
                    x=np.stack([raw[w['window_start']:w['window_stop']] for w in bag['windows'][start:start+128]])
                    latent.append(source.model.encode(torch.from_numpy(source.scaler.transform(x))).numpy())
            difference=float(np.abs(latent_statistics(np.concatenate(latent))-stats[bag['bag_id']]).max())
            checks[partition+'_'+eid+'_real_statistics']=difference<=1e-6
    for variant,item in report['models'].items():
        model_path=ROOT/item['checkpoint']
        checks[variant+'_checkpoint_hash']=sha256(model_path)==item['checkpoint_sha256']
        probe=FrozenFormProbe(model_path,allow_research=True)
        checks[variant+'_parent_and_variant']=probe.meta['parent_checkpoint_sha256']==report['parent_checkpoint_sha256'] and probe.meta['variant']==variant
        for partition in ['train','validation']:
            bags=[b for b in index['bags'] if b['partition']==partition]
            usable=[b for b in bags if b['bag_id'] in stats]
            q=probe.predict_statistics(np.stack([stats[b['bag_id']] for b in usable]),np.array([b['class_index'] for b in usable]),
                source_domain=index['source_domain'],parent_checkpoint_sha256=report['parent_checkpoint_sha256'])
            metric=form_metrics(bags,{b['bag_id']:p for b,p in zip(usable,q)})
            checks[variant+'_'+partition+'_replay']=metric==item['metrics'][partition]==probe.meta['metrics'][partition]
        try:FrozenFormProbe(model_path)
        except ValueError:checks[variant+'_live_rejected']=True
        else:checks[variant+'_live_rejected']=False
    checks={name:bool(value) for name,value in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,real_videos_reencoded=14,
        opened_test_arrays=0,scope='Source-development form review, not product acceptance',
        verifier_sha256=sha256(Path(__file__)),artifact_sha256={p:sha256(out/p) for p in
            ['summary.json','protocol.json','index.json','frozen_statistics.npz','predictions.csv','comparison.png']})
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),real_videos_reencoded=14,run_id=report['run_id'])))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
