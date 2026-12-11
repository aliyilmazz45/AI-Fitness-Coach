"""Replay real source-unit validation and compare paired validation references."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from ai_fitness_coach.inference.temporal import TemporalCheckpoint
from train_temporal_bags import load_arrays,Bags,collate,evaluate


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',type=Path,default=ROOT/'results/temporal_bag_training/latest.json');args=parser.parse_args()
    summary=json.loads(args.summary.read_text())
    index_path=ROOT/summary['index_path'];index=json.loads(index_path.read_text())
    checks={};checks['index_hash']=sha256(index_path)==summary['index_sha256']
    checks['code_hashes']=all(sha256(ROOT/p)==d for p,d in summary['provenance_sha256'].items())
    checks['preparation_hashes']=all(sha256(ROOT/p)==d for p,d in index['provenance_sha256'].items())
    validate_bag_index(index);checks['source_protocol_valid']=True
    checks['train_validation_only']=all(r['partition'] in {'train','validation'} for r in index['recordings'])
    checks['no_window_form_targets']=all('form_target' not in w for b in index['bags'] for w in b['windows'])
    checks['source_unit_targets']=all(b['annotation_unit'] in {'video','repetition'} for b in index['bags'])
    checks['test_stays_closed']=summary['opened_test_arrays']==0 and not summary['test_evaluation_performed']
    checks['runtime_closed']=not summary['runtime_activation_allowed']
    if not all(checks.values()):raise ValueError('Provenance failed before any feature array loads')
    torch.set_num_threads(index['settings']['cpu_threads'])
    _,arrays=load_arrays(index);refs=[b for b in index['bags'] if b['partition']=='validation']
    loader=DataLoader(Bags(refs,arrays,index['settings']),batch_size=index['settings']['batch_size'],collate_fn=collate)
    supported=[index['catalog_ids'].index(e) for e in index['supported_exercise_ids']]
    for arch,result in summary['results'].items():
        checkpoint=ROOT/result['checkpoint'];restored=TemporalBagCheckpoint(checkpoint,allow_incomplete_research=True)
        metrics=evaluate(restored.model,loader,refs,supported,index['settings']['evaluation_chunk_windows'])
        checks[arch+'_validation_reproduced']=metrics==result['validation']==restored.metadata['validation']
        checks[arch+'_hash']=sha256(checkpoint)==result['checkpoint_sha256']
        expected='one_loss_per_source_video_or_repetition_view' if summary['form_trained_exercise_ids'] else 'none_unresolved_repetition_index'
        checks[arch+'_source_supervision_explicit']=restored.metadata['form_supervision']==expected
        try:TemporalBagCheckpoint(checkpoint)
        except ValueError:checks[arch+'_live_loader_rejected']=True
        else:checks[arch+'_live_loader_rejected']=False
        try:TemporalCheckpoint(checkpoint,allow_incomplete_research=True)
        except ValueError:checks[arch+'_single_window_loader_rejected']=True
        else:checks[arch+'_single_window_loader_rejected']=False
        first=next(b for b in refs if b['windows']);window=first['windows'][0]
        raw=np.load(ROOT/first['feature_path'],mmap_mode='r',allow_pickle=False)[window['window_start']:window['window_stop']][None]
        try:restored.predict_bag(raw,source_domain='unvalidated_live_domain')
        except ValueError:checks[arch+'_wrong_domain_rejected']=True
        else:checks[arch+'_wrong_domain_rejected']=False
    comparison=None
    if index['protocol']=='rehab26_bag_pilot':
        baseline=json.loads((ROOT/'results/temporal_training/20261208T004959_ff0bada9/summary.json').read_text())
        base_index=json.loads((ROOT/'results/temporal_preparation/latest.json').read_text())
        old_refs={(r['source_path'],r['physical_rep_id'],r['form_target']) for r in base_index['reference_views'] if r['partition']=='validation'}
        new_refs={(b['source_path'],b['physical_rep_id'],b['form_target']) for b in refs}
        checks['same_validation_references']=old_refs==new_refs
        checks['same_feature_recordings']={(r['feature_path'],r['partition']) for r in base_index['recordings']}=={(r['feature_path'],r['partition']) for r in index['recordings']}
        comparison=dict(baseline_run=baseline['run_id'],bag_run=summary['run_id'],paired_validation_references=len(new_refs),architectures={},
            limits='Development validation comparison, not an independent test or isolated causal ablation; bag pooling/loss and batch size changed')
        for arch,result in summary['results'].items():
            before=baseline['results'][arch]['validation']['all_reference_views'];after=result['validation']
            comparison['architectures'][arch]=dict(window_baseline_recognition_accuracy=before['recognition']['accuracy'],
                bag_recognition_accuracy=after['recognition']['accuracy'],
                window_baseline_manual_form_accuracy=before['manual_form']['accuracy'],bag_manual_form_accuracy=after['manual_form']['accuracy'],
                form_accuracy_delta_percentage_points=100*(after['manual_form']['accuracy']-before['manual_form']['accuracy']),
                baseline_joint_accuracy=before['joint_auto_exercise_and_form_accuracy'],bag_joint_accuracy=after['joint_auto_exercise_and_form_accuracy'])
    report=dict(passed=all(checks.values()),checks=checks,comparison=comparison,
        limits=['All 13 remain mandatory; pilot scores are not full-13/live acceptance',
                'Single-source validation identities and correlated multi-camera views; no final-test tuning'])
    out=ROOT/'results/temporal_bag_training'/summary['run_id'];(out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(run())
