"""Independent mask, parent-control and complete-reference checkpoint replay."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from ai_fitness_coach.inference.observed_form import ObservedFormCheckpoint
from ai_fitness_coach.training.observed_form import observed_bag_loss
from train_temporal_bags import load_arrays
from train_observed_form import EvidenceBags,collate,evaluate,prepare_masks


def main():
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/observed_form_training/latest.json'
    report=json.loads(path.read_text());out=ROOT/'results/observed_form_training'/report['run_id']
    index_path=out/'index.json';index=json.loads(index_path.read_text());validate_bag_index(index)
    settings=report['settings'];parent_path=ROOT/settings['parent_summary'];parent=json.loads(parent_path.read_text())
    checks=dict(index_hash=sha256(index_path)==report['index_sha256'],
        evidence_hash=sha256(out/'evidence_index.json')==report['evidence_index_sha256'],
        protocol_frozen=json.loads((out/'protocol.json').read_text())==settings,
        code_hashes=all(sha256(ROOT/p)==d for p,d in report['provenance_sha256'].items()),
        parent_summary_hash=sha256(parent_path)==report['parent_summary_sha256'],
        parent_control_reproduced=report['parent_control_validation_reproduced'],
        runtime_closed=report['runtime_activation_allowed'] is False,
        test_closed=report['opened_test_arrays']==0 and report['final_test_evaluated'] is False,
        only_train_validation=all(r['partition'] in {'train','validation'} for r in index['recordings']))
    if not all(checks.values()):raise ValueError('Observed form provenance failed before feature loading')
    torch.set_num_threads(index['settings']['cpu_threads'])
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    masks,evidence=prepare_masks(index,settings,profiles)
    checks['all_evidence_masks_reproduced']=evidence==json.loads((out/'evidence_index.json').read_text())
    checks['recognition_window_inventory_preserved']=all(r['recognition_windows']==len(b['windows']) for r,b in zip(evidence,index['bags']))
    checks['source_form_labels_unchanged']=all(r['source_form_target']==b['form_target'] for r,b in zip(evidence,index['bags']))
    checks['unsupported_form_profiles_empty']=all(not m[:,7:].any() for m in masks.values())
    _,arrays=load_arrays(index);refs=[b for b in index['bags'] if b['partition']=='validation']
    loader=DataLoader(EvidenceBags(refs,arrays,index['settings'],masks),batch_size=index['settings']['batch_size'],collate_fn=collate)
    supported=[index['catalog_ids'].index(e) for e in index['supported_exercise_ids']]
    predictions={}
    for variant,result in report['results'].items():
        checkpoint=ROOT/result['checkpoint'];model=ObservedFormCheckpoint(checkpoint,allow_research=True)
        metrics,availability,pred,_=evaluate(model.model,loader,refs,supported,variant,index['settings']['evaluation_chunk_windows'])
        predictions[variant]=pred
        checks[variant+'_full_validation_replay']=metrics==result['validation']==model.meta['validation']
        checks[variant+'_availability_replay']=availability==result['availability']==model.meta['availability']
        checks[variant+'_hash']=sha256(checkpoint)==result['checkpoint_sha256']
        checks[variant+'_all_112_references']=metrics['reference_bags']==112 and metrics['covered_bags']==112
        try:ObservedFormCheckpoint(checkpoint)
        except ValueError:checks[variant+'_live_rejected']=True
        else:checks[variant+'_live_rejected']=False
        try:TemporalBagCheckpoint(checkpoint,allow_incomplete_research=True)
        except ValueError:checks[variant+'_old_loader_rejected']=True
        else:checks[variant+'_old_loader_rejected']=False
        sample=next(b for b in refs if b['windows']);w=sample['windows'][0]
        raw=np.load(ROOT/sample['feature_path'],mmap_mode='r',allow_pickle=False)[w['window_start']:w['window_stop']][None]
        try:model.predict_bag(raw,masks[sample['bag_id']][:1],source_domain='unvalidated')
        except ValueError:checks[variant+'_wrong_domain_rejected']=True
        else:checks[variant+'_wrong_domain_rejected']=False
    parent_model=TemporalBagCheckpoint(ROOT/parent['results']['gru']['checkpoint'],allow_incomplete_research=True)
    control=ObservedFormCheckpoint(ROOT/report['results']['control_all_windows']['checkpoint'],allow_research=True)
    checks['control_weights_identical_to_parent']=all(torch.equal(value,control.model.state_dict()[key])
        for key,value in parent_model.model.state_dict().items())
    observed=ObservedFormCheckpoint(ROOT/report['results']['observed_form_windows']['checkpoint'],allow_research=True)
    absent=[b for b in refs if not masks[b['bag_id']][:,b['class_index']].any()]
    checks['absent_form_stays_unknown']=len(absent)==26 and all(predictions['observed_form_windows'][b['bag_id']][1]==2 for b in absent)
    # A synthetic all-missing evidence batch must leave the form head without gradients.
    observed.model.train();observed.model.zero_grad(set_to_none=True)
    logits,forms,available=observed.model.forward_observed(torch.zeros(2,40,314),torch.tensor([0,1]),2,
        torch.zeros(2,13,dtype=torch.bool),torch.tensor([0,1]))
    targets=torch.tensor([0,1]);before=targets.clone()
    observed_bag_loss(logits,forms,torch.tensor([0,1]),targets,available).backward()
    checks['no_evidence_no_form_gradient']=observed.model.form_head[-1].weight.grad is None
    checks['recognition_gradient_retained']=observed.model.exercise_head.weight.grad is not None
    checks['loss_never_relabels_source']=torch.equal(before,targets)
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,validation_references=112,unknown_manual_form_references=len(absent),
        test_arrays_opened=0,runtime_activated=False,verifier_sha256=sha256(Path(__file__)),
        artifact_sha256={p:sha256(out/p) for p in ['summary.json','protocol.json','index.json','evidence_index.json',
            'validation_predictions.csv','comparison.png']})
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),parent_weights_identical=checks['control_weights_identical_to_parent'],
        validation_references=112,unknown_manual_form_references=len(absent))))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
