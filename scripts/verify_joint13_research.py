"""TRAIN-only assembly, normalization, checkpoint and closed-gate replay."""
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.training import CATALOG_IDS,require_full_runtime_checkpoint
from ai_fitness_coach.data.groups import require_approved_split
from ai_fitness_coach.data.joint_research import validate_joint_research,potential_alias_crossings
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.joint_research import JointResearchCheckpoint
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from ai_fitness_coach.training.bags import TemporalBagNet


def verify(path):
    s=json.loads(path.read_text());out=path.parent;index=json.loads((ROOT/s['training_index_path']).read_text());config=json.loads((out/'protocol.json').read_text());checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise ValueError('Failed '+name)
    domains=validate_joint_research(index)
    check('frozen_index',sha256(ROOT/s['training_index_path'])==s['index_sha256'])
    check('frozen_protocol',sha256(out/'protocol.json')==sha256(ROOT/'configs/joint13_research.json'))
    check('code_provenance',all(sha256(ROOT/p)==h for p,h in s['provenance_sha256'].items()))
    check('parent_indices',all(sha256(ROOT/p)==h for p,h in index['parent_index_sha256'].items()))
    expected=[]
    for source,p in config['source_indices'].items():
        parent=json.loads((ROOT/p).read_text())
        expected.extend(dict(r,source_domain=parent['source_domain']) for r in parent['recordings'] if r['partition']=='train')
    check('exact_original_train_inventory',expected==index['recordings'] and len(expected)==863)
    check('source_counts',dict(Counter(r['source_id'] for r in expected))==s['recordings_by_source']=={'seven':750,'rehab24':86,'rehab26':27})
    raw={};scaler=MaskedStandardizer();by_path={b['feature_path']:b for b in index['bags']}
    for r in index['recordings']:
        p=r['feature_path'];check('feature_'+str(len(raw)),sha256(ROOT/p)==r['feature_sha256'])
        x=np.load(ROOT/p,mmap_mode='r',allow_pickle=False)
        if x.shape!=(r['frames'],314) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Invalid source features')
        raw[p]=x;scaler.fit_recording(x,partition='train');expected_windows=[]
        length=index['settings']['window_frames'];stride=index['settings']['stride_frames']
        for a in range(0,len(x)-length+1,stride):
            piece=x[a:a+length]
            if piece[:,313].mean()>=index['settings']['minimum_normalized_fraction'] and piece[:,132:165].mean()>=index['settings']['minimum_mean_joint_fraction']:
                expected_windows.append(dict(window_start=a,window_stop=a+length))
        if by_path[p]['windows']!=expected_windows:raise ValueError('Full recording windows differ')
    scaler.freeze();model=JointResearchCheckpoint(ROOT/s['checkpoint'],allow_research=True)
    check('checkpoint_hash',sha256(ROOT/s['checkpoint'])==s['checkpoint_sha256'])
    check('unique_train_scaler',scaler.to_dict()==model.metadata['scaler'])
    check('all13_usable_train_classes',set(b['exercise_id'] for b in index['bags'] if b['windows'])==set(CATALOG_IDS))
    check('domain_class_coverage',domains==s['training_domains_by_exercise']==model.metadata['training_domains_by_exercise'])
    check('E13_current_domain_gap_explicit',domains['E13']==['rehab26_legacy_estimated_world'])
    check('usable_recordings',sum(bool(b['windows']) for b in index['bags'])==s['usable_training_recordings']==860)
    check('source_label_unit_no_form',all(b['form_target']==-1 for b in index['bags']) and model.metadata['form_trained_exercise_ids']==[])
    torch.set_num_threads(2);torch.manual_seed(config['seed']);initial=TemporalBagNet(**model.metadata['model_config'])
    check('form_parameters_stayed_initial',all(torch.equal(value,model.model.state_dict()[key]) for key,value in initial.state_dict().items() if key.startswith(('form_head.','exercise_embedding.'))))
    for exercise in CATALOG_IDS:
        bag=next(b for b in index['bags'] if b['exercise_id']==exercise and b['windows']);windows=bag['windows'][:2]
        x=np.stack([raw[bag['feature_path']][w['window_start']:w['window_stop']] for w in windows])
        result=model.predict_recording(x,source_domain=bag['source_domain'])
        check('shape_no_form_'+exercise,result['exercise_probabilities'].shape==(13,) and np.isfinite(result['exercise_probabilities']).all() and np.isclose(result['exercise_probabilities'].sum(),1) and result['form_probabilities'] is None)
    check('fixed_epoch_no_holdout_selection',len(s['history'])==12 and model.metadata['epoch']==12 and all(set(h)=={'epoch','train_recognition_loss'} for h in s['history']))
    check('no_validation_test_form_runtime',not s['validation_evaluated'] and not s['final_test_evaluated'] and not s['form_training_performed'] and not s['runtime_activation_allowed'] and s['opened_validation_coordinate_arrays']==s['opened_test_coordinate_arrays']==0)
    with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as stream:pairs=potential_alias_crossings(list(csv.DictReader(stream)))
    check('possible_aliases_not_assertions',pairs==json.loads((out/'potential_alias_pairs.json').read_text()) and len(pairs)==50 and all(p['identity_status']=='unresolved_possible_pair_not_asserted' for p in pairs))
    check('possible_cross_partition_aliases',sum(p['cross_partition_if_same_person'] for p in pairs)==s['possible_cross_partition_alias_pairs'])
    for name,call in [('live_loader',lambda:JointResearchCheckpoint(ROOT/s['checkpoint'])),('old_bag_loader',lambda:TemporalBagCheckpoint(ROOT/s['checkpoint'],allow_incomplete_research=True)),
                      ('full_runtime',lambda:require_full_runtime_checkpoint(model.metadata)),('split_approval',lambda:require_approved_split(index))]:
        try:call()
        except ValueError:check(name+'_rejects',True)
        else:check(name+'_rejects',False)
    check('registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==s['source_registry_sha256'])
    report=dict(passed=all(checks.values()),checks=checks,train_records_replayed=863,all13_tensor_checks=13,validation_arrays_opened=0,test_arrays_opened=0,
                accuracy_evaluated=False,verifier_sha256=sha256(Path(__file__)),summary_sha256=sha256(path))
    (out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();verify(args.summary)
