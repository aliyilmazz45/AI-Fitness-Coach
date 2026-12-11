"""Independently reload core trials, scaler, CSV, subgroup metrics and guards."""
import argparse,copy,csv,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.repetition_core import RepetitionCoreCheckpoint,OUTPUT_UNIT,CORE_IDS
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_rehab24_cores import validate_protocol
from train_temporal_bags import Bags,collate
from train_temporal import classification_metrics


def verify(path):
    summary=json.loads(path.read_text());out=path.parent;index=json.loads((ROOT/summary['index_path']).read_text())
    protocol=json.loads((out/'protocol.json').read_text());checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise ValueError('Failed '+name)
    validate_core_index(index);validate_protocol(protocol,index)
    check('frozen_index',sha256(ROOT/summary['index_path'])==summary['index_sha256']==protocol['index_sha256'])
    check('frozen_protocol',sha256(out/'protocol.json')==sha256(ROOT/'configs/rehab24_core_training.json'))
    prep=json.loads((out/'preparation_verification.json').read_text())
    check('preparation_verified',prep['passed'] and prep['index_sha256']==summary['index_sha256'] and prep['windows_replayed']==4794)
    check('code_provenance',all(sha256(ROOT/p)==h for p,h in summary['provenance_sha256'].items()))
    check('input_provenance',all(sha256(ROOT/p)==h for p,h in index['provenance_sha256'].items()))
    check('closed_test_runtime_exact_bounds',summary['opened_test_arrays']==0 and summary['final_test_evaluated'] is False
          and summary['runtime_activation_allowed'] is False and summary['exact_repetition_boundaries_verified'] is False)
    check('registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==summary['source_registry_sha256'])
    scaler=MaskedStandardizer(clip=index['settings']['max_standardized_value']);raw={};train_paths=[]
    # Validation must precede all coordinate opens.
    for rec in index['recordings']:
        check('feature_'+str(len(raw)),sha256(ROOT/rec['feature_path'])==rec['feature_sha256'])
        x=np.load(ROOT/rec['feature_path'],mmap_mode='r',allow_pickle=False)
        if x.shape!=(rec['frames'],314) or x.dtype!=np.float32:raise ValueError('Feature shape/dtype changed')
        raw[rec['feature_path']]=x
        if rec['partition']=='train':scaler.fit_recording(x,partition='train');train_paths.append(rec['feature_path'])
    scaler.freeze();arrays={p:scaler.transform(x) for p,x in raw.items()}
    check('unique_train_scaler',len(train_paths)==len(set(train_paths))==86)
    refs=[b for b in index['bags'] if b['partition']=='validation'];train_refs=[b for b in index['bags'] if b['partition']=='train']
    check('full_reference_denominators',len(refs)==466 and len(train_refs)==1448 and sum(not b['windows'] for b in refs)==6)
    loader=DataLoader(Bags(refs,arrays,index['settings']),batch_size=index['settings']['batch_size'],collate_fn=collate)
    with (out/'validation_predictions.csv').open(newline='') as stream:csv_rows=list(csv.DictReader(stream))
    analysis={};torch.set_num_threads(index['settings']['cpu_threads'])
    for arch,res in summary['results'].items():
        checkpoint=ROOT/res['checkpoint'];model=RepetitionCoreCheckpoint(checkpoint,allow_research=True)
        check(arch+'_checkpoint_hash',sha256(checkpoint)==res['checkpoint_sha256'])
        check(arch+'_train_only_scaler',model.scaler.to_dict()==scaler.to_dict())
        check(arch+'_metadata',model.metadata['index_sha256']==summary['index_sha256'] and model.metadata['validation']==res['validation'])
        predictions={}
        with torch.inference_mode():
            for x,owners,y,f,ids in loader:
                logits,manual=model.model.forward_bags(x,owners,len(y),y,chunk_size=128)
                _,auto=model.model.forward_bags(x,owners,len(y),None,chunk_size=128)
                for i,key in enumerate(ids):predictions[key]=(int(logits[i].argmax()),int(manual[i].argmax()),int(auto[i].argmax()))
        expected=[]
        for b in refs:
            pred=predictions.get(b['bag_id'],(13,2,2))
            expected.append(dict(architecture=arch,bag_id=b['bag_id'],physical_rep_id=b['physical_rep_id'],exercise_id=b['exercise_id'],
                                 subject_id=b['subject_id'],camera=b['source_camera_view'],extra_person_flag=b['source_extra_person_flag'],
                                 truth_exercise=b['class_index'],truth_form=b['form_target'],covered=b['bag_id'] in predictions,
                                 predicted_exercise=pred[0],predicted_manual_form=pred[1],predicted_automatic_form=pred[2]))
        check(arch+'_all_csv_rows',len(expected)==466 and [{k:str(v) for k,v in r.items()} for r in expected]==[r for r in csv_rows if r['architecture']==arch])
        rec=classification_metrics([r['truth_exercise'] for r in expected],[r['predicted_exercise'] for r in expected],[CATALOG_IDS.index(e) for e in CORE_IDS])
        form=classification_metrics([r['truth_form'] for r in expected],[r['predicted_manual_form'] for r in expected],[0,1])
        joint=sum(r['truth_exercise']==r['predicted_exercise'] and r['truth_form']==r['predicted_automatic_form'] for r in expected)/len(expected)
        check(arch+'_all_metrics',rec==res['validation']['recognition'] and form==res['validation']['manual_form']
              and joint==res['validation']['joint_auto_exercise_and_form_accuracy'])
        check(arch+'_missing_unknown',all(r['predicted_exercise']==13 and r['predicted_manual_form']==2 for r in expected if not r['covered']))
        for key,cell in res['breakdown'].items():
            kind,value=key.split(':',1)
            group=[r for r in expected if (r['exercise_id'] if kind=='exercise' else str(r['extra_person_flag']) if kind=='extra_person_flag' else r['subject_id'])==value]
            measured=classification_metrics([r['truth_form'] for r in group],[r['predicted_manual_form'] for r in group],[0,1])
            if (cell['references']!=len(group) or cell['covered']!=sum(r['covered'] for r in group) or measured!=cell['manual_form']
                    or cell['recognition_accuracy']!=sum(r['truth_exercise']==r['predicted_exercise'] for r in group)/len(group)):
                raise ValueError('Subgroup replay differs')
        check(arch+'_exercise_flag_subject_breakdown',True)
        try:RepetitionCoreCheckpoint(checkpoint)
        except ValueError:check(arch+'_live_rejected',True)
        else:check(arch+'_live_rejected',False)
        try:TemporalBagCheckpoint(checkpoint,allow_incomplete_research=True)
        except ValueError:check(arch+'_old_loader_rejected',True)
        else:check(arch+'_old_loader_rejected',False)
        empty=np.empty((0,index['settings']['window_frames'],314),np.float32)
        check(arch+'_empty_inference_unknown',model.predict_core(empty,source_domain=index['source_domain'],output_unit=OUTPUT_UNIT)['form_probabilities'] is None)
        try:model.predict_core(empty,source_domain='legacy_rehab26_world',output_unit=OUTPUT_UNIT)
        except ValueError:check(arch+'_domain_rejected',True)
        else:check(arch+'_domain_rejected',False)
        check(arch+'_fixed_selection_score',res['selection_score']==rec['macro_f1']+.3*form['macro_f1'])
        # Reference-only majority baselines use TRAIN labels, not validation tuning.
        counts=Counter(b['form_target'] for b in train_refs if b['windows']);majority=max([0,1],key=lambda v:counts[v])
        per_ex={e:max([0,1],key=lambda v:sum(b['form_target']==v and bool(b['windows']) for b in train_refs if b['exercise_id']==e)) for e in CORE_IDS}
        analysis[arch]=dict(global_train_majority_form=classification_metrics([r['truth_form'] for r in expected],[majority]*len(expected),[0,1]),
                            manual_exercise_train_majority_form=classification_metrics([r['truth_form'] for r in expected],[per_ex[r['exercise_id']] for r in expected],[0,1]),
                            majority_baseline_unit='all_references_without_pose_requirement; known exercise for per-exercise baseline',
                            form_correct=sum(r['truth_form']==r['predicted_manual_form'] for r in expected),
                            recognition_correct=sum(r['truth_exercise']==r['predicted_exercise'] for r in expected),
                            false_correct=sum(r['truth_form']==1 and r['predicted_manual_form']==0 for r in expected),
                            incorrect_references=sum(r['truth_form']==1 for r in expected),
                            source_subjects=sorted({r['subject_id'] for r in expected}),
                            correlated_physical_repetitions=len({r['physical_rep_id'] for r in expected}))
    check('selected_by_fixed_validation_score',summary['selected_architecture']==max(summary['results'],key=lambda a:summary['results'][a]['selection_score']))
    result=dict(passed=all(checks.values()),checks=checks,validation_references=466,validation_physical_repetitions=233,
                unknown_references=6,opened_test_arrays=0,runtime_activated=False,analysis=analysis,
                verifier_sha256=sha256(Path(__file__)),summary_sha256=sha256(path))
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),analysis=analysis)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();verify(args.summary)
