"""Reload all TRAIN-group models and independently replay folds/scalers/OOF."""
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.invariant_form import encode_invariant_form,InvariantFormScaler
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.inference.form_only import GroupedFormCheckpoint
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_grouped_form_trial import train_only_inventory,fold_partition,FormBags,collate,metrics,choose_candidate


def verify(path):
    summary=json.loads(path.read_text());out=path.parent;config=summary['settings'];index=json.loads((ROOT/summary['source_index_snapshot']).read_text())
    rows,records=train_only_inventory(index);checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok:raise ValueError('Failed '+name)
    check('frozen_index',sha256(ROOT/summary['source_index_snapshot'])==config['source_index_sha256']==summary['source_index_sha256'])
    check('frozen_protocol',sha256(out/'protocol.json')==sha256(ROOT/'configs/invariant_form_trial.json'))
    check('code_provenance',all(sha256(ROOT/p)==h for p,h in summary['provenance_sha256'].items()))
    check('only_train_features',set(summary['feature_sha256'])=={r['feature_path'] for r in records} and len(records)==86)
    check('external_validation_test_runtime_closed',summary['external_validation_arrays_opened']==0 and summary['test_arrays_opened']==0 and summary['runtime_activation_allowed'] is False)
    groups=sorted({r['subject_id'] for r in rows});check('seven_original_train_groups',groups==summary['train_groups'] and len(groups)==7)
    raw={};geometry={}
    for r in records:
        check('feature_'+str(len(raw)),sha256(ROOT/r['feature_path'])==r['feature_sha256'])
        x=np.load(ROOT/r['feature_path'],mmap_mode='r',allow_pickle=False);raw[r['feature_path']]=x
        geometry[r['feature_path']]=encode_invariant_form(x,np.arange(len(x))/20)
    with (out/'oof_predictions.csv').open(newline='') as stream:csv_rows=list(csv.DictReader(stream))
    torch.set_num_threads(2);baselines={};reload_count=0
    for variant,result in summary['results'].items():
        features=raw if variant=='raw_form_cnn' else geometry;all_expected=[];macro_f1=[];accuracy=[];baseline_rows=[]
        for fold in result['folds']:
            heldout=fold['heldout_subject'];fit,held=fold_partition(rows,heldout)
            fit_records=[r for r in records if r['subject_id']!=heldout];fit_paths=[r['feature_path'] for r in fit_records]
            check(variant+'_'+heldout+'_record_groups',fold['scaler_fit_recordings']==fit_paths and {r['subject_id'] for r in fit_records}==set(fold['fit_subjects']) and heldout not in fold['fit_subjects'])
            scaler=MaskedStandardizer(clip=config['maximum_standardized_value']) if variant=='raw_form_cnn' else InvariantFormScaler(config['maximum_standardized_value'])
            for r in fit_records:scaler.fit_recording(features[r['feature_path']],partition='train')
            scaler.freeze();arrays={p:scaler.transform(x) for p,x in features.items()}
            model=GroupedFormCheckpoint(ROOT/fold['checkpoint'],allow_research=True);reload_count+=1
            check(variant+'_'+heldout+'_scaler',model.metadata['scaler']==scaler.to_dict())
            check(variant+'_'+heldout+'_hash',sha256(ROOT/fold['checkpoint'])==fold['checkpoint_sha256'])
            check(variant+'_'+heldout+'_fixed_epoch',model.metadata['epoch']==12 and len(fold['history'])==12 and all(set(h)=={'epoch','train_loss'} for h in fold['history']))
            loader=DataLoader(FormBags(held,arrays,config,variant),batch_size=32,collate_fn=collate);predicted={}
            with torch.inference_mode():
                for x,owners,exercise,form,ids in loader:
                    logits=model.model.forward_bags(x,owners,exercise)
                    for i,key in enumerate(ids):predicted[key]=int(logits[i].argmax())
            expected=[dict(bag_id=b['bag_id'],heldout_subject=b['subject_id'],exercise_id=b['exercise_id'],truth_form=b['form_target'],prediction=predicted.get(b['bag_id'],2),physical_rep_id=b['physical_rep_id'],source_path=b['source_path']) for b in held]
            measured=metrics(expected);check(variant+'_'+heldout+'_metrics',measured==fold['metrics'])
            all_expected.extend(expected);macro_f1.append(measured['form']['macro_f1']);accuracy.append(measured['form']['accuracy'])
            for b in held:
                counts=Counter(r['form_target'] for r in fit if r['exercise_id']==b['exercise_id'] and r['windows'])
                majority=max([0,1],key=lambda k:counts[k]);baseline_rows.append(dict(bag_id=b['bag_id'],truth_form=b['form_target'],prediction=majority))
            try:GroupedFormCheckpoint(ROOT/fold['checkpoint'])
            except ValueError:check(variant+'_'+heldout+'_live_rejected',True)
            else:check(variant+'_'+heldout+'_live_rejected',False)
            try:TemporalBagCheckpoint(ROOT/fold['checkpoint'],allow_incomplete_research=True)
            except ValueError:check(variant+'_'+heldout+'_old_loader_rejected',True)
            else:check(variant+'_'+heldout+'_old_loader_rejected',False)
        check(variant+'_all_oof_rows',len(all_expected)==1448 and len({r['bag_id'] for r in all_expected})==1448
              and [{k:str(v) for k,v in dict(variant=variant,**r).items()} for r in all_expected]==[r for r in csv_rows if r['variant']==variant])
        check(variant+'_pooled',metrics(all_expected)==result['pooled'])
        check(variant+'_equal_subject',float(np.mean(macro_f1))==result['equal_subject_macro_f1'] and float(np.mean(accuracy))==result['equal_subject_accuracy'])
        check(variant+'_all_unknown_retained',sum(r['prediction']==2 for r in all_expected)==42)
        check(variant+'_per_exercise',all(metrics([r for r in all_expected if r['exercise_id']==e])==cell for e,cell in result['per_exercise'].items()))
        baselines[variant]=dict(known_manual_exercise_fold_train_majority=metrics(baseline_rows),unit='All 1448 references, no pose requirement')
    check('fourteen_fixed_fits',reload_count==summary['model_fits']==14)
    check('candidate_gate_reproduced',choose_candidate(summary['results'],config['selection'])==summary['selection'])
    check('registry_unchanged',sha256(ROOT/'results/source_model_registry.json')==summary['source_registry_sha256'])
    report=dict(passed=all(checks.values()),checks=checks,model_reloads=reload_count,oof_reference_views=1448,unknown_reference_views=42,
                external_validation_arrays_opened=0,test_arrays_opened=0,baselines=baselines,verifier_sha256=sha256(Path(__file__)),summary_sha256=sha256(path))
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args();verify(args.summary)
