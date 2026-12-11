"""Two prespecified form representations; seven TRAIN-only held-subject folds."""
import csv,json,random,sys,time,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.features.invariant_form import encode_invariant_form,reset_window_derivative,InvariantFormScaler
from ai_fitness_coach.training.form_only import FormOnlyBagCNN
from ai_fitness_coach.inference.form_only import GroupedFormCheckpoint
from train_temporal import classification_metrics


class FormBags(Dataset):
    def __init__(self,rows,arrays,config,variant,*,training=False):
        self.rows=[r for r in rows if r['windows']];self.arrays=arrays;self.config=config;self.variant=variant;self.training=training;self.epoch=0
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];windows=row['windows'];limit=self.config['max_train_windows_per_bag']
        if self.training and len(windows)>limit:
            rng=np.random.default_rng(self.config['seed']+self.epoch*100003+i)
            windows=[windows[j] for j in sorted(rng.choice(len(windows),limit,replace=False))]
        parts=[self.arrays[row['feature_path']][w['window_start']:w['window_stop']] for w in windows]
        if self.variant=='invariant_form_cnn':parts=[reset_window_derivative(x) for x in parts]
        return torch.from_numpy(np.stack(parts)),row['class_index'],row['form_target'],row['bag_id']


def collate(items):
    return (torch.cat([r[0] for r in items]),torch.cat([torch.full((len(r[0]),),i,dtype=torch.long) for i,r in enumerate(items)]),
            torch.tensor([r[1] for r in items]),torch.tensor([r[2] for r in items]),[r[3] for r in items])


def train_only_inventory(index):
    validate_core_index(index)
    rows=[b for b in index['bags'] if b['partition']=='train'];records=[r for r in index['recordings'] if r['partition']=='train']
    if len({b['subject_id'] for b in rows})!=7 or len(records)!=86:raise ValueError('Expected original seven TRAIN source groups')
    if any(b['feature_path'] not in {r['feature_path'] for r in records} for b in rows):raise ValueError('Unmatched TRAIN record')
    return rows,records


def fold_partition(rows,heldout):
    if any(r['partition']!='train' for r in rows):raise ValueError('External validation/test reference in internal trial')
    fit=[r for r in rows if r['subject_id']!=heldout];held=[r for r in rows if r['subject_id']==heldout]
    if not fit or not held:raise ValueError('Missing fold')
    for key in ['subject_id','capture_group_id','source_sha256','physical_rep_id']:
        if {r[key] for r in fit}&{r[key] for r in held}:raise ValueError('Fold leakage')
    for exercise in sorted({r['exercise_id'] for r in rows}):
        if {r['form_target'] for r in fit if r['exercise_id']==exercise and r['windows']}!={0,1}:
            raise ValueError('Fold TRAIN lacks form labels')
    return fit,held


def fit_scaler(records,arrays,heldout,variant,clip):
    scaler=MaskedStandardizer(clip=clip) if variant=='raw_form_cnn' else InvariantFormScaler(clip=clip)
    fitted=[]
    for r in records:
        if r['partition']!='train':raise ValueError('No external coordinates in fold scaler')
        if r['subject_id']==heldout:continue
        scaler.fit_recording(arrays[r['feature_path']],partition='train');fitted.append(r['feature_path'])
    scaler.freeze();return scaler,fitted


def predict(model,loader,refs):
    result={};model.eval()
    with torch.inference_mode():
        for x,owners,classes,forms,ids in loader:
            logits=model.forward_bags(x,owners,classes)
            for i,key in enumerate(ids):result[key]=int(logits[i].argmax())
    return [dict(bag_id=r['bag_id'],heldout_subject=r['subject_id'],exercise_id=r['exercise_id'],truth_form=r['form_target'],
                 prediction=result.get(r['bag_id'],2),physical_rep_id=r['physical_rep_id'],source_path=r['source_path']) for r in refs]


def metrics(rows):
    y=[r['truth_form'] for r in rows];pred=[r['prediction'] for r in rows]
    return dict(reference_views=len(rows),unknown=sum(p==2 for p in pred),form=classification_metrics(y,pred,[0,1]),
                false_correct=sum(t==1 and p==0 for t,p in zip(y,pred)),incorrect_references=sum(t==1 for t in y))


def choose_candidate(results,settings):
    base=results['raw_form_cnn'];candidate=results['invariant_form_cnn'];checks={
        'pooled_macro_f1_gain':candidate['pooled']['form']['macro_f1']-base['pooled']['form']['macro_f1']>=settings['minimum_pooled_macro_f1_gain'],
        'equal_subject_macro_f1_gain':candidate['equal_subject_macro_f1']-base['equal_subject_macro_f1']>=settings['minimum_equal_subject_macro_f1_gain'],
        'false_correct_not_increased':candidate['pooled']['false_correct']<=base['pooled']['false_correct'],
        'E08_E09_not_worse':all(candidate['per_exercise'][e]['form']['macro_f1']>=base['per_exercise'][e]['form']['macro_f1'] for e in ['E08','E09'])}
    return dict(passed=all(checks.values()),checks=checks,next_stage_candidate='invariant_form_cnn' if all(checks.values()) else None)


def run():
    path=ROOT/'configs/invariant_form_trial.json';config=json.loads(path.read_text());index_path=ROOT/config['source_index'];index=json.loads(index_path.read_text())
    if sha256(index_path)!=config['source_index_sha256']:raise ValueError('Frozen source index changed')
    rows,records=train_only_inventory(index);groups=sorted({r['subject_id'] for r in rows})
    for g in groups:fold_partition(rows,g)
    for p,h in index['provenance_sha256'].items():
        if sha256(ROOT/p)!=h:raise ValueError('Source preparation dependency changed: '+p)
    if config['epochs']!=12 or config['validation_arrays_allowed'] is not False or config['test_arrays_allowed'] is not False or config['runtime_activation_allowed'] is not False:
        raise ValueError('Only frozen TRAIN grouped trial allowed')
    torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    raw={};geometry={};feature_hashes={}
    for r in records:
        p=r['feature_path']
        if r['partition']!='train' or sha256(ROOT/p)!=r['feature_sha256']:raise ValueError('Invalid TRAIN source')
        raw[p]=np.load(ROOT/p,mmap_mode='r',allow_pickle=False)
        geometry[p]=encode_invariant_form(raw[p],np.arange(len(raw[p]))/20)
        feature_hashes[p]=r['feature_sha256']
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8];out=ROOT/'results/grouped_form_trial'/run_id;out.mkdir(parents=True)
    (out/'protocol.json').write_bytes(path.read_bytes());(out/'source_index.json').write_bytes(index_path.read_bytes())
    files=['configs/invariant_form_trial.json','scripts/train_grouped_form_trial.py','scripts/train_temporal.py',
           'src/ai_fitness_coach/features/invariant_form.py','src/ai_fitness_coach/training/form_only.py',
           'src/ai_fitness_coach/inference/form_only.py','src/ai_fitness_coach/features/scaling.py',
           'src/ai_fitness_coach/data/repetition_core.py']
    provenance={p:sha256(ROOT/p) for p in files};results={};all_predictions=[];started=time.perf_counter()
    for variant in config['variants']:
        features=raw if variant=='raw_form_cnn' else geometry;dim=314 if variant=='raw_form_cnn' else 88;folds=[];variant_predictions=[]
        for number,heldout in enumerate(groups):
            fit,held=fold_partition(rows,heldout);seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            scaler,fitted=fit_scaler(records,features,heldout,variant,config['maximum_standardized_value'])
            arrays={p:scaler.transform(x) for p,x in features.items()};mc=dict(feature_dim=dim,projection_dim=config['projection_dim'],hidden_dim=config['hidden_dim'],dropout=config['dropout'])
            model=FormOnlyBagCNN(**mc);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
            dataset=FormBags(fit,arrays,config,variant,training=True);train=DataLoader(dataset,batch_size=config['batch_size'],shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(seed))
            hold_loader=DataLoader(FormBags(held,arrays,config,variant),batch_size=config['batch_size'],collate_fn=collate)
            counts=Counter(r['form_target'] for r in dataset.rows);weights=torch.tensor([len(dataset.rows)/(2*counts[label]) for label in [0,1]],dtype=torch.float32)
            history=[]
            for epoch in range(1,config['epochs']+1):
                dataset.epoch=epoch;model.train();losses=[]
                for x,owners,exercise,form,_ in train:
                    optimizer.zero_grad(set_to_none=True);logits=model.forward_bags(x,owners,exercise)
                    loss=torch.nn.functional.cross_entropy(logits,form,weight=weights);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
                history.append(dict(epoch=epoch,train_loss=float(np.mean(losses))))
            # No heldout inference has been used to select an epoch.
            directory=ROOT/'models/grouped_form_trial'/run_id/variant/('fold_'+str(number));directory.mkdir(parents=True);checkpoint=directory/'final.pt'
            meta=dict(schema='train_grouped_form_checkpoint_v1',variant=variant,model_config=mc,scaler=scaler.to_dict(),
                      heldout_subject=heldout,fit_subjects=[g for g in groups if g!=heldout],scaler_fit_recordings=fitted,
                      epoch=config['epochs'],checkpoint_rule=config['checkpoint_epoch'],output_unit=config['output_unit'],
                      trained_exercise_ids=index['supported_exercise_ids'],runtime_activation_allowed=False,
                      external_validation_evaluated=False,final_test_evaluated=False,source_domain='current_rgb_full_world',
                      source_index_sha256=sha256(index_path),provenance_sha256=provenance,run_id=run_id)
            torch.save(dict(metadata=meta,state_dict=model.state_dict()),checkpoint)
            checkpoint.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(checkpoint)),indent=2))
            restored=GroupedFormCheckpoint(checkpoint,allow_research=True);predictions=predict(restored.model,hold_loader,held)
            measure=metrics(predictions);variant_predictions.extend(predictions)
            fold=dict(heldout_subject=heldout,fit_subjects=meta['fit_subjects'],scaler_fit_recordings=fitted,metrics=measure,
                      checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(checkpoint),history=history,parameters=sum(p.numel() for p in model.parameters()))
            folds.append(fold);(out/(variant+'_folds.json')).write_text(json.dumps(folds,indent=2))
            print(variant,heldout,'form',round(measure['form']['accuracy'],4),'F1',round(measure['form']['macro_f1'],4),flush=True)
        results[variant]=dict(folds=folds,pooled=metrics(variant_predictions),equal_subject_macro_f1=float(np.mean([f['metrics']['form']['macro_f1'] for f in folds])),
                              equal_subject_accuracy=float(np.mean([f['metrics']['form']['accuracy'] for f in folds])),
                              per_exercise={e:metrics([r for r in variant_predictions if r['exercise_id']==e]) for e in index['supported_exercise_ids']})
        all_predictions.extend(dict(variant=variant,**r) for r in variant_predictions)
    with (out/'oof_predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_predictions[0]));writer.writeheader();writer.writerows(all_predictions)
    report=dict(run_id=run_id,status='completed_internal_train_groups_only',settings=config,results=results,selection=choose_candidate(results,config['selection']),
                source_index_sha256=sha256(index_path),source_index_snapshot=(out/'source_index.json').relative_to(ROOT).as_posix(),
                train_groups=groups,train_references=len(rows),source_records=len(records),model_fits=14,feature_sha256=feature_hashes,
                provenance_sha256=provenance,external_validation_arrays_opened=0,test_arrays_opened=0,runtime_activation_allowed=False,
                source_registry_sha256=sha256(ROOT/'results/source_model_registry.json'),elapsed_s=time.perf_counter()-started,
                environment=dict(torch=str(torch.__version__),numpy=np.__version__,device='cpu',threads=config['cpu_threads']),limits=config['constraints'])
    (out/'summary.json').write_text(json.dumps(report,indent=2));(out.parent/'latest.json').write_text(json.dumps(dict(run_id=run_id,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2))
    print('COMPLETE',run_id,report['selection'],flush=True)


if __name__=='__main__':run()
