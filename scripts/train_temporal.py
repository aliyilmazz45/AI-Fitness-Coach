"""Reproducible train/validation comparison; never opens final test features."""
import argparse,csv,hashlib,json,os,platform,random,sys,time,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
import sklearn
from ai_fitness_coach.data.training import validate_training_index,CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.models import TemporalExerciseNet
from ai_fitness_coach.inference.temporal import TemporalCheckpoint


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def classification_metrics(truth,prediction,labels):
    p,r,f,s=precision_recall_fscore_support(truth,prediction,labels=labels,zero_division=0)
    cm_labels=sorted(set(labels)|set(truth)|set(prediction))
    return dict(accuracy=float(accuracy_score(truth,prediction)),macro_f1=float(np.mean(f)),
                per_class={str(label):dict(precision=float(p[i]),recall=float(r[i]),f1=float(f[i]),support=int(s[i])) for i,label in enumerate(labels)},
                confusion_matrix=confusion_matrix(truth,prediction,labels=cm_labels).tolist(),confusion_labels=cm_labels)


class Windows(Dataset):
    def __init__(self,rows,arrays):self.rows=rows;self.arrays=arrays
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        x=self.arrays[row['feature_path']][row['window_start']:row['window_stop']]
        return torch.from_numpy(x.copy()),row['class_index'],row['form_target']


def evaluate(model,loader,supported,references):
    truth=[];prediction=[];forms=[];manual=[];automatic=[]
    class_prob=[];manual_prob=[];auto_prob=[]
    model.eval()
    with torch.inference_mode():
        for x,y,f in loader:
            latent=model.encode(x);logits,form_manual=model.heads(latent,y);_,form_auto=model.heads(latent)
            truth.extend(y.tolist());prediction.extend(logits.argmax(1).tolist())
            forms.extend(f.tolist());manual.extend(form_manual.argmax(1).tolist());automatic.extend(form_auto.argmax(1).tolist())
            class_prob.extend(logits.softmax(1).tolist());manual_prob.extend(form_manual.softmax(1).tolist());auto_prob.extend(form_auto.softmax(1).tolist())
    valid=[i for i,f in enumerate(forms) if f>=0]
    manual_metrics=classification_metrics([forms[i] for i in valid],[manual[i] for i in valid],[0,1]) if valid else None
    grouped={}
    for i,row in enumerate(loader.dataset.rows):
        grouped.setdefault((row['source_path'],row['physical_rep_id']),[]).append(i)
    ref_truth=[];ref_pred=[];ref_form=[];ref_manual=[];ref_auto=[];covered=0
    for ref in references:
        indices=grouped.get((ref['source_path'],ref['physical_rep_id']),[])
        ref_truth.append(ref['class_index']);ref_form.append(ref['form_target'])
        if not indices:
            ref_pred.append(13);ref_manual.append(2);ref_auto.append(2)
        else:
            covered+=1
            ref_pred.append(int(np.argmax(np.mean([class_prob[i] for i in indices],axis=0))))
            ref_manual.append(int(np.argmax(np.mean([manual_prob[i] for i in indices],axis=0))))
            ref_auto.append(int(np.argmax(np.mean([auto_prob[i] for i in indices],axis=0))))
    form_indices=[i for i,f in enumerate(ref_form) if f>=0]
    all_reference_views=dict(reference_views=len(references),covered_reference_views=covered,coverage=covered/len(references),
        recognition=classification_metrics(ref_truth,ref_pred,supported),
        manual_form=classification_metrics([ref_form[i] for i in form_indices],[ref_manual[i] for i in form_indices],[0,1]) if form_indices else None,
        joint_auto_exercise_and_form_accuracy=sum(ref_pred[i]==ref_truth[i] and ref_auto[i]==ref_form[i] for i in form_indices)/len(form_indices) if form_indices else None,
        unknown_exercise_prediction_index=13,unknown_form_prediction_index=2)
    return dict(all_reference_views=all_reference_views,recognition_supported=classification_metrics(truth,prediction,supported),
        recognition_all13=classification_metrics(truth,prediction,list(range(13))),
        manual_form=manual_metrics,form_evaluation_condition='known_exercise',
        joint_auto_exercise_and_form_accuracy=sum(prediction[i]==truth[i] and automatic[i]==forms[i] for i in valid)/len(valid) if valid else None,
        true_supported_exercise_ids=[CATALOG_IDS[i] for i in supported],window_count=len(truth),
        unsupported_exercise_predictions=sum(p not in supported for p in prediction))


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=Path,default=ROOT/'results/temporal_preparation/latest.json')
    parser.add_argument('--protocol',choices=['rehab26_pilot','full_13'],default='rehab26_pilot')
    parser.add_argument('--approval',type=Path);args=parser.parse_args()
    index=json.loads(args.index.read_text(encoding='utf-8'));config=index['settings']
    approval=json.loads(args.approval.read_text()) if args.approval else None
    validate_training_index(index,args.protocol,approval)
    for path,digest in index['provenance_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Feature/index dependency changed: '+path)
    torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler=MaskedStandardizer(clip=config['max_standardized_value'])
    raw={};rows=index['windows']
    # Unique recording-level fitting, not duplicated overlapping windows.
    for record in index['recordings']:
        path=record['feature_path']
        if path in raw:raise ValueError('Duplicate feature recording')
        if sha(ROOT/path)!=record['feature_sha256']:raise ValueError('Feature file changed')
        x=np.load(ROOT/path,mmap_mode='r',allow_pickle=False);raw[path]=x
        if record['partition']=='train':scaler.fit_recording(x,partition='train')
        elif record['partition']!='validation':raise ValueError('Test recording load forbidden')
    scaler.freeze();arrays={p:scaler.transform(x) for p,x in raw.items()};del raw
    by_part={p:[r for r in rows if r['partition']==p] for p in ['train','validation']}
    supported=[CATALOG_IDS.index(e) for e in index['supported_exercise_ids']]
    validation_refs=[r for r in index['reference_views'] if r['partition']=='validation']
    class_counts=Counter(r['class_index'] for r in by_part['train']);form_counts=Counter(r['form_target'] for r in by_part['train'] if r['form_target']>=0)
    form_coverage=[e for e in index['supported_exercise_ids']
        if {r['form_target'] for r in by_part['train'] if r['exercise_id']==e and r['form_target']>=0}=={0,1}]
    class_weights=torch.zeros(13);form_weights=torch.zeros(2)
    for c,n in class_counts.items():class_weights[c]=len(by_part['train'])/(len(class_counts)*n)
    for c,n in form_counts.items():form_weights[c]=sum(form_counts.values())/(len(form_counts)*n)
    class_loss=nn.CrossEntropyLoss(weight=class_weights);form_loss=nn.CrossEntropyLoss(weight=form_weights)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/temporal_training'/run_id;out.mkdir(parents=True,exist_ok=False)
    model_root=ROOT/'models/temporal'/run_id;model_root.mkdir(parents=True,exist_ok=False)
    provenance={p:sha(ROOT/p) for p in ['scripts/train_temporal.py','src/ai_fitness_coach/training/models.py',
        'src/ai_fitness_coach/features/scaling.py','src/ai_fitness_coach/inference/temporal.py','src/ai_fitness_coach/data/training.py']}
    environment=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),numpy=np.__version__,
                     sklearn=sklearn.__version__,cuda_available=torch.cuda.is_available(),used_device='cpu',cpu_threads=config['cpu_threads'])
    (out/'config.json').write_text(json.dumps(dict(settings=config,environment=environment,index_sha256=sha(args.index),provenance_sha256=provenance),indent=2))
    results={}
    for architecture in config['architectures']:
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        model_config=dict(architecture=architecture,feature_dim=314,num_classes=13,
            projection_dim=config['projection_dim'],hidden_dim=config['hidden_dim'],dropout=config['dropout'])
        model=TemporalExerciseNet(**model_config)
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        generator=torch.Generator().manual_seed(config['seed'])
        train_loader=DataLoader(Windows(by_part['train'],arrays),batch_size=config['batch_size'],shuffle=True,num_workers=0,generator=generator)
        val_loader=DataLoader(Windows(by_part['validation'],arrays),batch_size=config['batch_size'],shuffle=False,num_workers=0)
        directory=model_root/architecture;directory.mkdir();checkpoint=directory/'best.pt'
        history=[];best=-float('inf');stale=0;started=time.perf_counter()
        for epoch in range(1,config['max_epochs']+1):
            model.train();total_loss=0.;batches=0
            for x,y,f in train_loader:
                optimizer.zero_grad(set_to_none=True);logits,form=model(x,y)
                loss=class_loss(logits,y);valid=f>=0
                if valid.any():loss=loss+config['form_loss_weight']*form_loss(form[valid],f[valid])
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                total_loss+=float(loss.detach());batches+=1
            metrics=evaluate(model,val_loader,supported,validation_refs)
            primary=metrics['all_reference_views']
            score=primary['recognition']['macro_f1']+.3*(primary['manual_form']['macro_f1'] if primary['manual_form'] else 0.)
            record=dict(epoch=epoch,train_loss=total_loss/max(1,batches),selection_score=score,validation=metrics,
                        elapsed_s=time.perf_counter()-started)
            history.append(record)
            if score>best+config['minimum_selection_improvement']:
                best=score;stale=0
                metadata=dict(schema='temporal_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),
                    trained_exercise_ids=index['supported_exercise_ids'],feature_schema='world_torso_v1',feature_dim=314,
                    form_trained_exercise_ids=form_coverage,
                    form_supervision='weak_parent_repetition_labels_on_contained_windows',
                    form_output_unit='window_score_requires_repetition_aggregation',
                    source_domain=index['source_domain'],window_frames=config['window_frames'],target_hz=config['target_hz'],
                    coordinate_space='world_xyz',feature_config=index['feature_config'],training_environment=environment,
                    model_config=model_config,scaler=scaler.to_dict(),runtime_activation_allowed=False,
                    protocol=args.protocol,final_test_evaluated=False,epoch=epoch,seed=config['seed'],run_id=run_id,
                    form_labels=['correct','incorrect'],form_condition='known_exercise_or_predicted_exercise',
                    index_sha256=sha(args.index),provenance_sha256=provenance,validation=metrics)
                partial=checkpoint.with_suffix('.partial');torch.save(dict(state_dict=model.state_dict(),metadata=metadata),partial);partial.replace(checkpoint)
                sidecar=dict(metadata,checkpoint_sha256=sha(checkpoint));temp=directory/'metadata.partial'
                temp.write_text(json.dumps(sidecar,indent=2));temp.replace(checkpoint.with_suffix('.metadata.json'))
            else:stale+=1
            (out/(architecture+'_history.json')).write_text(json.dumps(history,indent=2))
            print(architecture,'EPOCH',epoch,'loss',round(record['train_loss'],4),'recognition_f1',round(metrics['recognition_supported']['macro_f1'],4),
                  'manual_form_f1',round(metrics['manual_form']['macro_f1'],4) if metrics['manual_form'] else None,flush=True)
            if stale>=config['early_stopping_patience']:break
        # Required reload-and-evaluate uses validation only; final test remains closed.
        restored=TemporalCheckpoint(checkpoint,allow_incomplete_research=True)
        replay=evaluate(restored.model,val_loader,supported,validation_refs)
        if replay!=restored.metadata['validation']:raise ValueError('Reloaded checkpoint does not reproduce validation')
        probe=next(iter(val_loader))[0][:1]
        with torch.inference_mode():
            for _ in range(5):restored.model(probe)
            timings=[]
            for _ in range(50):
                before=time.perf_counter();restored.model(probe);timings.append((time.perf_counter()-before)*1000)
        results[architecture]=dict(best_epoch=restored.metadata['epoch'],selection_score=best,validation=replay,
            checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(checkpoint),
            parameters=sum(p.numel() for p in model.parameters()),epochs_run=len(history),elapsed_s=time.perf_counter()-started,
            cpu_forward_only_p50_ms=float(np.median(timings)),cpu_forward_only_p95_ms=float(np.percentile(timings,95)),
            checkpoint_reload_reproduced=True)
        (out/'partial_summary.json').write_text(json.dumps(results,indent=2))
    best_arch=max(results,key=lambda a:(results[a]['selection_score'],-results[a]['cpu_forward_only_p95_ms']))
    report=dict(run_id=run_id,protocol=args.protocol,status='completed_source_local_pilot_not_full13',results=results,
        selected_architecture=best_arch,trained_exercise_ids=index['supported_exercise_ids'],required_exercise_ids=list(CATALOG_IDS),
        form_trained_exercise_ids=form_coverage,
        class_schema_num_classes=13,opened_test_arrays=0,test_evaluation_performed=False,runtime_activation_allowed=False,
        subject_roles=index['subject_roles'],train_windows=len(by_part['train']),validation_windows=len(by_part['validation']),
        environment=environment,index_sha256=sha(args.index),provenance_sha256=provenance,
        limits=index['limits']+['Selection includes known-manual-exercise binary form F1, not anatomical error localization',
            'Legacy source world domain is not validated live RGB pose; no runtime activation',
            'CPU timing is model forward only, not camera FPS or end-to-end latency'])
    data=json.dumps(report,indent=2);(out/'summary.json').write_text(data)
    latest=ROOT/'results/temporal_training/latest.json';temp=latest.with_suffix('.partial');temp.write_text(data);temp.replace(latest)
    print('COMPLETE',run_id,'SELECTED',best_arch,flush=True)


if __name__=='__main__':run()
