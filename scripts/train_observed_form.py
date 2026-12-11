"""Paired source-video trial: all recognition windows, observed form pooling/loss."""
from pathlib import Path
import sys,json,csv,random,time,uuid
from datetime import datetime,timezone
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.form_observation import stable_chain_fractions
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.training.observed_form import ObservedFormBagNet,observed_bag_loss
from ai_fitness_coach.inference.observed_form import ObservedFormCheckpoint
from train_temporal import classification_metrics
from train_temporal_bags import Bags,load_arrays


class EvidenceBags(Bags):
    def __init__(self,rows,arrays,settings,masks,*,training=False):
        super().__init__(rows,arrays,settings,training=training);self.masks=masks

    def __getitem__(self,i):
        x,y,f,key=super().__getitem__(i);row=self.rows[i];indices=np.arange(len(row['windows']))
        limit=self.settings['max_train_windows_per_bag']
        if self.training and len(indices)>limit:
            rng=np.random.default_rng(self.settings['seed']+self.epoch*100003+i)
            indices=np.sort(rng.choice(len(indices),size=limit,replace=False))
        return x,y,f,key,torch.from_numpy(self.masks[key][indices])


def collate(items):
    return (torch.cat([r[0] for r in items]),
        torch.cat([torch.full((len(r[0]),),i,dtype=torch.long) for i,r in enumerate(items)]),
        torch.tensor([r[1] for r in items]),torch.tensor([r[2] for r in items]),
        [r[3] for r in items],torch.cat([r[4] for r in items]))


def evaluate(model,loader,references,supported,variant,chunk_size):
    result={};probabilities={};model.eval()
    with torch.inference_mode():
        for x,owners,y,f,ids,masks in loader:
            actual=None if variant=='control_all_windows' else masks
            logits,manual,available=model.forward_observed(x,owners,len(y),actual,y,chunk_size=chunk_size)
            _,automatic,auto_available=model.forward_observed(x,owners,len(y),actual,None,chunk_size=chunk_size)
            for i,key in enumerate(ids):
                result[key]=(int(logits[i].argmax()),int(manual[i].argmax()) if available[i] else 2,
                    int(automatic[i].argmax()) if auto_available[i] else 2)
                probabilities[key]=dict(exercise=logits[i].softmax(0).tolist(),
                    manual_form=manual[i].softmax(0).tolist() if available[i] else None,
                    automatic_form=automatic[i].softmax(0).tolist() if auto_available[i] else None)
    truth=[r['class_index'] for r in references];forms=[r['form_target'] for r in references]
    pred=[result.get(r['bag_id'],(13,2,2)) for r in references]
    valid=[i for i,f in enumerate(forms) if f>=0]
    metrics=dict(reference_bags=len(references),covered_bags=len(result),coverage=len(result)/len(references),
        recognition=classification_metrics(truth,[p[0] for p in pred],supported),
        manual_form=classification_metrics([forms[i] for i in valid],[pred[i][1] for i in valid],[0,1]) if valid else None,
        joint_auto_exercise_and_form_accuracy=sum(pred[i][0]==truth[i] and pred[i][2]==forms[i] for i in valid)/len(valid) if valid else None,
        unknown_class_index=13,unknown_form_index=2,unit_counts=dict(Counter(r['annotation_unit'] for r in references)))
    decisions=sum(pred[i][1]!=2 for i in valid);correct=sum(pred[i][1]==forms[i] for i in valid)
    approved=[i for i in valid if pred[i][1]==0];bad=[i for i in valid if forms[i]==1]
    availability=dict(form_decisions=decisions,form_reference_bags=len(valid),form_coverage=decisions/len(valid) if valid else None,
        classified_only_form_accuracy=correct/decisions if decisions else None,
        predicted_correct_precision=sum(forms[i]==0 for i in approved)/len(approved) if approved else None,
        false_correct_videos=sum(pred[i][1]==0 for i in bad),source_incorrect_videos=len(bad),
        false_correct_rate=sum(pred[i][1]==0 for i in bad)/len(bad) if bad else None)
    return metrics,availability,result,probabilities


def prepare_masks(index,settings,profiles):
    masks={};rows=[]
    for r in index['recordings']:
        if r['partition'] not in {'train','validation'}:raise ValueError('Final test feature access forbidden')
        if sha256(ROOT/r['feature_path'])!=r['feature_sha256']:raise ValueError('Feature changed')
    for b in index['bags']:
        raw=np.load(ROOT/b['feature_path'],mmap_mode='r',allow_pickle=False)
        matrix=np.zeros((len(b['windows']),13),bool)
        for eid in settings['observation_exercise_ids']:
            fraction,_=stable_chain_fractions(raw,profiles[eid],b['windows'])
            matrix[:,CATALOG_IDS.index(eid)]=fraction>=settings['minimum_same_chain_fraction']
        masks[b['bag_id']]=matrix
        rows.append(dict(bag_id=b['bag_id'],partition=b['partition'],exercise_id=b['exercise_id'],
            source_form_target=b['form_target'],window_masks=matrix.tolist(),recognition_windows=len(matrix),
            observed_form_windows=int(matrix[:,b['class_index']].sum())))
    return masks,rows


def run():
    settings_path=ROOT/'configs/observed_form_training.json';settings=json.loads(settings_path.read_text())
    parent_path=ROOT/settings['parent_summary'];parent=json.loads(parent_path.read_text())
    index_path=ROOT/parent['index_path'];index_bytes=index_path.read_bytes();index=json.loads(index_bytes)
    if sha256(index_path)!=parent['index_sha256']:raise ValueError('Frozen parent index changed')
    validate_bag_index(index)
    if index['protocol']!='seven_bag_pilot' or settings['architecture']!='gru':raise ValueError('Fixed Seven GRU protocol required')
    for p,d in {**index['provenance_sha256'],**parent['provenance_sha256']}.items():
        if sha256(ROOT/p)!=d:raise ValueError('Parent dependency changed: '+p)
    config=index['settings'];torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    profiles={p['id']:p for p in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/observed_form_training'/run_id;out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps(settings,indent=2));(out/'index.json').write_bytes(index_bytes)
    provenance={p:sha256(ROOT/p) for p in ['configs/observed_form_training.json','configs/exercises.json',
        'scripts/train_observed_form.py','src/ai_fitness_coach/training/observed_form.py',
        'src/ai_fitness_coach/inference/observed_form.py','src/ai_fitness_coach/data/form_observation.py']}
    started=time.perf_counter();masks,evidence=prepare_masks(index,settings,profiles)
    (out/'evidence_index.json').write_text(json.dumps(evidence,indent=2))
    scaler,arrays=load_arrays(index)
    by_part={p:[b for b in index['bags'] if b['partition']==p] for p in ['train','validation']}
    supported=[CATALOG_IDS.index(e) for e in index['supported_exercise_ids']]
    usable=[b for b in by_part['train'] if b['windows']]
    def weights(values,n):
        counts=Counter(values);return torch.tensor([len(values)/(n*counts[i]) if counts[i] else 0. for i in range(n)],dtype=torch.float32)
    class_weights=weights([b['class_index'] for b in usable],13)
    # Keep the parent loss weights in both arms: no second factor from reweighting.
    form_weights=weights([b['form_target'] for b in usable if b['form_target']>=0],2)
    observed_coverage=[e for e in index['supported_exercise_ids'] if {b['form_target'] for b in usable
        if b['exercise_id']==e and masks[b['bag_id']][:,b['class_index']].any()} >= {0,1}]
    if observed_coverage!=index['supported_exercise_ids']:raise ValueError('Missing both-label form training evidence for a source exercise')
    results={};all_predictions={};all_probabilities={}
    for variant in settings['variants']:
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        mc=dict(architecture='gru',feature_dim=314,num_classes=13,projection_dim=config['projection_dim'],
            hidden_dim=config['hidden_dim'],dropout=config['dropout'])
        model=ObservedFormBagNet(**mc);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        ds=EvidenceBags(by_part['train'],arrays,config,masks,training=True)
        train=DataLoader(ds,batch_size=config['batch_size'],shuffle=True,num_workers=0,collate_fn=collate,
            generator=torch.Generator().manual_seed(config['seed']))
        val=DataLoader(EvidenceBags(by_part['validation'],arrays,config,masks),batch_size=config['batch_size'],collate_fn=collate)
        directory=ROOT/'models/observed_form_bags'/run_id/variant;directory.mkdir(parents=True);path=directory/'best.pt'
        best=-float('inf');stale=0;history=[]
        for epoch in range(1,config['max_epochs']+1):
            ds.epoch=epoch;model.train();losses=[];form_video_exposures=0;exposures=Counter()
            for x,owners,y,f,ids,mask in train:
                optimizer.zero_grad(set_to_none=True)
                actual=None if variant=='control_all_windows' else mask
                logits,form,available=model.forward_observed(x,owners,len(y),actual,y)
                loss=observed_bag_loss(logits,form,y,f,available,form_weight=config['form_loss_weight'],
                    class_weights=class_weights,form_weights=form_weights)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                losses.append(float(loss.detach()));form_video_exposures+=int(available.sum())
                for label in f[available].tolist():exposures[str(label)]+=1
            metrics,availability,_,_=evaluate(model,val,by_part['validation'],supported,variant,config['evaluation_chunk_windows'])
            score=metrics['recognition']['macro_f1']+.3*metrics['manual_form']['macro_f1']
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),selection_score=score,validation=metrics,
                availability=availability,training_form_video_exposures=form_video_exposures,training_form_label_exposures=dict(exposures)))
            if score>best+config['minimum_selection_improvement']:
                best=score;stale=0
                meta=dict(schema='observed_form_bag_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,
                    catalog_ids=list(CATALOG_IDS),feature_schema='world_torso_v1',feature_dim=314,coordinate_space='world_xyz',
                    source_domain=index['source_domain'],variant=variant,output_unit='complete_source_video',
                    runtime_activation_allowed=False,final_test_evaluated=False,model_config=mc,scaler=scaler.to_dict(),
                    window_frames=config['window_frames'],target_hz=config['target_hz'],trained_exercise_ids=index['supported_exercise_ids'],
                    form_trained_exercise_ids=observed_coverage,observation_settings=settings,epoch=epoch,run_id=run_id,
                    seed=config['seed'],validation=metrics,availability=availability,provenance_sha256=provenance,
                    index_sha256=parent['index_sha256'],evidence_index_sha256=sha256(out/'evidence_index.json'))
                temp=path.with_suffix('.partial');torch.save(dict(state_dict=model.state_dict(),metadata=meta),temp);temp.replace(path)
                sidecar=dict(meta,checkpoint_sha256=sha256(path));temp=path.with_suffix('.metadata.partial')
                temp.write_text(json.dumps(sidecar,indent=2));temp.replace(path.with_suffix('.metadata.json'))
            else:stale+=1
            (out/(variant+'_history.json')).write_text(json.dumps(history,indent=2))
            print(variant,'epoch',epoch,'recognition',round(metrics['recognition']['accuracy'],4),
                'form all',round(metrics['manual_form']['accuracy'],4),'form coverage',round(availability['form_coverage'],4),flush=True)
            if stale>=config['early_stopping_patience']:break
        restored=ObservedFormCheckpoint(path,allow_research=True)
        metrics,availability,pred,prob=evaluate(restored.model,val,by_part['validation'],supported,variant,config['evaluation_chunk_windows'])
        if metrics!=restored.meta['validation'] or availability!=restored.meta['availability']:raise ValueError('Reload validation mismatch')
        results[variant]=dict(best_epoch=restored.meta['epoch'],epochs_run=len(history),selection_score=best,validation=metrics,
            availability=availability,checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(path),
            parameters=sum(p.numel() for p in model.parameters()),reload_reproduced=True)
        all_predictions[variant]=pred;all_probabilities[variant]=prob
    rows=[];common=[]
    for b in by_part['validation']:
        observable=bool(masks[b['bag_id']][:,b['class_index']].any())
        if observable:common.append(b)
        row=dict(bag_id=b['bag_id'],source_path=b['source_path'],exercise_id=b['exercise_id'],
            subject_group=b['subject_id'],reference_class=b['class_index'],reference_form=b['form_target'],
            source_observation_available=observable)
        for variant in results:
            pred=all_predictions[variant].get(b['bag_id'],(13,2,2));q=all_probabilities[variant].get(b['bag_id'],{})
            row[variant+'_exercise']=pred[0];row[variant+'_manual_form']=pred[1];row[variant+'_auto_form']=pred[2]
            row[variant+'_manual_confidence']=max(q['manual_form']) if q.get('manual_form') is not None else None
        rows.append(row)
    with (out/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    common_comparison={v:classification_metrics([b['form_target'] for b in common],
        [all_predictions[v].get(b['bag_id'],(13,2,2))[1] for b in common],[0,1]) for v in results}
    per_exercise={}
    for eid in index['supported_exercise_ids']:
        refs=[b for b in by_part['validation'] if b['exercise_id']==eid]
        per_exercise[eid]=dict(reference_videos=len(refs),observed_form_videos=sum(bool(masks[b['bag_id']][:,b['class_index']].any()) for b in refs),
            form={v:classification_metrics([b['form_target'] for b in refs],[all_predictions[v].get(b['bag_id'],(13,2,2))[1] for b in refs],[0,1]) for v in results})
    parent_reproduced=results['control_all_windows']['validation']==parent['results']['gru']['validation']
    evidence_counts={p:dict(reference_videos=len(by_part[p]),recognition_windows=sum(len(b['windows']) for b in by_part[p]),
        observed_form_windows=sum(int(masks[b['bag_id']][:,b['class_index']].sum()) for b in by_part[p]),
        observed_form_videos=sum(bool(masks[b['bag_id']][:,b['class_index']].any()) for b in by_part[p])) for p in by_part}
    report=dict(run_id=run_id,status='completed_observation_pooling_comparison_not_full13',settings=settings,training_settings=config,
        results=results,per_exercise=per_exercise,parent_run=parent['run_id'],parent_summary_sha256=sha256(parent_path),
        parent_control_validation_reproduced=parent_reproduced,common_observed_reference_videos=len(common),common_observed_subset=common_comparison,
        evidence_counts=evidence_counts,form_trained_exercise_ids=observed_coverage,
        selected_variant=max(results,key=lambda v:results[v]['selection_score']),
        index_path=(out/'index.json').relative_to(ROOT).as_posix(),index_sha256=parent['index_sha256'],
        evidence_index_sha256=sha256(out/'evidence_index.json'),provenance_sha256=provenance,
        elapsed_s=time.perf_counter()-started,environment=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,device='cpu'),
        final_test_evaluated=False,opened_test_arrays=0,runtime_activation_allowed=False,limits=settings['constraints'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for variant in results:
        history=json.loads((out/(variant+'_history.json')).read_text())
        axes[0].plot([h['epoch'] for h in history],[h['validation']['manual_form']['macro_f1'] for h in history],label=variant)
    labels=list(results);pos=np.arange(len(labels))
    axes[1].bar(pos-.18,[results[v]['validation']['manual_form']['accuracy'] for v in labels],.35,label='All-reference accuracy')
    axes[1].bar(pos+.18,[results[v]['availability']['form_coverage'] for v in labels],.35,label='Decision coverage')
    axes[1].set_xticks(pos,['Control','Observed form']);axes[0].set(xlabel='Epoch',ylabel='All-reference form Macro-F1')
    for ax in axes:ax.set_ylim(0,1);ax.legend(fontsize=7);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Source-local development validation; unknown stays in the denominator')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    temp=out.parent/'latest.partial';temp.write_text(json.dumps(report,indent=2));temp.replace(out.parent/'latest.json')
    print('COMPLETE',run_id,'parent replay',parent_reproduced,'selected',report['selected_variant'],flush=True)


if __name__=='__main__':run()
