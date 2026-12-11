"""Fixed six-movement conditional-core trial; source unit and test gates persist."""
import csv,json,platform,random,sys,time,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.repetition_core import validate_core_index
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.bags import TemporalBagNet,supervised_bag_loss
from ai_fitness_coach.inference.repetition_core import RepetitionCoreCheckpoint,CORE_IDS,OUTPUT_UNIT
from train_temporal_bags import Bags,collate,evaluate
from train_temporal import classification_metrics


def validate_protocol(protocol,index):
    validate_core_index(index)
    if (protocol.get('schema')!='rehab24_core_training_protocol_v1'
            or protocol.get('conditional_core_research_training_allowed') is not True
            or protocol.get('runtime_activation_allowed') is not False
            or protocol.get('final_test_evaluation_allowed') is not False
            or protocol.get('exact_repetition_boundaries_verified') is not False
            or protocol.get('output_unit')!=OUTPUT_UNIT
            or protocol.get('architectures')!=['gru','cnn']
            or protocol.get('inherit_frozen_training_settings') is not True
            or protocol.get('selection_metric')!='recognition_macro_f1_plus_0.3_all_reference_manual_form_macro_f1'
            or protocol.get('empty_validation_references')!='unknown_in_full_denominator'
            or protocol.get('source_extra_person_flags')!='retain_all_and_report_separately'
            or tuple(index['supported_exercise_ids'])!=CORE_IDS):
        raise ValueError('Explicit conditional-core research training protocol required')
    for partition in ['train','validation']:
        for exercise in CORE_IDS:
            targets={b['form_target'] for b in index['bags'] if b['partition']==partition and b['exercise_id']==exercise and b['windows']}
            if targets!={0,1}:raise ValueError('Both source form labels required in every class/fold')


def load_core_arrays(index):
    validate_core_index(index);scaler=MaskedStandardizer(clip=index['settings']['max_standardized_value']);raw={}
    for r in index['recordings']:
        path=r['feature_path']
        if sha256(ROOT/path)!=r['feature_sha256']:raise ValueError('Changed feature cache')
        x=np.load(ROOT/path,mmap_mode='r',allow_pickle=False)
        if x.shape!=(r['frames'],314) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Invalid feature cache')
        raw[path]=x
        if r['partition']=='train':scaler.fit_recording(x,partition='train')
    scaler.freeze()
    return scaler,{p:scaler.transform(x) for p,x in raw.items()}


def predict_rows(model,loader,references):
    predictions={};model.eval()
    with torch.inference_mode():
        for x,owners,y,f,ids in loader:
            logits,manual=model.forward_bags(x,owners,len(y),y,chunk_size=128)
            _,auto=model.forward_bags(x,owners,len(y),None,chunk_size=128)
            for i,key in enumerate(ids):predictions[key]=(int(logits[i].argmax()),int(manual[i].argmax()),int(auto[i].argmax()))
    return [dict(bag_id=b['bag_id'],physical_rep_id=b['physical_rep_id'],exercise_id=b['exercise_id'],
                 subject_id=b['subject_id'],camera=b['source_camera_view'],extra_person_flag=b['source_extra_person_flag'],
                 truth_exercise=b['class_index'],truth_form=b['form_target'],covered=b['bag_id'] in predictions,
                 predicted_exercise=predictions.get(b['bag_id'],(13,2,2))[0],
                 predicted_manual_form=predictions.get(b['bag_id'],(13,2,2))[1],
                 predicted_automatic_form=predictions.get(b['bag_id'],(13,2,2))[2]) for b in references]


def breakdown(rows):
    groups={**{'exercise:'+e:[r for r in rows if r['exercise_id']==e] for e in CORE_IDS},
            **{'extra_person_flag:'+str(i):[r for r in rows if r['extra_person_flag']==i] for i in range(4)},
            **{'subject:'+s:[r for r in rows if r['subject_id']==s] for s in sorted({r['subject_id'] for r in rows})}}
    return {key:dict(references=len(group),covered=sum(r['covered'] for r in group),
                     recognition_accuracy=sum(r['predicted_exercise']==r['truth_exercise'] for r in group)/len(group),
                     manual_form=classification_metrics([r['truth_form'] for r in group],[r['predicted_manual_form'] for r in group],[0,1]),
                     false_correct=sum(r['truth_form']==1 and r['predicted_manual_form']==0 for r in group),
                     incorrect_references=sum(r['truth_form']==1 for r in group)) for key,group in groups.items() if group}


def run():
    protocol_path=ROOT/'configs/rehab24_core_training.json';protocol=json.loads(protocol_path.read_text())
    path=ROOT/protocol['index_path'];index_bytes=path.read_bytes();index=json.loads(index_bytes);validate_protocol(protocol,index)
    if sha256(path)!=protocol['index_sha256']:raise ValueError('Frozen preparation index changed')
    verification=json.loads((ROOT/protocol['verification_path']).read_text())
    if not verification['passed'] or verification['index_sha256']!=sha256(path):raise ValueError('Preparation verification required')
    for p,h in {**index['provenance_sha256'],**index['feature_metadata_sha256'],**index['native_pose_sha256']}.items():
        if sha256(ROOT/p)!=h:raise ValueError('Changed preparation dependency: '+p)
    config=index['settings'];torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    scaler,arrays=load_core_arrays(index)
    by_part={p:[b for b in index['bags'] if b['partition']==p] for p in ['train','validation']}
    usable=[b for b in by_part['train'] if b['windows']];supported=[CATALOG_IDS.index(e) for e in CORE_IDS]
    def weights(values,n):
        counts=Counter(values);return torch.tensor([len(values)/(n*counts[i]) if counts[i] else 0. for i in range(n)],dtype=torch.float32)
    cw=weights([b['class_index'] for b in usable],13);fw=weights([b['form_target'] for b in usable],2)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/rehab24_core_training'/run_id;out.mkdir(parents=True);(out/'index.json').write_bytes(index_bytes)
    (out/'protocol.json').write_bytes(protocol_path.read_bytes())
    (out/'preparation_verification.json').write_bytes((ROOT/protocol['verification_path']).read_bytes())
    files=['configs/rehab24_core_training.json','scripts/train_rehab24_cores.py','scripts/train_temporal_bags.py',
           'scripts/train_temporal.py','src/ai_fitness_coach/data/repetition_core.py','src/ai_fitness_coach/data/bags.py',
           'src/ai_fitness_coach/training/bags.py','src/ai_fitness_coach/training/models.py',
           'src/ai_fitness_coach/inference/repetition_core.py','src/ai_fitness_coach/features/scaling.py']
    provenance={p:sha256(ROOT/p) for p in files}
    environment=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),device='cpu',threads=config['cpu_threads'])
    registry_hash=sha256(ROOT/'results/source_model_registry.json');results={};all_rows=[];started=time.perf_counter()
    for arch in protocol['architectures']:
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        mc=dict(architecture=arch,feature_dim=314,num_classes=13,projection_dim=config['projection_dim'],hidden_dim=config['hidden_dim'],dropout=config['dropout'])
        model=TemporalBagNet(**mc);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        dataset=Bags(by_part['train'],arrays,config,training=True)
        train=DataLoader(dataset,batch_size=config['batch_size'],shuffle=True,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(config['seed']))
        val=DataLoader(Bags(by_part['validation'],arrays,config),batch_size=config['batch_size'],collate_fn=collate)
        directory=ROOT/'models/rehab24_cores'/run_id/arch;directory.mkdir(parents=True);checkpoint=directory/'best.pt'
        best=-float('inf');stale=0;history=[]
        for epoch in range(1,config['max_epochs']+1):
            dataset.epoch=epoch;model.train();losses=[]
            for x,owners,y,f,_ in train:
                optimizer.zero_grad(set_to_none=True);logits,form=model.forward_bags(x,owners,len(y),y)
                loss=supervised_bag_loss(logits,form,y,f,form_weight=config['form_loss_weight'],class_weights=cw,form_weights=fw)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
            metrics=evaluate(model,val,by_part['validation'],supported,config['evaluation_chunk_windows'])
            score=metrics['recognition']['macro_f1']+.3*metrics['manual_form']['macro_f1']
            history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),selection_score=score,validation=metrics))
            if score>best+config['minimum_selection_improvement']:
                best=score;stale=0
                meta=dict(schema='conditional_core_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),
                          trained_exercise_ids=list(CORE_IDS),form_trained_exercise_ids=list(CORE_IDS),feature_schema='world_torso_v1',
                          feature_dim=314,coordinate_space='world_xyz',source_domain=index['source_domain'],feature_config=index['feature_config'],
                          model_config=mc,scaler=scaler.to_dict(),window_frames=config['window_frames'],target_hz=config['target_hz'],
                          pooling='mean_window_latent',form_supervision='one_source_label_per_conditional_core_view',form_output_unit=OUTPUT_UNIT,
                          runtime_activation_allowed=False,exact_repetition_boundaries_verified=False,final_test_evaluated=False,
                          run_id=run_id,epoch=epoch,seed=config['seed'],validation=metrics,index_sha256=sha256(path),
                          provenance_sha256=provenance,environment=environment)
                partial=checkpoint.with_suffix('.partial');torch.save(dict(state_dict=model.state_dict(),metadata=meta),partial);partial.replace(checkpoint)
                checkpoint.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(checkpoint)),indent=2))
            else:stale+=1
            (out/(arch+'_history.json')).write_text(json.dumps(history,indent=2))
            print(arch,'epoch',epoch,'recognition',round(metrics['recognition']['accuracy'],4),'form',round(metrics['manual_form']['accuracy'],4),flush=True)
            if stale>=config['early_stopping_patience']:break
        restored=RepetitionCoreCheckpoint(checkpoint,allow_research=True)
        replay=evaluate(restored.model,val,by_part['validation'],supported,config['evaluation_chunk_windows'])
        if replay!=restored.metadata['validation']:raise ValueError('Checkpoint replay mismatch')
        rows=predict_rows(restored.model,val,by_part['validation']);all_rows.extend(dict(architecture=arch,**r) for r in rows)
        results[arch]=dict(best_epoch=restored.metadata['epoch'],epochs_run=len(history),validation=replay,breakdown=breakdown(rows),
                           selection_score=best,checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(checkpoint),
                           parameters=sum(p.numel() for p in model.parameters()),reload_reproduced=True)
    report=dict(run_id=run_id,status='completed_conditional_source_core_research_not_full13',results=results,
                selected_architecture=max(results,key=lambda a:results[a]['selection_score']),settings=config,environment=environment,
                trained_exercise_ids=list(CORE_IDS),form_trained_exercise_ids=list(CORE_IDS),output_unit=OUTPUT_UNIT,
                train_references=len(by_part['train']),usable_train_references=len(usable),validation_references=len(by_part['validation']),
                index_path=(out/'index.json').relative_to(ROOT).as_posix(),index_sha256=sha256(path),provenance_sha256=provenance,
                preparation_run='20261209T174310_78ad70cf',source_registry_sha256=registry_hash,
                elapsed_s=time.perf_counter()-started,opened_test_arrays=0,final_test_evaluated=False,
                runtime_activation_allowed=False,exact_repetition_boundaries_verified=False,limits=index['limits'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    with (out/'validation_predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    (out.parent/'latest.json').write_text(json.dumps(dict(run_id=run_id,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2))
    print('COMPLETE',run_id,report['selected_architecture'],flush=True)


if __name__=='__main__':run()
