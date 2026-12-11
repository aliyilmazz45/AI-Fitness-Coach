"""Train one target per source unit, with the same untouched source holdout."""
import argparse,json,platform,random,sys,time,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from ai_fitness_coach.data.bags import validate_bag_index
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.bags import TemporalBagNet,supervised_bag_loss
from ai_fitness_coach.inference.bags import TemporalBagCheckpoint
from train_temporal import classification_metrics


class Bags(Dataset):
    def __init__(self,rows,arrays,settings,*,training=False):
        self.rows=[r for r in rows if r['windows']];self.arrays=arrays;self.settings=settings;self.training=training;self.epoch=0
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];windows=row['windows']
        limit=self.settings['max_train_windows_per_bag']
        if self.training and len(windows)>limit:
            rng=np.random.default_rng(self.settings['seed']+self.epoch*100003+i)
            windows=[windows[j] for j in sorted(rng.choice(len(windows),size=limit,replace=False))]
        x=np.stack([self.arrays[row['feature_path']][w['window_start']:w['window_stop']] for w in windows])
        return torch.from_numpy(x),row['class_index'],row['form_target'],row['bag_id']


def collate(items):
    x=torch.cat([item[0] for item in items]);owners=torch.cat([torch.full((len(item[0]),),i,dtype=torch.long) for i,item in enumerate(items)])
    return x,owners,torch.tensor([item[1] for item in items]),torch.tensor([item[2] for item in items]),[item[3] for item in items]


def evaluate(model,loader,references,supported,chunk_size):
    results={};model.eval()
    with torch.inference_mode():
        for x,owners,y,f,ids in loader:
            logits,manual=model.forward_bags(x,owners,len(y),y,chunk_size=chunk_size)
            # Form's automatic condition is the complete bag's predicted movement.
            _,automatic=model.forward_bags(x,owners,len(y),None,chunk_size=chunk_size)
            for i,key in enumerate(ids):results[key]=(int(logits[i].argmax()),int(manual[i].argmax()),int(automatic[i].argmax()))
    truth=[r['class_index'] for r in references];forms=[r['form_target'] for r in references]
    predicted=[results.get(r['bag_id'],(13,2,2)) for r in references]
    valid=[i for i,f in enumerate(forms) if f>=0]
    return dict(reference_bags=len(references),covered_bags=len(results),coverage=len(results)/len(references),
        recognition=classification_metrics(truth,[p[0] for p in predicted],supported),
        manual_form=classification_metrics([forms[i] for i in valid],[predicted[i][1] for i in valid],[0,1]) if valid else None,
        joint_auto_exercise_and_form_accuracy=sum(predicted[i][0]==truth[i] and predicted[i][2]==forms[i] for i in valid)/len(valid) if valid else None,
        unknown_class_index=13,unknown_form_index=2,
        unit_counts=dict(Counter(r['annotation_unit'] for r in references)))


def load_arrays(index):
    # Scope/partition validation must happen before any coordinate file opens.
    validate_bag_index(index)
    scaler=MaskedStandardizer(clip=index['settings']['max_standardized_value']);raw={}
    for r in index['recordings']:
        p=r['feature_path']
        if sha256(ROOT/p)!=r['feature_sha256']:raise ValueError('Changed feature recording')
        x=np.load(ROOT/p,mmap_mode='r',allow_pickle=False)
        if x.shape!=(r['frames'],314) or x.dtype!=np.float32:raise ValueError('Wrong feature shape/dtype')
        raw[p]=x
        if r['partition']=='train':scaler.fit_recording(x,partition='train')
    scaler.freeze()
    return scaler,{p:scaler.transform(x) for p,x in raw.items()}


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=Path,default=ROOT/'results/temporal_bag_preparation/rehab26_bag_pilot/latest.json');args=parser.parse_args()
    index_bytes=args.index.read_bytes();index=json.loads(index_bytes);validate_bag_index(index)
    import hashlib
    index_digest=hashlib.sha256(index_bytes).hexdigest()
    for p,d in index['provenance_sha256'].items():
        if sha256(ROOT/p)!=d:raise ValueError('Bag preparation dependency changed: '+p)
    config=index['settings'];torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    scaler,arrays=load_arrays(index)
    by_part={p:[b for b in index['bags'] if b['partition']==p] for p in ['train','validation']}
    supported=[CATALOG_IDS.index(e) for e in index['supported_exercise_ids']]
    form_coverage=[e for e in index['supported_exercise_ids'] if {b['form_target'] for b in by_part['train'] if b['exercise_id']==e and b['windows']}>={0,1}]
    def weights(values,n):
        counts=Counter(values);return torch.tensor([len(values)/(n*counts[i]) if counts[i] else 0. for i in range(n)],dtype=torch.float32)
    usable=[b for b in by_part['train'] if b['windows']]
    class_weights=weights([b['class_index'] for b in usable],13)
    form_weights=weights([b['form_target'] for b in usable if b['form_target']>=0],2)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=ROOT/'results/temporal_bag_training'/run_id;out.mkdir(parents=True)
    (out/'index.json').write_bytes(index_bytes)
    model_root=ROOT/'models/temporal_bags'/run_id
    provenance={p:sha256(ROOT/p) for p in ['scripts/train_temporal_bags.py','scripts/train_temporal.py','src/ai_fitness_coach/training/bags.py',
        'src/ai_fitness_coach/training/models.py','src/ai_fitness_coach/inference/bags.py','src/ai_fitness_coach/data/bags.py','src/ai_fitness_coach/features/scaling.py']}
    environment=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),device='cpu',threads=config['cpu_threads'])
    results={}
    for arch in config['architectures']:
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        mc=dict(architecture=arch,feature_dim=314,num_classes=13,projection_dim=config['projection_dim'],hidden_dim=config['hidden_dim'],dropout=config['dropout'])
        model=TemporalBagNet(**mc);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        train_ds=Bags(by_part['train'],arrays,config,training=True)
        train=DataLoader(train_ds,batch_size=config['batch_size'],shuffle=True,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(config['seed']))
        val=DataLoader(Bags(by_part['validation'],arrays,config),batch_size=config['batch_size'],collate_fn=collate)
        directory=model_root/arch;directory.mkdir(parents=True);checkpoint=directory/'best.pt'
        best=-float('inf');stale=0;history=[];started=time.perf_counter()
        for epoch in range(1,config['max_epochs']+1):
            train_ds.epoch=epoch;model.train();losses=[]
            for x,owners,y,f,_ in train:
                optimizer.zero_grad(set_to_none=True);logits,form=model.forward_bags(x,owners,len(y),y)
                loss=supervised_bag_loss(logits,form,y,f,form_weight=config['form_loss_weight'],class_weights=class_weights,form_weights=form_weights)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
            metrics=evaluate(model,val,by_part['validation'],supported,config['evaluation_chunk_windows'])
            score=metrics['recognition']['macro_f1']+.3*(metrics['manual_form']['macro_f1'] if metrics['manual_form'] else 0.)
            history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),selection_score=score,validation=metrics))
            if score>best+config['minimum_selection_improvement']:
                best=score;stale=0
                metadata=dict(schema='temporal_bag_checkpoint_v1',class_schema_version=3,num_exercise_classes=13,catalog_ids=list(CATALOG_IDS),
                    feature_schema='world_torso_v1',feature_dim=314,coordinate_space='world_xyz',feature_config=index['feature_config'],
                    model_config=mc,scaler=scaler.to_dict(),trained_exercise_ids=index['supported_exercise_ids'],form_trained_exercise_ids=form_coverage,
                    source_domain=index['source_domain'],window_frames=config['window_frames'],target_hz=config['target_hz'],
                    pooling='mean_window_latent',form_supervision='one_loss_per_source_video_or_repetition_view' if form_coverage else 'none_unresolved_repetition_index',
                    form_output_unit='complete_source_video_or_repetition_view' if form_coverage else 'untrained_no_form_prediction',runtime_activation_allowed=False,
                    protocol=index['protocol'],run_id=run_id,epoch=epoch,seed=config['seed'],validation=metrics,
                    index_sha256=index_digest,provenance_sha256=provenance,environment=environment,final_test_evaluated=False)
                partial=checkpoint.with_suffix('.partial');torch.save(dict(state_dict=model.state_dict(),metadata=metadata),partial);partial.replace(checkpoint)
                sidecar=dict(metadata,checkpoint_sha256=sha256(checkpoint));temp=checkpoint.with_suffix('.metadata.partial');temp.write_text(json.dumps(sidecar,indent=2));temp.replace(checkpoint.with_suffix('.metadata.json'))
            else:stale+=1
            (out/(arch+'_history.json')).write_text(json.dumps(history,indent=2))
            print(arch,'bag epoch',epoch,'recognition F1',round(metrics['recognition']['macro_f1'],4),'form F1',round(metrics['manual_form']['macro_f1'],4) if metrics['manual_form'] else None,flush=True)
            if stale>=config['early_stopping_patience']:break
        restored=TemporalBagCheckpoint(checkpoint,allow_incomplete_research=True)
        replay=evaluate(restored.model,val,by_part['validation'],supported,config['evaluation_chunk_windows'])
        if replay!=restored.metadata['validation']:raise ValueError('Bag checkpoint replay mismatch')
        results[arch]=dict(best_epoch=restored.metadata['epoch'],epochs_run=len(history),validation=replay,selection_score=best,
            checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(checkpoint),reload_reproduced=True,
            elapsed_s=time.perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()))
    report=dict(run_id=run_id,protocol=index['protocol'],status='completed_source_unit_experiment_not_full13',results=results,
        selected_architecture=max(results,key=lambda a:results[a]['selection_score']),settings=config,environment=environment,
        trained_exercise_ids=index['supported_exercise_ids'],form_trained_exercise_ids=form_coverage,
        opened_test_arrays=0,test_evaluation_performed=False,runtime_activation_allowed=False,
        train_bags=len(by_part['train']),usable_train_bags=len(usable),validation_bags=len(by_part['validation']),
        index_path=(out/'index.json').relative_to(ROOT).as_posix(),original_index_path=args.index.resolve().relative_to(ROOT).as_posix(),
        index_sha256=index_digest,provenance_sha256=provenance,limits=index['limits'])
    text=json.dumps(report,indent=2);(out/'summary.json').write_text(text)
    temp=out.parent/'latest.partial';temp.write_text(text);temp.replace(out.parent/'latest.json')
    protocol_dir=out.parent/index['protocol'];protocol_dir.mkdir(exist_ok=True)
    temp=protocol_dir/'latest.partial';temp.write_text(text);temp.replace(protocol_dir/'latest.json')
    print('COMPLETE',run_id,'selected',report['selected_architecture'],flush=True)


if __name__=='__main__':run()
