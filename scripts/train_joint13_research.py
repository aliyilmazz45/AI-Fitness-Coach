"""Assemble one 13-class recording recognizer; no heldout evaluation/approval."""
import csv,json,random,sys,time,uuid
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from torch.utils.data import DataLoader
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.bags import validate_bag_index,quality_windows
from ai_fitness_coach.data.training import CATALOG_IDS
from ai_fitness_coach.data.joint_research import validate_joint_research,potential_alias_crossings
from ai_fitness_coach.features.scaling import MaskedStandardizer
from ai_fitness_coach.training.bags import TemporalBagNet
from ai_fitness_coach.inference.joint_research import JointResearchCheckpoint
from train_temporal_bags import Bags,collate


def build(config):
    records=[];bags=[];parents={};raw={};settings=None
    for source,path in config['source_indices'].items():
        p=ROOT/path;parent=json.loads(p.read_text());validate_bag_index(parent);parents[path]=sha256(p)
        if parent['source_domain']!=config['source_domains'][source]:raise ValueError('Source domain changed')
        if settings is None:settings=dict(parent['settings'])
        for r in parent['recordings']:
            if r['partition']!='train':continue
            if r['source_id']!=source:raise ValueError('Source mismatch')
            feature=r['feature_path']
            if sha256(ROOT/feature)!=r['feature_sha256']:raise ValueError('Changed source features')
            x=np.load(ROOT/feature,mmap_mode='r',allow_pickle=False)
            if x.shape!=(r['frames'],314) or x.dtype!=np.float32:raise ValueError('Wrong world feature cache')
            raw[feature]=x;rec=dict(r,source_domain=parent['source_domain']);records.append(rec)
            bags.append(dict(rec,bag_id=source+'::recording::'+r['source_path'],annotation_unit='skeleton_recording' if source=='rehab26' else 'video',
                             form_target=-1,windows=quality_windows(x,settings)))
    settings.update(seed=config['seed'],max_train_windows_per_bag=config['max_train_windows_per_bag'])
    index=dict(schema='joint13_train_only_index_v1',catalog_ids=list(CATALOG_IDS),class_schema_version=3,settings=settings,
               recordings=records,bags=bags,parent_index_sha256=parents,runtime_activation_allowed=False,person_independence_verified=False,
               domain_equivalence_verified=False,validation_evaluation_allowed=False,test_evaluation_allowed=False,form_training_allowed=False)
    domains=validate_joint_research(index);return index,raw,domains


def run():
    config_path=ROOT/'configs/joint13_research.json';config=json.loads(config_path.read_text())
    if any(config[k] is not False for k in ['form_training_allowed','validation_evaluation_allowed','test_evaluation_allowed','person_independence_verified','domain_equivalence_verified','runtime_activation_allowed']):raise ValueError('Only unapproved TRAIN-only recognition research allowed')
    index,raw,domains=build(config);scaler=MaskedStandardizer()
    for r in index['recordings']:scaler.fit_recording(raw[r['feature_path']],partition='train')
    scaler.freeze();arrays={p:scaler.transform(x) for p,x in raw.items()}
    with (ROOT/'results/g6_group_review/source_local_proposals.csv').open(encoding='utf-8',newline='') as stream:aliases=potential_alias_crossings(list(csv.DictReader(stream)))
    torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
    mc=dict(architecture='gru',feature_dim=314,num_classes=13,projection_dim=48,hidden_dim=48,dropout=.25)
    model=TemporalBagNet(**mc);initial_form={k:v.detach().clone() for k,v in model.state_dict().items() if k.startswith(('form_head.','exercise_embedding.'))}
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    dataset=Bags(index['bags'],arrays,index['settings'],training=True)
    loader=DataLoader(dataset,batch_size=config['batch_size'],shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(config['seed']))
    counts=Counter(b['class_index'] for b in dataset.rows);weights=torch.tensor([len(dataset.rows)/(13*counts[i]) for i in range(13)],dtype=torch.float32)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8];out=ROOT/'results/joint13_research'/run_id;out.mkdir(parents=True)
    (out/'index.json').write_text(json.dumps(index,indent=2));(out/'protocol.json').write_bytes(config_path.read_bytes());(out/'potential_alias_pairs.json').write_text(json.dumps(aliases,indent=2))
    files=['configs/joint13_research.json','scripts/train_joint13_research.py','src/ai_fitness_coach/data/joint_research.py',
           'src/ai_fitness_coach/inference/joint_research.py','scripts/train_temporal_bags.py','src/ai_fitness_coach/training/bags.py',
           'src/ai_fitness_coach/training/models.py','src/ai_fitness_coach/features/scaling.py','src/ai_fitness_coach/data/bags.py',
           'results/g6_group_review/source_local_proposals.csv']
    provenance={p:sha256(ROOT/p) for p in files};history=[];started=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        dataset.epoch=epoch;model.train();losses=[]
        for x,owners,y,f,_ in loader:
            optimizer.zero_grad(set_to_none=True);logits,_=model.forward_bags(x,owners,len(y))
            loss=torch.nn.functional.cross_entropy(logits,y,weight=weights);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch,train_recognition_loss=float(np.mean(losses))));print('joint13 epoch',epoch,'loss',round(history[-1]['train_recognition_loss'],4),flush=True)
    form_unchanged=all(torch.equal(model.state_dict()[k],v) for k,v in initial_form.items())
    if not form_unchanged:raise ValueError('Untrained form head changed')
    directory=ROOT/'models/joint13_research'/run_id;directory.mkdir(parents=True);checkpoint=directory/'final.pt'
    meta=dict(schema='joint13_train_only_checkpoint_v1',class_schema_version=3,catalog_ids=list(CATALOG_IDS),trained_exercise_ids=list(CATALOG_IDS),form_trained_exercise_ids=[],
              feature_dim=314,feature_schema='world_torso_v1',coordinate_space='world_xyz',output_unit='source_recording_recognition_only',model_config=mc,scaler=scaler.to_dict(),
              training_domains_by_exercise=domains,runtime_activation_allowed=False,person_independence_verified=False,domain_equivalence_verified=False,validation_evaluated=False,final_test_evaluated=False,
              epoch=config['epochs'],seed=config['seed'],run_id=run_id,index_sha256=sha256(out/'index.json'),provenance_sha256=provenance)
    torch.save(dict(metadata=meta,state_dict=model.state_dict()),checkpoint);checkpoint.with_suffix('.metadata.json').write_text(json.dumps(dict(meta,checkpoint_sha256=sha256(checkpoint)),indent=2))
    restored=JointResearchCheckpoint(checkpoint,allow_research=True)
    if not all(torch.equal(v,restored.model.state_dict()[k]) for k,v in model.state_dict().items()):raise ValueError('Reload state mismatch')
    summary=dict(run_id=run_id,status='trained_joint13_prototype_no_heldout_evaluation',checkpoint=checkpoint.relative_to(ROOT).as_posix(),checkpoint_sha256=sha256(checkpoint),
                 training_recordings=len(index['recordings']),usable_training_recordings=len(dataset.rows),recordings_by_source=dict(Counter(r['source_id'] for r in index['recordings'])),
                 trained_exercise_ids=list(CATALOG_IDS),training_domains_by_exercise=domains,history=history,parameters=sum(p.numel() for p in model.parameters()),
                 training_index_path=(out/'index.json').relative_to(ROOT).as_posix(),index_sha256=sha256(out/'index.json'),potential_alias_pairs=len(aliases),
                 possible_cross_partition_alias_pairs=sum(a['cross_partition_if_same_person'] for a in aliases),form_head_unchanged=form_unchanged,
                 form_training_performed=False,validation_evaluated=False,final_test_evaluated=False,opened_validation_coordinate_arrays=0,opened_test_coordinate_arrays=0,
                 runtime_activation_allowed=False,person_independence_verified=False,domain_equivalence_verified=False,source_registry_sha256=sha256(ROOT/'results/source_model_registry.json'),
                 provenance_sha256=provenance,elapsed_s=time.perf_counter()-started,environment=dict(torch=str(torch.__version__),device='cpu',threads=config['cpu_threads']))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out.parent/'latest.json').write_text(json.dumps(dict(run_id=run_id,summary_path=(out/'summary.json').relative_to(ROOT).as_posix()),indent=2));print('COMPLETE',run_id,flush=True)


if __name__=='__main__':run()
