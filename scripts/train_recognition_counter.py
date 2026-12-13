"""D82 fixed-protocol recognition comparison; TRAIN-group selection, no form/test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
CLASSES = [f'E{i:02d}' for i in range(1,14)]


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.partial')
    text=json.dumps(data,indent=2,allow_nan=False)
    tmp.write_text(text,encoding='utf-8')
    for attempt in range(10):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.05)
    path.write_text(text,encoding='utf-8')


def features(out):
    from ai_fitness_coach.analysis.form_features import frame_signals
    from ai_fitness_coach.analysis.live_recognition import window_features
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:
        records = pickle.load(f)['recordings']
    if any(r['partition'] not in {'train','validation'} for r in records):
        raise RuntimeError('Closed-test records are not allowed')
    buckets = {w:dict(X=[],y=[],rec=[],subject=[],part=[]) for w in (3,6,8)}
    for i,r in enumerate(records):
        world=np.full((len(r['world']),33,4),np.nan)
        world[:,r['joints']]=r['world']
        sig=frame_signals(world);t=r['times']
        for window, b in buckets.items():
            starts=np.arange(t[0],t[-1]-window,window/2)
            if len(starts)>40:
                # Same deterministic coverage rule for all windows; bounded per record.
                starts=starts[np.linspace(0,len(starts)-1,40).astype(int)]
            for start in starts:
                segment=sig[(t>=start)&(t<start+window)]
                if np.isfinite(segment).any(axis=1).sum()<10:continue
                b['X'].append(window_features(segment));b['y'].append(CLASSES.index(r['exercise_id']))
                b['rec'].append(i);b['subject'].append(r['subject_id']);b['part'].append(r['partition'])
        if i%50==0:print('FEATURES',i,'/',len(records),flush=True)
    for window,b in buckets.items():
        np.savez_compressed(out/f'windows_{window}.npz',**{k:np.asarray(v) for k,v in b.items()})
    atomic_json(out/'feature_protocol.json',dict(windows=[3,6,8],max_windows_per_record=40,
        step='window/2',sampling='deterministically evenly spaced starts if >40',
        groups='source-prefixed subject IDs; cross-source identity overlap unresolved',
        partitions=['train','validation'],closed_test_used=False,form_targets_used=False))


def fit(out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    summaries=[]
    previous_path=out/'comparison.partial.json'
    previous=json.loads(previous_path.read_text()).get('candidates',[]) if previous_path.exists() else []

    def prep(X):
        median=np.nanmedian(X,axis=0);median=np.nan_to_num(median)
        filled=np.where(np.isfinite(X),X,median)
        mean=filled.mean(0);std=np.maximum(filled.std(0),1e-6)
        return median,mean,std

    def transform(X,stats):
        med,mean,std=stats
        return np.clip((np.where(np.isfinite(X),X,med)-mean)/std,-6,6)

    def train(X,y,kind,C=0.3,seed=42):
        stats=prep(X);Z=transform(X,stats)
        if kind=='lr':
            m=LogisticRegression(C=C,max_iter=1500,class_weight='balanced').fit(Z,y)
            return m,stats
        torch.manual_seed(seed);np.random.seed(seed)
        m=nn.Sequential(nn.Linear(90,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,13))
        optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,40)
        counts=np.bincount(y,minlength=13);weights=len(y)/(13*np.maximum(counts,1))
        loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
        loader=DataLoader(TensorDataset(torch.tensor(Z,dtype=torch.float32),torch.tensor(y,dtype=torch.long)),
                          batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
        m.train()
        for epoch in range(40):
            total=0.
            for xb,yb in loader:
                optimizer.zero_grad();loss=loss_fn(m(xb),yb);loss.backward();optimizer.step();total+=loss.item()
            scheduler.step()
            if (epoch+1)%10==0:print('MLP epoch',epoch+1,'loss',round(total/max(len(loader),1),5),flush=True)
        m.eval()
        return m,stats

    def probabilities(model,X,stats,kind):
        Z=transform(X,stats)
        if kind=='lr':return model.predict_proba(Z)
        with torch.no_grad():return model(torch.tensor(Z,dtype=torch.float32)).softmax(1).numpy()

    candidates=[(w,kind,C) for w in (3,6,8) for kind,C in [('lr',.3),('lr',1.),('mlp',None)]]
    # Selection protocol fixed before validation inference. All fits use TRAIN only.
    for number,(window,kind,C) in enumerate(candidates):
        name=f'{window}s_{kind}'+(f'_{C}' if C is not None else '')
        reused=next((x for x in previous if x['name']==name and (out/x['artifact']).is_file() and
                     (out/'candidates'/f'{name}_validation.npz').is_file()),None)
        if reused is not None:
            summaries.append(reused);print('REUSE candidate',name,flush=True);continue
        print('CANDIDATE',number+1,'/',len(candidates),name,flush=True)
        z=np.load(out/f'windows_{window}.npz');tr=z['part']=='train';va=z['part']=='validation'
        X,y,groups=z['X'][tr],z['y'][tr],z['subject'][tr]
        if set(y)!=set(range(13)):raise RuntimeError('TRAIN lacks an exercise class')
        oof=np.full((len(y),13),np.nan)
        splits=None;fold_seed=None
        for seed in range(42,65):
            proposed=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(X,y,groups))
            if all(set(y[a])==set(range(13)) for a,b in proposed):
                splits=proposed;fold_seed=seed;break
        if splits is None:raise RuntimeError('No valid 3-fold subject split covering all training classes')
        for fold,(a,b) in enumerate(splits):
            model,stats=train(X[a],y[a],kind,C,42+fold)
            oof[b]=probabilities(model,X[b],stats,kind)
            print('FOLD',fold+1,'complete',flush=True)
        score=float(f1_score(y,oof.argmax(1),average='macro'))
        (out/'candidates').mkdir(exist_ok=True)
        np.savez_compressed(out/'candidates'/f'{name}_oof.npz',y=y,p=oof,subject=groups,rec=z['rec'][tr])
        model,stats=train(X,y,kind,C)
        med,mean,std=stats
        m=dict(median=med.tolist(),mean=mean.tolist(),std=std.tolist())
        if kind=='lr':
            m.update(kind='multinomial_logistic_regression',coef=model.coef_.tolist(),intercept=model.intercept_.tolist(),C=C)
        else:
            layers=[layer for layer in model if isinstance(layer,nn.Linear)]
            m.update(kind='feature_mlp',layers=[dict(weight=l.weight.detach().numpy().tolist(),bias=l.bias.detach().numpy().tolist()) for l in layers])
        spec=dict(schema='recognition_counting_d82_v1',classes=CLASSES,window_s=window,stable_s=2.,accept_probability=.5,
                  trained_on='TRAIN partition only',selection='TRAIN 3-fold subject-group OOF macro F1',
                  selected_candidate=name,train_oof_macro_f1=score,model=m)
        target=out/'candidates'/f'{name}.json';atomic_json(target,spec)
        pv=probabilities(model,z['X'][va],stats,kind);truth=z['y'][va];pred=pv.argmax(1)
        rec=z['rec'][va];ids=np.unique(rec)
        yt=np.array([truth[rec==i][0] for i in ids]);yp=np.array([pv[rec==i].mean(0).argmax() for i in ids])
        summary=dict(name=name,window_s=window,kind=kind,train_oof_macro_f1=score,fold_seed=fold_seed,
                     validation_windows=len(truth),validation_accuracy=float(accuracy_score(truth,pred)),
                     validation_macro_f1=float(f1_score(truth,pred,average='macro')),
                     validation_confusion=confusion_matrix(truth,pred,labels=list(range(13))).tolist(),
                     validation_recording_accuracy=float(accuracy_score(yt,yp)),validation_recordings=len(ids),
                     per_exercise={e:dict(n=int(np.sum(truth==i)),accuracy=float(np.mean(pred[truth==i]==i))) for i,e in enumerate(CLASSES)},
                     artifact=str(target.relative_to(out)))
        np.savez_compressed(out/'candidates'/f'{name}_validation.npz',X=z['X'][va],p=pv,y=truth,rec=rec)
        summaries.append(summary)
        atomic_json(out/'comparison.partial.json',dict(candidates=summaries,complete=False))
        print('RESULT',json.dumps(summary),flush=True)
    # Ties within .005 prefer lower latency, then the simpler model.
    best_score=max(x['train_oof_macro_f1'] for x in summaries)
    shortlist=[x for x in summaries if x['train_oof_macro_f1']>=best_score-.005]
    winner=min(shortlist,key=lambda x:(x['window_s'],x['kind']!='lr',-x['train_oof_macro_f1']))
    report=dict(complete=True,winner=winner,candidates=summaries,closed_test_used=False,
                selection='TRAIN 3-fold person OOF; within0.005 macroF1 prefer shorter window then LR',
                form_training=False,validation_used_for_selection=False,
                limitation='Source-prefixed groups do not prove cross-source identity independence')
    atomic_json(out/'comparison.json',report)
    print('WINNER',winner['name'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['features','fit'],required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    (features if args.stage=='features' else fit)(args.out)
