"""D83 routing calibration uses held-out TRAIN-person recognizers, not in-sample labels."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1]


def main(out):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    z=np.load(ROOT/'results/recognition_counter/20261213T055445/windows_6.npz')
    tr=z['part']=='train';X,y,subjects=z['X'][tr],z['y'][tr],z['subject'][tr]
    splits=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(X,y,subjects))
    mappings={};oof=np.full((len(y),13),np.nan)
    for fold,(a,b) in enumerate(splits):
        seed=42+fold;torch.manual_seed(seed);np.random.seed(seed)
        med=np.nan_to_num(np.nanmedian(X[a],0));fill=np.where(np.isfinite(X[a]),X[a],med)
        mu=fill.mean(0);sd=np.maximum(fill.std(0),1e-6)
        def transform(v):return np.clip((np.where(np.isfinite(v),v,med)-mu)/sd,-6,6).astype(np.float32)
        model=nn.Sequential(nn.Linear(90,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,13))
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,40)
        weights=len(a)/(13*np.maximum(np.bincount(y[a],minlength=13),1))
        loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
        loader=DataLoader(TensorDataset(torch.tensor(transform(X[a])),torch.tensor(y[a],dtype=torch.long)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
        model.train()
        for epoch in range(40):
            for xb,yb in loader:
                opt.zero_grad();value=loss(model(xb),yb);value.backward();opt.step()
            scheduler.step()
            if epoch%10==9:print('OOF fold',fold,'epoch',epoch+1,flush=True)
        model.eval()
        with torch.no_grad():oof[b]=model(torch.tensor(transform(X[b]))).softmax(1).numpy()
        layers=[l for l in model if isinstance(l,nn.Linear)]
        spec=dict(schema='recognition_counting_d82_v1',classes=[f'E{i:02d}' for i in range(1,14)],window_s=6,stable_s=2,accept_probability=.5,
            trained_on='TRAIN other-person folds only',excluded_subjects=sorted(set(subjects[b])),
            model=dict(kind='feature_mlp',median=med.tolist(),mean=mu.tolist(),std=sd.tolist(),layers=[dict(weight=l.weight.detach().numpy().tolist(),bias=l.bias.detach().numpy().tolist()) for l in layers]))
        (out/f'fold_{fold}.json').write_text(json.dumps(spec),encoding='utf-8')
        for s in set(subjects[b]):mappings[s]=fold
        print('OOF FOLD COMPLETE',fold,flush=True)
    np.savez_compressed(out/'train_oof_windows.npz',y=y,p=oof,subject=subjects,rec=z['rec'][tr])
    (out/'fold_map.json').write_text(json.dumps(mappings,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);main(args.out)
