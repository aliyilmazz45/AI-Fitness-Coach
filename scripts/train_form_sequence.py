"""D80 temporal 1D-CNN for repetition form (REHAB24/REHAB26 repetition units).

Run with the training interpreter (torch CPU): python -X utf8 scripts/train_form_sequence.py

Fixed before any result (no hyperparameter search):
* Input: 32-step resampled FORM_SIGNALS of one repetition view (z-scored with
  fitting-data statistics), NaN mask channels and an exercise one-hot; one
  shared multi-task network for all 7 repetition exercises (small-data
  exercises borrow strength from the others).
* Net: 3 dilated Conv1d(32, k=5/5/3, d=1/2/4)+ReLU, mean+max pooling, linear.
  Adam lr 1e-3, weight decay 1e-3, 60 epochs, batch 64, class-balanced BCE,
  augmentation: time warp/shift, gaussian noise, random channel dropout.
  Seed 42; 3-seed ensemble averaged.
* Decisions (use the CNN, the D80 feature model or their mean) are taken on
  TRAIN-only nested subject CV; validation is replayed once; the all-subject
  (TRAIN+validation) nested CV is reported, not used for decisions.
Exports models/rep_form_d79/form_sequence.json (numpy runtime in form_sequence.py).
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rep_form_d80 import D79_SIGNALS, fit as fit_features, select  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/interim/rep_dataset"
OUT = ROOT / "results/form_sequence_d80"
MODEL_PATH = ROOT / "models/rep_form_d79/form_sequence.json"
SEEDS = (42, 43, 44)
EPOCHS, BATCH, LR, WD, WIDTH = 60, 64, 1e-3, 1e-3, 32
torch.set_num_threads(2)  # small net: few threads per process, folds run in parallel


class Net(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(c_in, WIDTH, 5, padding=2, dilation=1),
                                    nn.Conv1d(WIDTH, WIDTH, 5, padding=4, dilation=2),
                                    nn.Conv1d(WIDTH, WIDTH, 3, padding=4, dilation=4)])
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(2 * WIDTH, 1)

    def forward(self, x):  # x (B,C,T)
        for conv in self.convs:
            x = torch.relu(conv(x))
        x = self.drop(torch.cat([x.mean(-1), x.amax(-1)], 1))
        return self.head(x).squeeze(1)


def prepare(X, ex_idx, n_ex, mean, std):
    z = (X - mean) / std
    miss = ~np.isfinite(z)
    z = np.where(miss, 0.0, np.clip(z, -6, 6))
    onehot = np.zeros((len(X), X.shape[1], n_ex))
    onehot[np.arange(len(X)), :, ex_idx] = 1.0
    return np.concatenate([z, miss.astype(float), onehot], axis=2).transpose(0, 2, 1).astype(np.float32)


def augment(xb, n_sig, rng):
    """Vectorised: smooth time warp + shift, gaussian noise, random signal-channel dropout."""
    b, c, t = xb.shape
    base = np.linspace(0, 1, t)[None, :]
    warp = base + rng.normal(0, 0.03, size=(b, 1)) * np.sin(np.pi * base)
    src = np.clip(warp + rng.uniform(-0.05, 0.05, size=(b, 1)), 0, 1) * (t - 1)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, t - 1); f = (src - lo)[:, None, :]
    lo3 = np.broadcast_to(lo[:, None, :], (b, c, t)); hi3 = np.broadcast_to(hi[:, None, :], (b, c, t))
    out = (np.take_along_axis(xb, lo3, axis=2) * (1 - f) + np.take_along_axis(xb, hi3, axis=2) * f).astype(np.float32)
    out[:, :n_sig] += rng.normal(0, 0.05, size=(b, n_sig, t)).astype(np.float32)
    drop = rng.random((b, n_sig)) < 0.1
    sig = out[:, :n_sig]; sig[drop] = 0.0
    miss = out[:, n_sig:2 * n_sig]; miss[drop] = 1.0
    return out


def train_net(X, y, seed, n_sig):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    pos = max(y.mean(), 1e-3)
    weight = torch.tensor(np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(EPOCHS):
        net.train()
        order = rng.permutation(len(X))
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            xb = torch.tensor(augment(X[idx], n_sig, rng))
            loss = (nn.functional.binary_cross_entropy_with_logits(net(xb), yt[idx], reduction="none") * weight[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def predict(nets, X):
    with torch.no_grad():
        xt = torch.tensor(X)
        return np.mean([torch.sigmoid(n(xt)).numpy() for n in nets], axis=0)


def fit_ensemble(Xseq, y, ex_idx, n_ex):
    flat = Xseq.reshape(-1, Xseq.shape[2])
    mean = np.nanmean(flat, 0); std = np.nanstd(flat, 0)
    mean = np.where(np.isfinite(mean), mean, 0.0); std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    X = prepare(Xseq, ex_idx, n_ex, mean, std)
    nets = [train_net(X, y, s, Xseq.shape[2]) for s in SEEDS]
    return nets, mean, std


def scores(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)),
                macro_F1=float(f1_score(y, pred, average="macro")) if len(set(y)) > 1 else None,
                recall_incorrect=float(recall_score(y, pred, zero_division=0)),
                recall_correct=float(recall_score(1 - y, 1 - pred, zero_division=0)))


def feature_oof(Xf, y, ex, groups, mask, train_idx, test_idx, featsets):
    """D80 feature-model probabilities for test_idx, selected+fit on train_idx (per exercise)."""
    p = np.full(len(y), np.nan)
    for e in sorted(set(ex[test_idx])):
        a = train_idx[ex[train_idx] == e]; b = test_idx[ex[test_idx] == e]
        if len(a) < 20 or len(set(y[a])) < 2:
            continue
        choice, _ = select(Xf[a], y[a], groups[a], featsets, ["d79", "d80"])
        p[b] = fit_features(choice, Xf[a], y[a], featsets).proba(Xf[b][:, featsets[choice[0]]])
    return p


def _fold(args):
    Xseq, Xf, y, ex, ex_idx, n_ex, groups, a, b, featsets = args
    torch.set_num_threads(2)
    nets, mean, std = fit_ensemble(Xseq[a], y[a], ex_idx[a], n_ex)
    pc = predict(nets, prepare(Xseq[b], ex_idx[b], n_ex, mean, std))
    pf = feature_oof(Xf, y, ex, groups, None, a, b, featsets)[b]
    return b, pc, pf, sorted(set(groups[b]))


def nested(Xseq, Xf, y, ex, ex_idx, n_ex, groups, idx, featsets, n_folds=5):
    p_cnn, p_feat = np.full(len(y), np.nan), np.full(len(y), np.nan)
    jobs = [(Xseq, Xf, y, ex, ex_idx, n_ex, groups, idx[otr], idx[ote], featsets)
            for otr, ote in GroupKFold(n_splits=n_folds).split(idx, y[idx], groups[idx])]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for b, pc, pf, persons in pool.map(_fold, jobs):
            p_cnn[b], p_feat[b] = pc, pf
            print(f"  fold done: held-out persons {persons}", flush=True)
    return p_cnn, p_feat


def block(y, ex, mask, preds):
    out = {}
    for name, p in preds.items():
        m = mask & np.isfinite(p)
        out[name] = dict(overall=scores(y[m], p[m]),
                         per_exercise={e: scores(y[m & (ex == e)], p[m & (ex == e)]) for e in sorted(set(ex[m]))})
    return out


def main():
    seq = np.load(DATA / "form_sequences.npz")
    Xseq, rows = seq["X"].astype(np.float64), seq["unit_row"]
    meta = json.loads((DATA / "form_units.json").read_text(encoding="utf-8"))
    names = meta["features"]
    keep = [i for i, n in enumerate(names) if n != "duration_s"]
    Xf_all = np.load(DATA / "form_units.npz")["X"][:, keep]
    units = [meta["units"][r] for r in rows]
    Xf = Xf_all[rows]
    featsets = {"d79": list(range(D79_SIGNALS * 4)), "d80": list(range(len(keep)))}
    y = np.array([u["form_target"] for u in units])
    part = np.array([u["partition"] for u in units])
    ex = np.array([u["exercise_id"] for u in units])
    groups = np.array([u["subject_id"] for u in units])
    exercises = sorted(set(ex))
    ex_idx = np.array([exercises.index(e) for e in ex]); n_ex = len(exercises)
    ok = y >= 0
    OUT.mkdir(parents=True, exist_ok=True)

    print("TRAIN-only nested subject CV (decision)", flush=True)
    tr_idx = np.where(ok & (part == "train"))[0]
    c_tr, f_tr = nested(Xseq, Xf, y, ex, ex_idx, n_ex, groups, tr_idx, featsets)
    m = np.zeros(len(y), bool); m[tr_idx] = True
    dec = block(y, ex, m, {"cnn": c_tr, "features": f_tr, "mean": (c_tr + f_tr) / 2})
    per_ex_choice = {}
    for e in exercises:
        f1 = {k: dec[k]["per_exercise"].get(e, {}).get("macro_F1") or 0.0 for k in dec}
        best = max(f1.values())
        # prefer the interpretable feature model unless another option is clearly (>=0.02) better
        per_ex_choice[e] = "features" if best - f1["features"] < 0.02 else max(f1, key=f1.get)
    print("decision", per_ex_choice, {k: round(v["overall"]["macro_F1"], 4) for k, v in dec.items()}, flush=True)

    print("Validation replay (fit on TRAIN)", flush=True)
    va_idx = np.where(ok & (part == "validation"))[0]
    nets, mean, std = fit_ensemble(Xseq[tr_idx], y[tr_idx], ex_idx[tr_idx], n_ex)
    c_va = np.full(len(y), np.nan); c_va[va_idx] = predict(nets, prepare(Xseq[va_idx], ex_idx[va_idx], n_ex, mean, std))
    f_va = feature_oof(Xf, y, ex, groups, None, tr_idx, va_idx, featsets)
    choose = lambda c, f: np.array([{"cnn": c[i], "features": f[i], "mean": (c[i] + f[i]) / 2}[per_ex_choice[ex[i]]] for i in range(len(y))])  # noqa: E731
    mv = np.zeros(len(y), bool); mv[va_idx] = True
    val = block(y, ex, mv, {"cnn": c_va, "features": f_va, "mean": (c_va + f_va) / 2, "chosen": choose(c_va, f_va)})

    print("All-subject nested CV (report only)", flush=True)
    all_idx = np.where(ok)[0]
    c_all, f_all = nested(Xseq, Xf, y, ex, ex_idx, n_ex, groups, all_idx, featsets, n_folds=6)
    ma = np.zeros(len(y), bool); ma[all_idx] = True
    rep = block(y, ex, ma, {"cnn": c_all, "features": f_all, "mean": (c_all + f_all) / 2, "chosen": choose(c_all, f_all)})

    # Deployed CNN: fit on TRAIN+validation
    nets, mean, std = fit_ensemble(Xseq[all_idx], y[all_idx], ex_idx[all_idx], n_ex)
    export = dict(schema="form_sequence_d80_v1", created_utc=datetime.now(timezone.utc).isoformat(), exercises=exercises,
                  mean=mean.tolist(), std=std.tolist(), uncertain_band=[0.4, 0.6], seeds=list(SEEDS),
                  use_for=per_ex_choice, members=[])
    for net in nets:
        export["members"].append(dict(
            conv=[dict(w=c.weight.detach().numpy().tolist(), b=c.bias.detach().numpy().tolist(), dilation=c.dilation[0])
                  for c in net.convs],
            head_w=net.head.weight.detach().numpy()[0].tolist(), head_b=float(net.head.bias.detach().numpy()[0])))
    MODEL_PATH.write_text(json.dumps(export, separators=(",", ":")), encoding="utf-8")
    np.savez_compressed(OUT / "oof_predictions.npz", unit_row=rows, y=y, part=part,
                        cnn_train_cv=c_tr, feat_train_cv=f_tr, cnn_val=c_va, feat_val=f_va, cnn_all_cv=c_all, feat_all_cv=f_all)
    summary = dict(schema="form_sequence_d80_v1", created_utc=export["created_utc"], protocol=__doc__,
                   decision_train_cv=dec, decision=per_ex_choice, validation_replay=val, all_subject_nested_cv=rep,
                   test_partition_used=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for title, r in (("VALIDATION", val), ("ALL-SUBJECT CV", rep)):
        print(title, {k: (round(v["overall"]["accuracy"], 4), round(v["overall"]["macro_F1"], 4)) for k, v in r.items()})
        for e in exercises:
            print(" ", e, {k: round(v["per_exercise"].get(e, {}).get("accuracy", 0), 3) for k, v in r.items()})


if __name__ == "__main__":
    main()
