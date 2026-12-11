"""D79 live window recognizer: TRAIN-only fit, validation report.

Two steps (two interpreters, numpy versions differ):
  .venv\\Scripts\\python.exe -X utf8 scripts/train_live_recognition.py --features
  python -X utf8 scripts/train_live_recognition.py --fit
Windows: 3 s, stride 1.5 s, at most 40 per recording (fixed seed) so long
REHAB26 recordings do not dominate. Model: multinomial logistic regression
(C chosen by GroupKFold over TRAIN subjects). Validation: window accuracy and
recording-level accuracy (mean probability). Different unit from the D74
source-unit CNN, so the numbers are reported side by side, not as a replacement.
"""
import argparse
from datetime import datetime, timezone
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data/interim/rep_dataset"
SEED = 42
CLASSES = [f"E{i:02d}" for i in range(1, 14)]


def build_features():
    from ai_fitness_coach.analysis.form_features import frame_signals
    from ai_fitness_coach.analysis.live_recognition import FEATURE_NAMES, WINDOW_S, motion_range, window_features
    rng = np.random.default_rng(SEED)
    with open(DATA / "recordings.pkl", "rb") as f:
        recordings = pickle.load(f)["recordings"]
    X, meta = [], []
    for ri, r in enumerate(recordings):
        world = np.full((len(r["world"]), 33, 4), np.nan)
        world[:, r["joints"]] = r["world"]
        sig = frame_signals(world)
        t = r["times"]
        starts = np.arange(t[0], t[-1] - WINDOW_S, 1.5)
        if len(starts) > 40:
            starts = np.sort(rng.choice(starts, 40, replace=False))
        for s in starts:
            m = (t >= s) & (t < s + WINDOW_S)
            seg = sig[m]
            if np.isfinite(seg).any(axis=1).sum() < 10:
                continue
            X.append(window_features(seg))
            meta.append((ri, r["exercise_id"], r["partition"], r["subject_id"], r["source_id"], float(motion_range(seg))))
    X = np.vstack(X)
    np.savez_compressed(DATA / "recognition_windows.npz", X=X,
                        rec=np.array([m[0] for m in meta]), y=np.array([CLASSES.index(m[1]) for m in meta]),
                        part=np.array([m[2] for m in meta]), subject=np.array([m[3] for m in meta]),
                        source=np.array([m[4] for m in meta]), motion=np.array([m[5] for m in meta]))
    (DATA / "recognition_windows.json").write_text(json.dumps(dict(features=FEATURE_NAMES)), encoding="utf-8")
    print("windows", X.shape)


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold
    z = np.load(DATA / "recognition_windows.npz")
    X, y, part, subject, rec, source, motion = (z[k] for k in ("X", "y", "part", "subject", "rec", "source", "motion"))
    tr, va = part == "train", part == "validation"

    def prep_fit(Xt):
        med = np.nanmedian(Xt, 0); med = np.where(np.isfinite(med), med, 0)
        Zt = np.where(np.isnan(Xt), med, Xt); mu, sd = Zt.mean(0), Zt.std(0); sd = np.where(sd > 1e-9, sd, 1)
        return med, mu, sd

    def transform(Xa, med, mu, sd):
        return np.clip((np.where(np.isnan(Xa), med, Xa) - mu) / sd, -6, 6)

    scores = {}
    for C in (0.1, 0.3, 1.0, 3.0):
        pred = np.zeros(tr.sum(), int)
        Xt, yt, gt = X[tr], y[tr], subject[tr]
        for a, b in GroupKFold(n_splits=5).split(Xt, yt, gt):
            med, mu, sd = prep_fit(Xt[a])
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(transform(Xt[a], med, mu, sd), yt[a])
            pred[b] = m.predict(transform(Xt[b], med, mu, sd))
        scores[C] = float(f1_score(yt, pred, average="macro"))
        print("C", C, "TRAIN group-OOF window macroF1", round(scores[C], 4), flush=True)
    C = max(scores, key=scores.get)
    med, mu, sd = prep_fit(X[tr])
    model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(transform(X[tr], med, mu, sd), y[tr])
    pv = model.predict_proba(transform(X[va], med, mu, sd))
    wpred = pv.argmax(1)
    recs = sorted(set(rec[va]))
    rec_true, rec_pred = [], []
    for r in recs:
        m = rec[va] == r
        rec_true.append(int(y[va][m][0])); rec_pred.append(int(pv[m].mean(0).argmax()))
    per_class = {CLASSES[k]: dict(windows=int((y[va] == k).sum()),
                                  window_accuracy=float(np.mean(wpred[y[va] == k] == k)) if (y[va] == k).any() else None)
                 for k in range(13)}
    accept = 0.5
    conf = pv.max(1)
    report = dict(schema="live_recognition_d79_report_v1", created_utc=datetime.now(timezone.utc).isoformat(),
                  selected_C=C, train_group_oof_macro_F1=scores, train_windows=int(tr.sum()), validation_windows=int(va.sum()),
                  validation_window_accuracy=float(accuracy_score(y[va], wpred)),
                  validation_window_macro_F1=float(f1_score(y[va], wpred, average="macro")),
                  validation_window_confusion=confusion_matrix(y[va], wpred, labels=list(range(13))).tolist(),
                  validation_recordings=len(recs), validation_recording_accuracy=float(np.mean(np.array(rec_true) == np.array(rec_pred))),
                  validation_recording_macro_F1=float(f1_score(rec_true, rec_pred, average="macro")),
                  per_class=per_class, accept_probability=accept,
                  validation_accepted_window_coverage=float(np.mean(conf >= accept)),
                  validation_accepted_window_accuracy=float(np.mean(wpred[conf >= accept] == y[va][conf >= accept])),
                  validation_by_source={s: float(np.mean(wpred[source[va] == s] == y[va][source[va] == s])) for s in sorted(set(source[va]))},
                  test_partition_used=False,
                  note="3 s window unit (live) and recording unit; not the D74 source-unit CNN metric")
    out = ROOT / "results/live_recognition_d79"; out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    mdir = ROOT / "models/live_recognition_d79"; mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "model.json").write_text(json.dumps(dict(schema="live_recognition_d79_v1", classes=CLASSES, accept_probability=accept,
        window_s=3.0, trained_on="TRAIN partition only", model=dict(kind="multinomial_logistic_regression", C=C,
        median=med.tolist(), mean=mu.tolist(), std=sd.tolist(), coef=model.coef_.tolist(), intercept=model.intercept_.tolist()))), encoding="utf-8")
    print("VAL window acc", round(report["validation_window_accuracy"], 4), "macroF1", round(report["validation_window_macro_F1"], 4),
          "| recording acc", round(report["validation_recording_accuracy"], 4), "| by source", report["validation_by_source"],
          "| accepted cov", round(report["validation_accepted_window_coverage"], 3), "acc", round(report["validation_accepted_window_accuracy"], 4))
    print({k: (v["windows"], round(v["window_accuracy"], 3) if v["window_accuracy"] is not None else None) for k, v in per_class.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--features", action="store_true"); ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    if a.features:
        build_features()
    if a.fit:
        fit()
