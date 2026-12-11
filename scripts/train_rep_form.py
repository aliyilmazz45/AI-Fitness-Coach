"""D79 interpretable form models on biomechanical unit features.

Run with the training interpreter (sklearn): python -X utf8 scripts/train_rep_form.py
Protocol fixed before validation:
* Separate model per (exercise, unit): 'repetition' (REHAB24/26 rep views) and
  'set' (Seven videos). Video labels are never copied to repetitions.
* Candidates: L2 logistic regression (C grid) and shallow gradient boosting.
  Selection on TRAIN only with GroupKFold by subject (macro F1 of OOF).
  Tie-break (<0.02 F1) prefers logistic regression (exact explanations).
* Selected model is refit on all TRAIN units and replayed once on validation.
* Before = frozen D75 predictions on the identical validation bag_ids.
Exports JSON models consumed by ai_fitness_coach.analysis.rep_form (numpy only).
"""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/interim/rep_dataset"
OUT = ROOT / "results/rep_form_d79"
MODEL_DIR = ROOT / "models/rep_form_d79"
D75 = ROOT / "results/form_duration_trial/20261210T205307_6747eb72/validation_predictions.csv"
SEED = 42
UNCERTAIN_BAND = (0.4, 0.6)


class LR:
    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        self.median = np.nanmedian(X, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        Z = np.where(np.isnan(X), self.median, X)
        self.mean, self.std = Z.mean(0), Z.std(0)
        self.std = np.where(self.std > 1e-9, self.std, 1.0)
        Z = np.clip((Z - self.mean) / self.std, -6, 6)
        self.model = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(Z, y)
        return self

    def proba(self, X):
        Z = np.clip((np.where(np.isnan(X), self.median, X) - self.mean) / self.std, -6, 6)
        return self.model.predict_proba(Z)[:, 1]

    def export(self):
        return dict(kind="logistic_regression", C=self.C, median=self.median.tolist(), mean=self.mean.tolist(),
                    std=self.std.tolist(), coef=self.model.coef_[0].tolist(), intercept=float(self.model.intercept_[0]))


class GB:
    def __init__(self, depth, iters):
        self.depth, self.iters = depth, iters

    def fit(self, X, y):
        w = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
        self.model = HistGradientBoostingClassifier(max_depth=self.depth, max_iter=self.iters, learning_rate=0.08,
                                                    l2_regularization=1.0, min_samples_leaf=10, random_state=SEED)
        self.model.fit(X, y, sample_weight=w)
        self.median = np.nanmedian(X, axis=0)
        return self

    def proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def export(self):
        trees = []
        for (predictor,) in self.model._predictors:
            n = predictor.nodes
            trees.append(dict(feature=n["feature_idx"].tolist(), threshold=n["num_threshold"].tolist(),
                              left=n["left"].tolist(), right=n["right"].tolist(), leaf=n["is_leaf"].astype(int).tolist(),
                              missing_left=n["missing_go_to_left"].astype(int).tolist(), value=n["value"].tolist()))
        return dict(kind="gradient_boosting", depth=self.depth, iters=self.iters,
                    baseline=float(np.ravel(self.model._baseline_prediction)[0]), trees=trees)


CANDIDATES = [("lr_C0.03", lambda: LR(0.03)), ("lr_C0.1", lambda: LR(0.1)), ("lr_C0.3", lambda: LR(0.3)),
              ("lr_C1", lambda: LR(1.0)), ("gb_d2_100", lambda: GB(2, 100)), ("gb_d3_200", lambda: GB(3, 200))]


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    decided = (p < UNCERTAIN_BAND[0]) | (p > UNCERTAIN_BAND[1])
    out = dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)), macro_F1=float(f1_score(y, pred, average="macro")),
               precision_incorrect=float(precision_score(y, pred, zero_division=0)),
               recall_incorrect=float(recall_score(y, pred, zero_division=0)),
               precision_correct=float(precision_score(1 - y, 1 - pred, zero_division=0)),
               recall_correct=float(recall_score(1 - y, 1 - pred, zero_division=0)),
               confusion_matrix_rows_truth_correct_incorrect=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
               decided_coverage=float(decided.mean()),
               decided_accuracy=float(accuracy_score(y[decided], pred[decided])) if decided.any() else None)
    return out


def oof_score(make, X, y, groups):
    k = min(5, len(set(groups)))
    if k < 2 or len(set(y)) < 2:
        return None
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean(); continue
        p[te] = make().fit(X[tr], y[tr]).proba(X[te])
    return f1_score(y, (p >= 0.5).astype(int), average="macro"), p


def main():
    X = np.load(DATA / "form_units.npz")["X"]
    meta = json.loads((DATA / "form_units.json").read_text(encoding="utf-8"))
    units, features = meta["units"], meta["features"]
    # v2: duration removed. Runtime repetition boundaries come from the counter,
    # not from annotations, and tempo is person/protocol specific (v1 E13 shift).
    keep = [i for i, name in enumerate(features) if name != "duration_s"]
    X, features = X[:, keep], [features[i] for i in keep]
    y = np.array([u["form_target"] for u in units])
    part = np.array([u["partition"] for u in units])
    unit_kind = np.array(["set" if u["unit"] == "video" else "repetition" for u in units])
    ex = np.array([u["exercise_id"] for u in units])
    groups = np.array([u["subject_id"] for u in units])
    valid_label = y >= 0
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)

    d75 = {}
    with open(D75, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d75[row["bag_id"]] = (int(row["truth"]), int(row["prediction"]) if row["prediction"] in {"0", "1"} else -1)  # 2 = D75 unknown/no window

    exported, selection, val_prob = {}, {}, np.full(len(units), np.nan)
    for eid in sorted(set(ex)):
        for kind in ("repetition", "set"):
            tr = (ex == eid) & (unit_kind == kind) & (part == "train") & valid_label
            va = (ex == eid) & (unit_kind == kind) & (part == "validation") & valid_label
            if tr.sum() < 20 or len(set(y[tr])) < 2:
                continue
            scores = {}
            for name, make in CANDIDATES:
                r = oof_score(make, X[tr], y[tr], groups[tr])
                if r is not None:
                    scores[name] = float(r[0])
            best_lr = max((n for n in scores if n.startswith("lr")), key=lambda n: scores[n])
            best_all = max(scores, key=lambda n: scores[n])
            chosen = best_lr if scores[best_all] - scores[best_lr] < 0.02 else best_all
            model = dict(CANDIDATES)[chosen]().fit(X[tr], y[tr])
            key = f"{eid}:{kind}"
            selection[key] = dict(train_units=int(tr.sum()), train_subjects=len(set(groups[tr])),
                                  oof_macro_F1=scores, chosen=chosen, validation_units=int(va.sum()))
            if va.any():
                val_prob[va] = model.proba(X[va])
            # reference statistics of correct TRAIN units for deviation explanations
            Xc = X[tr & (y == 0)]
            ref_mean, ref_std = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
            exported[key] = dict(exercise_id=eid, unit=kind, model=model.export(), features=features,
                                 correct_reference_mean=np.nan_to_num(ref_mean).tolist(),
                                 correct_reference_std=np.where(np.isfinite(ref_std) & (ref_std > 1e-9), ref_std, 1.0).tolist(),
                                 uncertain_band=list(UNCERTAIN_BAND), train_units=int(tr.sum()),
                                 trained_on="TRAIN partition only", selection=selection[key])
            print(key, "train", int(tr.sum()), "chosen", chosen, "oof", round(scores[chosen], 3), flush=True)

    va_all = (part == "validation") & valid_label
    unlabeled_validation = int(((part == "validation") & ~valid_label).sum())
    rows, per_ex, per_src = [], defaultdict(list), defaultdict(list)
    for i in np.where(va_all)[0]:
        u = units[i]
        before = d75.get(u["bag_id"], (y[i], -1))[1]
        after = -1 if np.isnan(val_prob[i]) else int(val_prob[i] >= 0.5)
        rows.append(dict(bag_id=u["bag_id"], source_id=u["source_id"], exercise_id=u["exercise_id"], unit=unit_kind[i],
                         truth=int(y[i]), before_D75=before, after_D79=after,
                         after_probability_incorrect=None if np.isnan(val_prob[i]) else float(val_prob[i])))
    def block(items, col):
        t = np.array([r["truth"] for r in items]); p = np.array([r[col] for r in items])
        known = p >= 0
        res = dict(n=len(items), coverage=float(known.mean()), accuracy_all_units=float(np.mean(p == t)))
        if known.any():
            res.update(macro_F1=float(f1_score(t[known], p[known], average="macro")),
                       precision_incorrect=float(precision_score(t[known], p[known], zero_division=0)),
                       recall_incorrect=float(recall_score(t[known], p[known], zero_division=0)),
                       confusion_matrix=confusion_matrix(t[known], p[known], labels=[0, 1]).tolist())
        return res
    comparison = dict(overall=dict(before_D75=block(rows, "before_D75"), after_D79=block(rows, "after_D79")))
    for key_fn, name in ((lambda r: r["exercise_id"], "per_exercise"), (lambda r: r["source_id"], "per_source")):
        groups_ = defaultdict(list)
        for r in rows:
            groups_[key_fn(r)].append(r)
        comparison[name] = {k: dict(before_D75=block(v, "before_D75"), after_D79=block(v, "after_D79")) for k, v in sorted(groups_.items())}
    probs = np.array([r["after_probability_incorrect"] if r["after_probability_incorrect"] is not None else 0.5 for r in rows])
    truth = np.array([r["truth"] for r in rows])
    comparison["after_D79_uncertainty_band"] = metrics(truth, probs)

    (MODEL_DIR / "form_models.json").write_text(json.dumps(dict(schema="rep_form_models_d79_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        feature_schema="form_features_v1", models=exported), indent=0), encoding="utf-8")
    report = dict(schema="rep_form_d79_v1", created_utc=datetime.now(timezone.utc).isoformat(), protocol=__doc__,
                  selection=selection, validation=comparison, unlabeled_validation_units_excluded=unlabeled_validation,
                  test_partition_used=False,
                  limitations=["Seven labels are video level: 'set' models judge a set, not an individual repetition",
                               "REHAB24/REHAB26 cross-source person identity remains unverified",
                               "REHAB26 validation is one person (3 camera views of the same repetitions)"])
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "validation_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    o = comparison["overall"]
    print("\nOVERALL before", {k: round(v, 4) for k, v in o["before_D75"].items() if isinstance(v, float)},
          "\nOVERALL after ", {k: round(v, 4) for k, v in o["after_D79"].items() if isinstance(v, float)})
    for e, v in comparison["per_exercise"].items():
        print(e, "before acc", round(v["before_D75"]["accuracy_all_units"], 3), "F1", round(v["before_D75"].get("macro_F1", 0), 3),
              "| after acc", round(v["after_D79"]["accuracy_all_units"], 3), "F1", round(v["after_D79"].get("macro_F1", 0), 3), "n", v["after_D79"]["n"])
    for s, v in comparison["per_source"].items():
        print(s, "before", round(v["before_D75"]["accuracy_all_units"], 3), "after", round(v["after_D79"]["accuracy_all_units"], 3))


if __name__ == "__main__":
    main()
