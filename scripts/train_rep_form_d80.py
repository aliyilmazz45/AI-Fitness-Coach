"""D80 form models: error-specific signals + subject-level nested evaluation.

Run with the training interpreter (sklearn): python -X utf8 scripts/train_rep_form_d80.py

Why: the D79 diagnosis (results/diagnosis_d80) showed (1) REHAB26 error types
without a matching signal were almost never detected (elevated shoulder, head to
side, arm to side: 18-39 % recall), (2) accuracy depends strongly on camera view
and (3) validation has only 1-3 persons per exercise, so a fixed validation
number moves by ~10 points with one person.

Protocol (fixed before looking at any D80 result):
* Units/labels identical to D79 (current13 index bags; test partition closed).
* Candidates = feature set {d79: 18 signals x 4 stats, d80: + 12 error/view
  signals x 4 stats} x model {LR C grid, shallow GB}. Selection per
  (exercise, unit) by GroupKFold-by-subject OOF macro F1 on the fitting data
  only; tie (<0.02) prefers the D79 feature set, then logistic regression.
* Report A (comparable to D79): select + fit on TRAIN, score validation once.
* Report B (more persons): nested subject-grouped CV over TRAIN+validation.
  Outer folds hold out whole persons; the full selection runs inside each
  outer-train split. The D79 configuration is evaluated with the same folds.
* Deployed model: selection + fit on TRAIN+validation (more persons), schema
  rep_form_models_d79_v1 kept so the numpy runtime is unchanged.
"""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rep_form import CANDIDATES, UNCERTAIN_BAND, oof_score, metrics  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/interim/rep_dataset"
OUT = ROOT / "results/rep_form_d80"
MODEL_DIR = ROOT / "models/rep_form_d79"
D79_SIGNALS = 18


def select(X, y, groups, featsets, allowed):
    """Pick (featureset, model) by OOF macro F1 on the given (fitting) data only."""
    scores = {}
    for fs in allowed:
        cols = featsets[fs]
        for name, make in CANDIDATES:
            r = oof_score(make, X[:, cols], y, groups)
            if r is not None:
                scores[(fs, name)] = float(r[0])
    if not scores:
        return None, scores
    best = max(scores.values())
    near = [k for k, v in scores.items() if best - v < 0.02]
    near.sort(key=lambda k: (k[0] != "d79", not k[1].startswith("lr"), -scores[k]))
    return near[0], scores


def fit(choice, X, y, featsets):
    fs, name = choice
    return dict(CANDIDATES)[name]().fit(X[:, featsets[fs]], y)


def summarize_preds(y, p):
    pred = (p >= 0.5).astype(int)
    out = dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)),
               macro_F1=float(f1_score(y, pred, average="macro")) if len(set(y)) > 1 else None,
               recall_incorrect=float(recall_score(y, pred, zero_division=0)),
               recall_correct=float(recall_score(1 - y, 1 - pred, zero_division=0)))
    decided = (p < UNCERTAIN_BAND[0]) | (p > UNCERTAIN_BAND[1])
    out["decided_coverage"] = float(decided.mean())
    out["decided_accuracy"] = float(accuracy_score(y[decided], pred[decided])) if decided.any() else None
    return out


def main():
    X = np.load(DATA / "form_units.npz")["X"]
    meta = json.loads((DATA / "form_units.json").read_text(encoding="utf-8"))
    units, names = meta["units"], meta["features"]
    keep = [i for i, n in enumerate(names) if n != "duration_s"]
    X, names = X[:, keep], [names[i] for i in keep]
    featsets = {"d79": list(range(D79_SIGNALS * 4)), "d80": list(range(len(names)))}
    y = np.array([u["form_target"] for u in units])
    part = np.array([u["partition"] for u in units])
    kind = np.array(["set" if u["unit"] == "video" else "repetition" for u in units])
    ex = np.array([u["exercise_id"] for u in units])
    groups = np.array([u["subject_id"] for u in units])
    src = np.array([u["source_id"] for u in units])
    ok = y >= 0
    OUT.mkdir(parents=True, exist_ok=True)

    pA = {c: np.full(len(y), np.nan) for c in ("d79", "d80")}
    pB = {c: np.full(len(y), np.nan) for c in ("d79", "d80")}
    selection, exported = {}, {}
    for eid in sorted(set(ex)):
        for k in ("repetition", "set"):
            base = (ex == eid) & (kind == k) & ok
            tr, va = base & (part == "train"), base & (part == "validation")
            if tr.sum() < 20 or len(set(y[tr])) < 2:
                continue
            key = f"{eid}:{k}"
            info = {}
            # Report A: TRAIN selection, single validation replay
            for cfg, allowed in (("d79", ["d79"]), ("d80", ["d79", "d80"])):
                choice, scores = select(X[tr], y[tr], groups[tr], featsets, allowed)
                info[f"A_{cfg}_choice"] = list(choice)
                info[f"A_{cfg}_oof_best"] = scores[choice]
                if va.any():
                    m = fit(choice, X[tr], y[tr], featsets)
                    pA[cfg][va] = m.proba(X[va][:, featsets[choice[0]]])
            # Report B: nested subject CV over TRAIN+validation
            idx = np.where(base)[0]
            subj = groups[idx]
            n_out = min(6, len(set(subj)))
            if n_out >= 2:
                for otr, ote in GroupKFold(n_splits=n_out).split(idx, y[idx], subj):
                    a, b = idx[otr], idx[ote]
                    if len(set(y[a])) < 2:
                        continue
                    for cfg, allowed in (("d79", ["d79"]), ("d80", ["d79", "d80"])):
                        choice, _ = select(X[a], y[a], groups[a], featsets, allowed)
                        if choice is None:
                            continue
                        pB[cfg][b] = fit(choice, X[a], y[a], featsets).proba(X[b][:, featsets[choice[0]]])
            # Deployed: selection + fit on TRAIN+validation
            choice, scores = select(X[base], y[base], groups[base], featsets, ["d79", "d80"])
            model = fit(choice, X[base], y[base], featsets)
            cols = featsets[choice[0]]
            Xc = X[base & (y == 0)][:, cols]
            ref_mean, ref_std = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
            info.update(deployed_choice=list(choice), deployed_oof_macro_F1=scores[choice], units=int(base.sum()),
                        persons=len(set(groups[base])))
            selection[key] = info
            exported[key] = dict(exercise_id=eid, unit=k, model=model.export(), features=[names[i] for i in cols],
                                 correct_reference_mean=np.nan_to_num(ref_mean).tolist(),
                                 correct_reference_std=np.where(np.isfinite(ref_std) & (ref_std > 1e-9), ref_std, 1.0).tolist(),
                                 uncertain_band=list(UNCERTAIN_BAND), train_units=int(base.sum()),
                                 trained_on="TRAIN+validation (D80); test partition closed", selection=info)
            print(key, info, flush=True)

    def report(p, mask):
        out = {}
        m = mask & np.isfinite(p)
        out["overall"] = summarize_preds(y[m], p[m])
        out["coverage_of_units"] = float(m.sum() / max(mask.sum(), 1))
        for label, arr in (("per_exercise", ex), ("per_source", src)):
            out[label] = {g: summarize_preds(y[m & (arr == g)], p[m & (arr == g)]) for g in sorted(set(arr[m]))}
        return out

    va_mask = (part == "validation") & ok
    all_mask = ok & ((part == "train") | (part == "validation"))
    result = dict(
        schema="rep_form_d80_v1", created_utc=datetime.now(timezone.utc).isoformat(), protocol=__doc__,
        report_A_fixed_validation={c: report(pA[c], va_mask) for c in pA},
        report_B_nested_subject_cv={c: report(pB[c], all_mask) for c in pB},
        selection=selection, test_partition_used=False)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "nested_cv_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bag_id", "source_id", "exercise_id", "partition", "truth", "p_d79", "p_d80"])
        for i in np.where(all_mask)[0]:
            w.writerow([units[i]["bag_id"], src[i], ex[i], part[i], y[i], pB["d79"][i], pB["d80"][i]])
    (MODEL_DIR / "form_models.json").write_text(json.dumps(dict(
        schema="rep_form_models_d79_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        feature_schema="form_features_v2_d80", models=exported), separators=(",", ":")), encoding="utf-8")
    for rep in ("report_A_fixed_validation", "report_B_nested_subject_cv"):
        print("\n" + rep)
        for c in ("d79", "d80"):
            r = result[rep][c]
            print(c, {k: round(v, 4) for k, v in r["overall"].items() if isinstance(v, float)})
        for e in sorted(result[rep]["d80"]["per_exercise"]):
            a, b = result[rep]["d79"]["per_exercise"].get(e, {}), result[rep]["d80"]["per_exercise"][e]
            print(e, "n", b["n"], "acc", round(a.get("accuracy", 0), 3), "->", round(b["accuracy"], 3),
                  "recall_inc", round(a.get("recall_incorrect", 0), 3), "->", round(b["recall_incorrect"], 3))


if __name__ == "__main__":
    main()
