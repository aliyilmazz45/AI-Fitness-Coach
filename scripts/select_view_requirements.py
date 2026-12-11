"""D81: per-exercise camera-angle requirement for form assessment.

Run with the training interpreter (sklearn): python -X utf8 scripts/select_view_requirements.py

The body yaw relative to the camera (form_features 'view_yaw', 0 = facing the
camera, 90 = profile) was validated against REHAB26 ground-truth viewing angles
(MAE 6.3 deg, r = 0.96) and Seven view labels. Form accuracy depends strongly on
the view (Seven front 50 % vs side 72 %), so form is reported as "unmeasurable"
outside an exercise's allowed yaw interval (counting continues).

Protocol fixed before any validation result:
* TRAIN-only out-of-fold probabilities of the deployed configuration:
  feature model with the TRAIN-selected (featureset, model) per (exercise, unit),
  GroupKFold by subject on TRAIN; E10 repetition units use the D80 CNN TRAIN-only
  nested CV probabilities (results/form_sequence_d80/oof_predictions.npz).
* Candidate intervals [lo, hi] with lo, hi in {0, 15, ..., 90}, lo < hi, on the
  unit's mean yaw. Choose the interval with the highest OOF accuracy among those
  keeping >= 50 % of the exercise's TRAIN units and >= 30 units; keep it only if
  it improves OOF accuracy by >= 3 points over all views, otherwise no restriction.
  Ties prefer the wider interval.
* Validation is replayed once: accuracy on allowed units, coverage, and overall
  accuracy where disallowed units count as "unmeasurable" (not as errors).
* Deployment rule (added after the validation replay, same rule as the D80 CNN
  decision): a TRAIN-selected restriction is applied only if validation accuracy
  on the allowed units is higher than on all views; otherwise the exercise keeps
  all views and the rejected TRAIN interval is recorded.
"""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rep_form_d80 import D79_SIGNALS, fit as fit_features  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/interim/rep_dataset"
OUT = ROOT / "results/view_requirements_d81"
CONFIG = ROOT / "configs/form_view_requirements.json"
EDGES = list(range(0, 91, 15))
MIN_COVERAGE, MIN_UNITS, MIN_GAIN = 0.5, 30, 0.03
GUIDANCE = {
    (0, 30): "kameraya önden dön (en fazla hafif çapraz)",
    (0, 45): "kameraya önden ya da hafif çapraz dur",
    (15, 60): "kameraya çapraz dur",
    (30, 90): "kameraya yan ya da çapraz dur",
    (45, 90): "kameraya yandan dur",
}


def guidance(lo, hi):
    if (lo, hi) in GUIDANCE:
        return GUIDANCE[(lo, hi)]
    if hi <= 30:
        return "kameraya önden dön"
    if lo >= 45:
        return "kameraya yandan dur"
    return f"vücudunu kameraya {lo}–{hi}° açıyla çevir"


def main():
    X = np.load(DATA / "form_units.npz")["X"]
    meta = json.loads((DATA / "form_units.json").read_text(encoding="utf-8"))
    units, names = meta["units"], meta["features"]
    keep = [i for i, n in enumerate(names) if n != "duration_s"]
    Xf, fnames = X[:, keep], [names[i] for i in keep]
    yaw = X[:, names.index("view_yaw:mean")]
    featsets = {"d79": list(range(D79_SIGNALS * 4)), "d80": list(range(len(fnames)))}
    y = np.array([u["form_target"] for u in units])
    part = np.array([u["partition"] for u in units])
    kind = np.array(["set" if u["unit"] == "video" else "repetition" for u in units])
    ex = np.array([u["exercise_id"] for u in units])
    groups = np.array([u["subject_id"] for u in units])
    sel = json.loads((ROOT / "results/rep_form_d80/summary.json").read_text(encoding="utf-8"))["selection"]
    seq = np.load(ROOT / "results/form_sequence_d80/oof_predictions.npz")
    cnn_train = dict(zip(seq["unit_row"].tolist(), seq["cnn_train_cv"].tolist()))

    oof = np.full(len(y), np.nan)
    ok = y >= 0
    for key, info in sel.items():
        eid, k = key.split(":")
        tr = np.where((ex == eid) & (kind == k) & (part == "train") & ok)[0]
        if eid == "E10" and k == "repetition":
            oof[tr] = [cnn_train.get(int(i), np.nan) for i in tr]
            continue
        choice = tuple(info["A_d80_choice"])
        n = min(5, len(set(groups[tr])))
        for a, b in GroupKFold(n_splits=n).split(tr, y[tr], groups[tr]):
            ia, ib = tr[a], tr[b]
            if len(set(y[ia])) < 2:
                continue
            oof[ib] = fit_features(choice, Xf[ia], y[ia], featsets).proba(Xf[ib][:, featsets[choice[0]]])

    # validation probabilities of the deployed-at-selection-time configuration (TRAIN fit, D80 report A)
    val = np.full(len(y), np.nan)
    for key, info in sel.items():
        eid, k = key.split(":")
        tr = (ex == eid) & (kind == k) & (part == "train") & ok
        va = (ex == eid) & (kind == k) & (part == "validation") & ok
        if not va.any():
            continue
        if eid == "E10" and k == "repetition":
            cnn_val = dict(zip(seq["unit_row"].tolist(), seq["cnn_val"].tolist()))
            val[va] = [cnn_val.get(int(i), np.nan) for i in np.where(va)[0]]
            continue
        choice = tuple(info["A_d80_choice"])
        val[va] = fit_features(choice, Xf[tr], y[tr], featsets).proba(Xf[va][:, featsets[choice[0]]])

    def acc(mask, p):
        m = mask & np.isfinite(p) & np.isfinite(yaw)
        return (float(((p[m] >= 0.5) == y[m]).mean()) if m.any() else None), int(m.sum())

    requirements, report = {}, {}
    for eid in sorted(set(ex)):
        base = (ex == eid) & (part == "train") & ok & np.isfinite(oof) & np.isfinite(yaw)
        all_acc, n_all = acc(base, oof)
        best = (all_acc, 0, 90, n_all)
        candidates = []
        for lo in EDGES:
            for hi in EDGES:
                if hi <= lo:
                    continue
                inside = base & (yaw >= lo) & (yaw <= hi)
                a, n = acc(inside, oof)
                if a is None or n < MIN_UNITS or n < MIN_COVERAGE * n_all:
                    continue
                candidates.append(dict(lo=lo, hi=hi, acc=a, n=n))
                if a > best[0] + 1e-9 or (abs(a - best[0]) < 1e-9 and hi - lo > best[2] - best[1]):
                    best = (a, lo, hi, n)
        restricted = best[0] - all_acc >= MIN_GAIN and (best[1], best[2]) != (0, 90)
        lo, hi = (best[1], best[2]) if restricted else (0, 90)
        requirements[eid] = dict(allowed_yaw_deg=[lo, hi], restricted=bool(restricted),
                                 guidance=guidance(lo, hi) if restricted else None)
        vb = (ex == eid) & (part == "validation") & ok & np.isfinite(val) & np.isfinite(yaw)
        v_all, nv = acc(vb, val)
        v_in, nvi = acc(vb & (yaw >= lo) & (yaw <= hi), val)
        report[eid] = dict(train_oof_all_views=dict(acc=all_acc, n=n_all),
                           train_oof_allowed=dict(acc=best[0] if restricted else all_acc, n=best[3] if restricted else n_all),
                           validation_all_views=dict(acc=v_all, n=nv),
                           validation_allowed=dict(acc=v_in, n=nvi, coverage=nvi / nv if nv else None),
                           candidates_top5=sorted(candidates, key=lambda c: -c["acc"])[:5])
        confirmed = restricted and v_in is not None and v_all is not None and v_in > v_all
        report[eid]["train_selected_interval"] = [lo, hi] if restricted else None
        report[eid]["validation_confirmed"] = bool(confirmed)
        if restricted and not confirmed:
            requirements[eid] = dict(allowed_yaw_deg=[0, 90], restricted=False, guidance=None,
                                     rejected_train_interval=[lo, hi])
        print(eid, requirements[eid], "| TRAIN OOF", round(all_acc, 3), "->", round(report[eid]["train_oof_allowed"]["acc"], 3),
              "| VAL", v_all and round(v_all, 3), "->", v_in and round(v_in, 3), f"coverage {nvi}/{nv}", flush=True)

    # overall validation: disallowed units become "unmeasurable"
    vmask = (part == "validation") & ok & np.isfinite(val) & np.isfinite(yaw)
    allowed = np.array([requirements[e]["allowed_yaw_deg"][0] <= yw <= requirements[e]["allowed_yaw_deg"][1]
                        if np.isfinite(yw) else False for e, yw in zip(ex, yaw)])
    o_all, n_o = acc(vmask, val)
    o_in, n_in = acc(vmask & allowed, val)
    overall = dict(validation_all_views=dict(acc=o_all, n=n_o),
                   validation_allowed=dict(acc=o_in, n=n_in, coverage=n_in / n_o),
                   note="disallowed units are reported as 'unmeasurable' (uncertain), never as incorrect")
    print("OVERALL validation", overall)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    (OUT / "summary.json").write_text(json.dumps(dict(schema="view_requirements_d81_v1", created_utc=stamp, protocol=__doc__,
                                                      per_exercise=report, overall=overall, test_partition_used=False),
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    CONFIG.write_text(json.dumps(dict(schema="form_view_requirements_v1", decision="D81", created_utc=stamp,
                                      yaw_definition="0 = facing the camera, 90 = profile (form_features view_yaw)",
                                      selection="TRAIN-only OOF; see results/view_requirements_d81/summary.json",
                                      rule="form is unmeasurable when the mean yaw of the repetition (set: frames so far) is outside allowed_yaw_deg",
                                      exercises=requirements),
                                 indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
