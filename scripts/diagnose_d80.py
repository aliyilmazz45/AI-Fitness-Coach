"""D80 diagnosis: where do D79 form and counter errors come from?

Uses only TRAIN/validation outputs that already exist (no test data). Breaks the
validation form errors down by source, camera view, subject, exercise, REHAB26
error type/severity and checks how consistent predictions are across the
synchronized camera views of the same physical repetition. Also breaks counter
errors down by camera.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "diagnosis_d80"


def view_of(unit: dict) -> str:
    path = unit["source_path"].replace("\\", "/")
    if unit["source_id"] == "seven":
        return path.split("/")[-2]
    if unit["source_id"] == "rehab24":
        match = re.search(r"Camera(\d+)", path)
        return "cam" + (match.group(1) if match else "?")
    match = re.search(r"_(cam\d+)\.mp4$", path)
    return match.group(1) if match else "?"


def rehab26_rows() -> dict:
    rows = {}
    with open(ROOT / "data/raw/rehab26/metadata/Segmentation.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            rows[(row["video_id"], int(row["first_frame"]), int(row["last_frame"]))] = row
    return rows


def acc(items):
    if not items:
        return None
    return round(100.0 * sum(t == p for t, p in items) / len(items), 1)


def recall(items, cls):
    sel = [p for t, p in items if t == cls]
    return round(100.0 * sum(p == cls for p in sel) / len(sel), 1) if sel else None


def table(groups):
    return {k: {"n": len(v), "acc": acc(v), "recall_correct": recall(v, 0), "recall_incorrect": recall(v, 1)}
            for k, v in sorted(groups.items())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "data/interim/rep_dataset/form_units.json").read_text(encoding="utf-8"))
    units = {u["bag_id"]: u for u in meta["units"]}
    preds = list(csv.DictReader(open(ROOT / "results/rep_form_d79/validation_predictions.csv", encoding="utf-8")))
    r26 = rehab26_rows()

    by_view, by_ex_view, by_subject, by_err, by_score = (defaultdict(list) for _ in range(5))
    phys = defaultdict(list)
    for row in preds:
        unit = units[row["bag_id"]]
        truth, pred, prob = int(row["truth"]), int(row["after_D79"]), float(row["after_probability_incorrect"])
        view = view_of(unit)
        pair = (truth, pred)
        by_view[f"{unit['source_id']}|{view}"].append(pair)
        by_ex_view[f"{row['exercise_id']}|{unit['source_id']}|{view}"].append(pair)
        by_subject[f"{row['exercise_id']}|{unit['subject_id']}"].append(pair)
        if unit.get("physical_rep_id"):
            phys[unit["physical_rep_id"]].append((truth, pred, prob, view, row["exercise_id"]))
        if unit["source_id"] == "rehab26" and unit.get("physical_rep_id"):
            _, vid, first, last = unit["physical_rep_id"].split(":")
            src = r26.get((vid, int(first), int(last)))
            if src:
                by_err[f"{row['exercise_id']}|{src['error_description'] or 'NONE'}"].append(pair)
                by_score[f"{row['exercise_id']}|score{src['correctness_score']}"].append(pair)

    # Cross-view consistency and simple fusion upper bounds (diagnostic only).
    agree, fused, oracle, n_multi = 0, [], [], 0
    by_ex_fused = defaultdict(list)
    for rep, items in phys.items():
        if len(items) < 2:
            continue
        n_multi += 1
        truth = items[0][0]
        agree += len({p for _, p, _, _, _ in items}) == 1
        fp = int(np.mean([q for _, _, q, _, _ in items]) >= 0.5)
        fused.append((truth, fp))
        by_ex_fused[items[0][4]].append((truth, fp))
        oracle.append((truth, truth if any(p == truth for _, p, _, _, _ in items) else 1 - truth))

    report = {
        "schema": "diagnosis_d80_v1",
        "scope": "validation predictions of the D79 form model; diagnostic only, no selection made here",
        "form_by_source_view": table(by_view),
        "form_by_exercise_source_view": table(by_ex_view),
        "form_by_exercise_subject": table(by_subject),
        "rehab26_by_error_type": table(by_err),
        "rehab26_by_correctness_score": table(by_score),
        "multi_view": {
            "physical_reps_with_2plus_views": n_multi,
            "all_views_agree_pct": round(100.0 * agree / max(n_multi, 1), 1),
            "mean_probability_fusion_acc": acc(fused),
            "any_view_correct_oracle_acc": acc(oracle),
            "fusion_by_exercise": table(by_ex_fused),
        },
    }

    counter = json.loads((ROOT / "results/rep_counter_d79/summary.json").read_text(encoding="utf-8"))
    cams = defaultdict(list)
    for rec in counter["validation_records"]:
        fake = {"source_id": "rehab24" if "rehab24" in rec["source_path"] else "rehab26", "source_path": rec["source_path"]}
        cams[f"{rec['exercise_id']}|{view_of(fake)}"].append(rec)
    report["counter_by_exercise_camera"] = {
        k: {"n": len(v), "gt": sum(r["gt"] for r in v), "pred": sum(r["pred"] for r in v),
            "mae": round(float(np.mean([abs(r["pred"] - r["gt"]) for r in v])), 2),
            "recordings": [(Path(r["source_path"]).name, r["gt"], r["pred"]) for r in v]}
        for k, v in sorted(cams.items())}
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("form_by_source_view", "rehab26_by_correctness_score", "multi_view")}, indent=1, ensure_ascii=False))
    print(json.dumps(report["counter_by_exercise_camera"], ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
