"""Collect native-rate MediaPipe world landmarks + source repetition labels (D79).

Inputs are the existing verified pose caches (no new pose extraction, no test
partition): the TRAIN/validation recordings of the current13 index.
Repetition ground truth comes directly from the published source files
(REHAB24 Segmentation.csv, REHAB26 Segmentation.csv). Seven has only
video-level form labels, so its recordings carry no repetition GT.

Output: data/interim/rep_dataset/recordings.pkl (Git-ignored data area).
"""
from collections import defaultdict
import csv
import glob
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "results/current13_training/20261210T194145_d0a64d8d/index.json"
OUT = ROOT / "data/interim/rep_dataset"
KEEP = list(range(33))  # D80: ears, heels and foot tips are needed by error-specific form signals


def cache_map():
    mapping = {}
    for pattern in ("data/interim/rgb_pose_cache/*.npz", "data/interim/rehab26_current_rgb/pose/*.npz"):
        for path in glob.glob(str(ROOT / pattern)):
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata_json"]))
            mapping.setdefault(meta["source_sha256"], path)
    return mapping


def rehab_gt():
    gt = defaultdict(list)
    with open(ROOT / "data/raw/rehab24/metadata/Segmentation.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            key = ("rehab24", row["video_id"])
            gt[key].append(dict(first=int(row["first_frame"]), last=int(row["last_frame"]),
                                correct=int(row["correctness"]) == 1, subtype=row["exercise_subtype"]))
    with open(ROOT / "data/raw/rehab26/metadata/Segmentation.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            key = ("rehab26", row["video_id"])
            gt[key].append(dict(first=int(row["first_frame"]), last=int(row["last_frame"]),
                                correct=row["error_description"].strip() == "", subtype=row["exercise_subtype"],
                                error=row["error_description"].strip()))
    return gt


def video_key(source_id, source_path):
    name = Path(source_path).name
    if source_id == "rehab24":
        return ("rehab24", name.split("-")[0])           # PM_000-Camera17-30fps.mp4 -> PM_000
    if source_id == "rehab26":
        return ("rehab26", name.rsplit("_cam", 1)[0])     # ex7_Mima_cam1.mp4 -> ex7_Mima
    return None


def main():
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    caches = cache_map()
    gt = rehab_gt()
    seven_labels = {}
    for bag in index["bags"]:
        if bag["source_id"] == "seven":
            seven_labels[bag["source_path"]] = bag["form_target"]
    out = []
    missing = []
    for rec in index["recordings"]:
        if rec["partition"] not in {"train", "validation"}:
            raise ValueError("Closed test partition must not enter development data")
        path = caches.get(rec["source_sha256"])
        if path is None:
            missing.append(rec["source_path"]); continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            world = z["world_landmarks"].astype(np.float32)
            detected = z["pose_detected"].astype(bool)
            frames = z["frame_indices"].astype(np.int64)
        world[~detected] = np.nan
        fps = float(meta["fps"])
        key = video_key(rec["source_id"], rec["source_path"])
        reps = gt.get(key) if key else None
        if key and not reps:
            missing.append("GT:" + rec["source_path"]); continue
        out.append(dict(
            source_id=rec["source_id"], source_path=rec["source_path"], partition=rec["partition"],
            exercise_id=rec["exercise_id"], subject_id=rec["subject_id"],
            capture_group_id=rec.get("capture_group_id"), fps=fps,
            times=frames / fps, world=world[:, KEEP], joints=KEEP,
            reps=[dict(r, start_s=r["first"] / fps, end_s=r["last"] / fps) for r in reps] if reps else None,
            video_form_target=seven_labels.get(rec["source_path"]) if rec["source_id"] == "seven" else None,
            pose_cache=str(Path(path).relative_to(ROOT)),
        ))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "recordings.pkl", "wb") as f:
        pickle.dump(dict(schema="rep_dataset_v1", index=str(INDEX.relative_to(ROOT)), joints=KEEP, recordings=out), f)
    summary = defaultdict(int)
    for r in out:
        summary[(r["source_id"], r["partition"], r["reps"] is not None)] += 1
    print("recordings", len(out), "missing", len(missing), missing[:5])
    for k, v in sorted(summary.items()):
        print(k, v)


if __name__ == "__main__":
    main()
