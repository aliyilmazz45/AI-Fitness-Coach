"""Bounded G5 QA pilot from audited sources, not training or final evaluation.

No download, camera capture, split creation or label propagation. Derived arrays
and sample-level provenance remain in ignored local data/results directories.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np

from ai_fitness_coach.features.world import (
    SCHEMA, FEATURE_DIM, causal_resample, encode_sequence, load_config,
)
from ai_fitness_coach.pose.landmarker import PoseEstimator

AUDIT = ROOT / "results/g4_data_audit"
OUTPUT = ROOT / "data/interim/g5_pose_pilot"
REPORT = ROOT / "results/g5_pose_pilot"


def rows(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_sources():
    seven = rows("seven_candidates.csv")
    videos = rows("video_manifest.csv")
    arrays = rows("pose_array_manifest.csv")
    reps = rows("repetition_view_manifest.csv")
    quarantine_paths = {r["local_path"] for r in rows("repetition_view_quarantine.csv")}
    selected = []
    for number in range(1, 8):
        exercise = f"E{number:02d}"
        candidates = [r for r in seven if r["exercise_id"] == exercise
                      and r["quality_status"] == "source_candidate" and r["form_label"] == "correct"]
        chosen = min(candidates, key=lambda r: (r["camera_view"] != "front", r["local_path"]))
        selected.append((chosen, int(float(chosen["frames"]) / 2), "rgb"))
    for number in range(8, 13):
        exercise = f"E{number:02d}"
        candidates = [r for r in videos if r["source_id"] == "rehab24"
                      and r["exercise_id"] == exercise and r["extra_person_flag"] == "0"
                      and r["local_path"] not in quarantine_paths and r["decode_probe"] == "pass"]
        chosen = min(candidates, key=lambda r: r["local_path"])
        # Bounds only locate a short moving span. Unknown index convention means
        # no rep/form ground truth is assigned to extracted frames.
        rep = next(r for r in reps if r["local_path"] == chosen["local_path"]
                   and r["interval_check"] == "in_bounds")
        selected.append((chosen, int(rep["first_frame"]), "rgb"))
    for exercise in ("E01", "E10", "E13"):
        chosen = min((r for r in arrays if r["exercise_id"] == exercise
                      and r["coordinate_space"] == "world_xyz" and r["read_status"] == "pass"),
                     key=lambda r: r["local_path"])
        rep = next(r for r in reps if r["local_path"] == chosen["local_path"]
                   and r["interval_check"] == "in_bounds")
        selected.append((chosen, int(rep["first_frame"]), "legacy_world"))
    if {r["exercise_id"] for r, _, _ in selected} != {f"E{i:02d}" for i in range(1, 14)}:
        raise RuntimeError("Pilot selection must cover all 13 exercise IDs")
    return selected


def extract_rgb(path, start, count, model):
    cap = cv2.VideoCapture(str(path))
    estimator = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {path.name}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Source FPS is unavailable; no assumed timestamps")
        # grab sequentially to avoid uncertain keyframe seeking offsets.
        for _ in range(start):
            if not cap.grab():
                raise RuntimeError("Source ended before pilot span")
        estimator = PoseEstimator(model)
        image, world, dimensions = [], [], None
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Decode failed inside requested pilot span")
            dimensions = [int(frame.shape[1]), int(frame.shape[0])]
            a, b = estimator.predict(frame, (start + i) * 1000 / fps)
            image.append(np.zeros((33, 4), np.float32) if a is None else a)
            world.append(np.zeros((33, 4), np.float32) if b is None else b)
        return np.stack(image), np.stack(world), fps, dimensions
    finally:
        cap.release()
        if estimator is not None:
            estimator.close()


def run(seconds):
    if not np.isfinite(seconds) or not 1 <= seconds <= 6:
        raise ValueError("Pilot duration must be between 1 and 6 seconds per source")
    free = shutil.disk_usage(ROOT).free
    if free < 512 * 2**20:
        raise RuntimeError("At least 512 MiB free space required for bounded pilot")
    config = load_config()
    model = ROOT / "models/pose_landmarker_full.task"
    model_hash = digest(model)
    selections = select_sources()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "summary.json").write_text(json.dumps({"status": "running_not_completed"}), encoding="utf-8")
    started = perf_counter()
    reports = []
    for index, (row, first, kind) in enumerate(selections):
        path = ROOT / row["local_path"]
        source_hash = digest(path)
        if row.get("sha256") and source_hash != row["sha256"]:
            raise RuntimeError("Audited source changed; rerun quality audit before pilot")
        if path.stat().st_size != int(row["bytes"]):
            raise RuntimeError("Audited source size changed")
        if kind == "rgb":
            fps = float(row["fps"])
            count = min(int(seconds * fps), int(row["frames"]) - first)
            if count <= 0:
                raise ValueError("Pilot span is outside the audited video")
            image, world, fps, dimensions = extract_rgb(path, first, count, model)
            pose_version = importlib.metadata.version("mediapipe")
        else:
            # 30 Hz documented by source; pixel-xy array is not loaded/guessed.
            fps, dimensions, image = 30.0, None, None
            count = min(int(seconds * fps), int(row["frames"]) - first)
            raw = np.load(path, mmap_mode="r", allow_pickle=False)
            world = np.array(raw[first:first + count], dtype=np.float32)
            pose_version = "0.10.20_source_documented"
        indices = np.arange(first, first + len(world), dtype=np.int64)
        timestamps = indices.astype(np.float64) / fps
        features = encode_sequence(world, timestamps, coordinate_space="world_xyz",
                                   visibility=config["visibility"], max_gap_s=config["max_gap_s"])
        sampled, grid, fresh = causal_resample(features, timestamps, config["target_hz"],
                                              config["max_resample_age_s"])
        meta = {
            "schema": SCHEMA, "feature_config": config, "source": row,
            "source_sha256": source_hash, "exercise_id": row["exercise_id"],
            "coordinate_space": "world_xyz", "image_coordinate_space": "image_normalized_xy" if image is not None else None,
            "decoded_image_width_height": dimensions, "source_fps": fps,
            "pose_version": pose_version, "model_sha256": model_hash if kind == "rgb" else "source_bundle_unknown",
            "first_frame_0based": int(first), "last_frame_0based": int(indices[-1]),
            "purpose": "qa_pilot_only", "training_labels_assigned": False,
            "split": None, "no_identity_tracking_claim": True,
        }
        name = f"{index:02d}_{row['exercise_id']}_{row['source_id']}"
        arrays = dict(world_landmarks=world, frame_indices=indices, timestamps_s=timestamps,
                      features=features, features_20hz=sampled, timestamps_20hz_s=grid,
                      resample_fresh_mask=fresh, metadata_json=np.array(json.dumps(meta, ensure_ascii=False)))
        if image is not None:
            arrays["image_landmarks"] = image
        target = OUTPUT / f"{name}.npz"
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["features"], features)
            if not np.isfinite(saved["features_20hz"]).all() or saved["features"].shape[1] != FEATURE_DIM:
                raise AssertionError("Invalid saved feature cache")
        entry = {
            "sample": name, "exercise_id": row["exercise_id"], "source_id": row["source_id"],
            "kind": kind, "frames": len(world), "samples_20hz": len(sampled),
            "pose_detected_fraction": float((world[:, :, 3] > 0).any(axis=1).mean()),
            "normalization_valid_fraction": float(features[:, -1].mean()),
            "valid_joint_fraction": float(features[:, 132:165].mean()),
            "fresh_sample_fraction": float(fresh.mean()), "output_bytes": target.stat().st_size,
            "output_sha256": digest(target), "source_sha256": source_hash,
        }
        reports.append(entry)
        print(json.dumps(entry), flush=True)
        # Preserve partial run evidence; no partial report is marked completed.
        (REPORT / "progress.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    summary = {
        "status": "completed_qa_pilot_not_training", "schema": SCHEMA,
        "feature_config_sha256": digest(ROOT / "configs/features.json"),
        "source_count": len(reports), "exercise_ids": sorted({r["exercise_id"] for r in reports}),
        "frames": sum(r["frames"] for r in reports), "free_disk_bytes_before": free,
        "elapsed_s": round(perf_counter() - started, 3), "samples": reports,
        "training_started": False, "final_split_created": False,
        "open_gates": ["REHAB24 indexing", "REHAB24/26 identity overlap", "posture duplicate/session grouping",
                       "full RGB decode", "legacy/live pose domain comparison", "exercise-required-joint quality"],
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=4, help="Per-source span; 1 to 6, default 4")
    run(parser.parse_args().seconds)
