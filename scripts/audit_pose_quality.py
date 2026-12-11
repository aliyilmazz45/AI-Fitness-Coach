"""G5 visibility/anchor diagnostics, without form labels, split or training."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from ai_fitness_coach.features.quality import (
    JOINT_INDEX, joint_validity, required_joint_quality, normalization_available,
)


def read(name):
    with (ROOT / "results/g4_data_audit" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fraction(mask):
    return float(np.mean(mask)) if len(mask) else None


def run():
    started = perf_counter()
    profiles_path = ROOT / "configs/exercises.json"
    profiles = {e["id"]: e for e in json.loads(profiles_path.read_text(encoding="utf-8"))["exercises"]}
    reps = read("repetition_view_manifest.csv")
    results = []
    angle_totals = {}
    pilot_paths = sorted((ROOT / "data/interim/g5_pose_pilot").glob("*.npz"))
    extension_report = ROOT / "results/g5_quality_extension/summary.json"
    if extension_report.exists():
        extension = json.loads(extension_report.read_text(encoding="utf-8"))
        if extension["status"] != "completed_visibility_qa_not_training":
            raise RuntimeError("Quality extension exists but has not completed")
        pilot_paths += [ROOT / "data/interim/g5_quality_extension" / r["file"] for r in extension["samples"]]
    for path in pilot_paths:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"]))
            world = data["world_landmarks"]
            profile = profiles[meta["exercise_id"]]
            valid = joint_validity(world, coordinate_space="world_xyz")
            has_image = "image_landmarks" in data
            if has_image:
                valid &= joint_validity(data["image_landmarks"], coordinate_space="image_normalized_xy")
            side = None
            if profile["visibility_policy"] == "source_side":
                # Source subtype is used only for a visibility diagnostic, never
                # to resolve unknown index conventions or assign form ground truth.
                subtypes = {r["source_subtype"] for r in reps if r["local_path"] == meta["source"]["local_path"]
                            and int(r["first_frame"]) <= meta["last_frame_0based"]
                            and int(r["last_frame"]) >= meta["first_frame_0based"]}
                if subtypes == {"left leg"}: side = "left"
                if subtypes == {"right leg"}: side = "right"
            measurable = required_joint_quality(valid, profile, source_side=side)
            normalized = normalization_available(world)
            envelope = valid[:, [JOINT_INDEX[n] for n in profile["required_landmarks"]]].all(axis=1)
            results.append(dict(sample=path.stem, exercise_id=meta["exercise_id"], source_id=meta["source"]["source_id"],
                                scope="short_pilot", frames=len(world), source_side=side,
                                normalized_image_bounds_checked=has_image,
                                required_chain_visible_fraction=fraction(measurable),
                                bilateral_envelope_visible_fraction=fraction(envelope),
                                chain_and_normalization_fraction=fraction(measurable & normalized),
                                visible_chain_but_normalization_blocked_frames=int((measurable & ~normalized).sum()),
                                optional_ear_visible_fraction=fraction(valid[:, JOINT_INDEX["right_ear"]]) if profile["id"] == "E13" else None))
    if {r["exercise_id"] for r in results} != set(profiles):
        raise RuntimeError("Existing short pilot does not cover all 13 profiles")
    world_rows = [r for r in read("pose_array_manifest.csv") if r["coordinate_space"] == "world_xyz"]
    if len(world_rows) != 45:
        raise RuntimeError("Expected 45 audited REHAB26 world arrays")
    for row in world_rows:
        world = np.load(ROOT / row["local_path"], mmap_mode="r", allow_pickle=False)
        if len(world) != int(row["frames"]):
            raise RuntimeError("Array shape changed since audit")
        profile = profiles[row["exercise_id"]]
        valid = joint_validity(world, coordinate_space="world_xyz")
        measurable = required_joint_quality(valid, profile)
        normalized = normalization_available(world)
        results.append(dict(sample=row["local_path"], exercise_id=row["exercise_id"], source_id="rehab26",
                            scope="full_world_array", frames=len(world), source_side=profile.get("trained_side"),
                            normalized_image_bounds_checked=False,
                            required_chain_visible_fraction=fraction(measurable),
                            bilateral_envelope_visible_fraction=fraction(valid[:, [JOINT_INDEX[n] for n in profile["required_landmarks"]]].all(axis=1)),
                            chain_and_normalization_fraction=fraction(measurable & normalized),
                            visible_chain_but_normalization_blocked_frames=int((measurable & ~normalized).sum()),
                            optional_ear_visible_fraction=fraction(valid[:, JOINT_INDEX["right_ear"]]) if profile["id"] == "E13" else None))
        for rep in (r for r in reps if r["local_path"] == row["local_path"]):
            start, end = int(rep["first_frame"]), int(rep["last_frame"]) + 1
            if not 0 <= start < end <= len(world):
                raise ValueError("REHAB26 interval outside world array")
            angle = rep["relative_camera_angle_deg"]
            key = (row["exercise_id"], angle)
            group = angle_totals.setdefault(key, dict(exercise_id=key[0], camera_angle_deg=angle,
                                                     annotated_rep_views=0, annotated_frames=0,
                                                     visible_chain_frames=0, usable_normalized_frames=0))
            group["annotated_rep_views"] += 1
            group["annotated_frames"] += end - start
            group["visible_chain_frames"] += int(measurable[start:end].sum())
            group["usable_normalized_frames"] += int((measurable & normalized)[start:end].sum())
        print(f"Audited {row['exercise_id']} {row['camera_view']} ({len(world)} frames)", flush=True)
    for group in angle_totals.values():
        group["required_chain_visible_fraction"] = group["visible_chain_frames"] / group["annotated_frames"]
        group["chain_and_normalization_fraction"] = group["usable_normalized_frames"] / group["annotated_frames"]
    target = ROOT / "results/g5_pose_quality"
    target.mkdir(parents=True, exist_ok=True)
    summary = dict(status="diagnostics_complete_not_product_acceptance", threshold_candidate=0.7,
                   profile_sha256=hashlib.sha256(profiles_path.read_bytes()).hexdigest(),
                   pilot_samples=len(pilot_paths), full_world_arrays=len(world_rows),
                   full_world_frames=sum(r["frames"] for r in results if r["scope"] == "full_world_array"),
                   elapsed_s=round(perf_counter()-started, 3), samples=results,
                   rehab26_angle_diagnostics=list(angle_totals.values()),
                   limitations=["Visibility is not anatomical accuracy or form correctness",
                                "REHAB26 image dimensions unavailable; no pixel framing claim",
                                "RGB full-dataset extraction pending; pilot is not representative",
                                "No identity tracking, stable-ready gate or learned prediction"])
    (target / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in {"samples", "rehab26_angle_diagnostics"}}))


if __name__ == "__main__":
    run()
