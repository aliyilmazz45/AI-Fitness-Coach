"""Small view-aware RGB QA extension from already downloaded audited videos."""
import csv
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from pilot_pose_features import digest, extract_rgb


def read(name):
    with (ROOT / "results/g4_data_audit" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def relative_view(row, rep):
    orientation = rep["source_orientation"]
    if orientation not in {"front", "half-profile", "profile", "side"}:
        raise ValueError("Unknown REHAB24 orientation; do not invent a camera view")
    if orientation == "half-profile": return "diagonal"
    if row["camera_view"] == "camera17": return "front" if orientation == "front" else "side"
    if row["camera_view"] == "camera18": return "side" if orientation == "front" else "front"
    raise ValueError("Unknown REHAB24 camera")


def run():
    started = perf_counter()
    profiles = {e["id"]:e for e in json.loads((ROOT / "configs/exercises.json").read_text(encoding="utf-8"))["exercises"]}
    seven, videos, reps = read("seven_candidates.csv"), read("video_manifest.csv"), read("repetition_view_manifest.csv")
    quarantine = {r["local_path"] for r in read("repetition_view_quarantine.csv")}
    chosen = []
    for exercise in ("E02", "E06", "E10", "E11", "E12"):
        preferred = profiles[exercise]["recommended_views"]
        candidates = []
        if exercise in {"E02", "E06"}:
            for row in seven:
                if row["exercise_id"] == exercise and row["form_label"] == "correct":
                    view = row["camera_view"]
                    rank = preferred.index(view) if view in preferred else len(preferred)
                    candidates.append((rank,row,int(int(row["frames"])/2),view))
        else:
            for row in videos:
                if (row["source_id"] != "rehab24" or row["exercise_id"] != exercise
                        or row["extra_person_flag"] != "0" or row["local_path"] in quarantine): continue
                for rep in reps:
                    if (rep["local_path"] != row["local_path"] or rep["form_label"] != "correct"
                            or rep["interval_check"] != "in_bounds"): continue
                    view = relative_view(row,rep)
                    rank = preferred.index(view) if view in preferred else len(preferred)
                    candidates.append((rank,row,int(rep["first_frame"]),view))
        # Different source participants avoid simply repeating the first subject's angle.
        used = set()
        for rank,row,first,view in sorted(candidates,key=lambda x:(x[0],x[1]["local_path"],x[2])):
            if row["subject_id"] in used: continue
            chosen.append((row,first,view));used.add(row["subject_id"])
            if len(used) == 3: break
        if len(used) != 3: raise ValueError("Three eligible source participants required for bounded QA")
    target = ROOT / "data/interim/g5_quality_extension"
    report = ROOT / "results/g5_quality_extension"
    target.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    (report / "summary.json").write_text(json.dumps({"status":"running_not_completed"}),encoding="utf-8")
    model = ROOT / "models/pose_landmarker_full.task"
    model_hash = digest(model)
    entries = []
    for index,(row,first,view) in enumerate(chosen):
        path=ROOT / row["local_path"]
        if digest(path) != row["sha256"]: raise ValueError("Source changed since G4 audit")
        count=min(int(4*float(row["fps"])),int(row["frames"])-first)
        image,world,fps,size=extract_rgb(path,first,count,model)
        meta=dict(source=row,exercise_id=row["exercise_id"],first_frame_0based=first,
                  last_frame_0based=first+count-1,coordinate_space="world_xyz",
                  image_coordinate_space="image_normalized_xy",decoded_image_width_height=size,
                  pose_version=importlib.metadata.version("mediapipe"),model_sha256=model_hash,
                  source_sha256=row["sha256"],recommended_view_candidate=view,
                  purpose="view_visibility_qa_only",training_labels_assigned=False,split=None,
                  source_rep_index_convention_resolved=False if row["source_id"]=="rehab24" else None)
        name=f"ext{index:02d}_{row['exercise_id']}_{row['source_id']}.npz"
        indices=np.arange(first,first+count,dtype=np.int64)
        np.savez_compressed(target/name,world_landmarks=world,image_landmarks=image,
                            frame_indices=indices,timestamps_s=indices/fps,
                            metadata_json=np.array(json.dumps(meta)))
        entry=dict(file=name,exercise_id=row["exercise_id"],frames=count,source_view=view,
                   output_bytes=(target/name).stat().st_size,output_sha256=digest(target/name))
        entries.append(entry);print(json.dumps(entry),flush=True)
    summary=dict(status="completed_visibility_qa_not_training",samples=entries,
                 frames=sum(r["frames"] for r in entries),elapsed_s=round(perf_counter()-started,3))
    (report/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":run()
