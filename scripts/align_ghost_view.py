"""D81: keep a Ghost guide consistent with the exercise's form camera-angle requirement.

Usage: python -X utf8 scripts/align_ghost_view.py E12

The Ghost is a static guide taken from a source-correct repetition (D38). When
configs/form_view_requirements.json restricts an exercise's body yaw, a Ghost
showing a pose outside that range would guide the user to an angle where form is
reported as unmeasurable. This script keeps the *same physical repetition and
source frame* and switches only to the synchronized camera view of the same
capture whose body yaw lies inside the allowed range (closest to its centre).
No new data, labels or training; canonicalization matches build_ghost_references.
"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ai_fitness_coach.analysis.form_features import FORM_SIGNALS, form_signals  # noqa: E402
from ai_fitness_coach.features.quality import joint_validity  # noqa: E402
from pilot_pose_features import digest  # noqa: E402


def canonical(image, world, width, height):
    valid = joint_validity(image[None], coordinate_space="image_normalized_xy")[0]
    valid &= joint_validity(world[None], coordinate_space="world_xyz")[0]
    xy = image[:, :2] * np.array([width, height])
    mask = valid.copy(); mask[:11] = False
    box = xy[mask]; centre = (box.min(axis=0) + box.max(axis=0)) / 2
    scale = float((box.max(axis=0) - box.min(axis=0)).max())
    out = np.zeros((33, 2), np.float32); out[mask] = (xy[mask] - centre) / scale
    return out, mask


def main(exercise_id):
    req = json.loads((ROOT / "configs/form_view_requirements.json").read_text(encoding="utf-8"))["exercises"][exercise_id]
    if not req.get("restricted"):
        print(json.dumps(dict(exercise_id=exercise_id, changed=False, reason="no view restriction"))); return
    lo, hi = req["allowed_yaw_deg"]
    asset = ROOT / "assets/ghosts" / f"{exercise_id}.json"
    ghost = json.loads(asset.read_text(encoding="utf-8"))
    frame = int(ghost["source_frame_0based"])
    recs = pickle.load(open(ROOT / "data/interim/rep_dataset/recordings.pkl", "rb"))["recordings"]
    current = next(r for r in recs if r["source_path"] == ghost["source_path"])
    if current["partition"] != "train":
        raise ValueError("Ghost source must stay in TRAIN")
    yaw_col = FORM_SIGNALS.index("view_yaw")
    options = []
    for r in recs:
        if r["capture_group_id"] != current["capture_group_id"] or r["exercise_id"] != exercise_id:
            continue
        with np.load(ROOT / r["pose_cache"], allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            idx = int(np.where(z["frame_indices"] == frame)[0][0])
            image, world = z["image_landmarks"][idx], z["world_landmarks"][idx]
        yaw = float(form_signals(world[None])[0, yaw_col])
        options.append((r, meta, image, world, yaw))
        print(r["source_path"], "yaw", round(yaw, 1))
    inside = [o for o in options if np.isfinite(o[4]) and lo <= o[4] <= hi]
    if not inside:
        raise ValueError(f"No synchronized view of frame {frame} inside {lo}-{hi} deg")
    r, meta, image, world, yaw = min(inside, key=lambda o: abs(o[4] - (lo + hi) / 2))
    if r["source_path"] == ghost["source_path"]:
        print(json.dumps(dict(exercise_id=exercise_id, changed=False, yaw=yaw))); return
    if digest(ROOT / r["source_path"]) != meta["source_sha256"]:
        raise ValueError("Source video changed since pose extraction")
    xy, mask = canonical(image, world, meta["width"], meta["height"])
    if mask.sum() < 8:
        raise ValueError("Too few valid body joints in the synchronized view")
    previous = dict(source_path=ghost["source_path"], source_frame_0based=frame, reason="body yaw outside D81 form range")
    ghost.update(xy=xy.tolist(), valid=mask.tolist(), source_path=r["source_path"], source_sha256=meta["source_sha256"],
                 source_image_path=r["source_path"], source_image_sha256=meta["source_sha256"],
                 view_alignment=dict(decision="D81", allowed_yaw_deg=[lo, hi], body_yaw_deg=round(yaw, 1),
                                     same_repetition_and_frame=True, replaced=previous))
    asset.write_text(json.dumps(ghost, indent=2), encoding="utf-8")
    print(json.dumps(dict(exercise_id=exercise_id, changed=True, source=r["source_path"], yaw=round(yaw, 1),
                          valid_body_joints=int(mask.sum()))))


if __name__ == "__main__":
    main(sys.argv[1])
