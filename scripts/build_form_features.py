"""Per-unit form features on the frozen current13 label units (D79).

Units are exactly the current13 index bags (same units as the D74/D75 models):
* REHAB24 / REHAB26: one feature vector per repetition view (source frames).
* Seven: one vector per video (video-level label = set-level form).
Only TRAIN/validation; the closed test partition is not part of the index.
Output: data/interim/rep_dataset/form_units.npz (+ .json metadata).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.analysis.form_features import REP_FEATURES, frame_signals, summarize  # noqa: E402

INDEX = ROOT / "results/current13_training/20261210T194145_d0a64d8d/index.json"
DATA = ROOT / "data/interim/rep_dataset/recordings.pkl"


def main():
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    with open(DATA, "rb") as f:
        recordings = {r["source_path"]: r for r in pickle.load(f)["recordings"]}
    cache = {}
    X, meta = [], []
    for bag in index["bags"]:
        rec = recordings[bag["source_path"]]
        if bag["source_path"] not in cache:
            world = np.full((len(rec["world"]), 33, 4), np.nan)
            world[:, rec["joints"]] = rec["world"]
            cache.clear()
            cache[bag["source_path"]] = frame_signals(world)
        sig = cache[bag["source_path"]]
        t = rec["times"]
        if bag["source_id"] == "seven":
            mask = np.ones(len(t), bool)
            unit = "video"
        else:
            first, last = bag["source_first_frame"], bag["source_last_frame"]
            mask = (t >= first / rec["fps"]) & (t <= last / rec["fps"])
            unit = "repetition_view"
        seg = sig[mask]
        duration = float(mask.sum() / rec["fps"])
        X.append(summarize(seg, bag["exercise_id"], duration))
        meta.append(dict(bag_id=bag["bag_id"], source_id=bag["source_id"], source_path=bag["source_path"],
                         exercise_id=bag["exercise_id"], partition=bag["partition"], subject_id=bag["subject_id"],
                         capture_group_id=bag.get("capture_group_id"), physical_rep_id=bag.get("physical_rep_id"),
                         form_target=bag["form_target"], unit=unit, frames=int(mask.sum()),
                         start_s=float(t[mask][0]) if mask.any() else None))
    X = np.vstack(X)
    out = ROOT / "data/interim/rep_dataset"
    np.savez_compressed(out / "form_units.npz", X=X)
    (out / "form_units.json").write_text(json.dumps(dict(features=REP_FEATURES, units=meta, index=str(INDEX.relative_to(ROOT))),
                                                    ensure_ascii=False), encoding="utf-8")
    print("units", X.shape, "nan fraction", float(np.isnan(X).mean()))


if __name__ == "__main__":
    main()
