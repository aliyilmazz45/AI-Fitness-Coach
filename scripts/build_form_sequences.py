"""D80 sequence inputs for the temporal form network (repetition units only).

For every REHAB24/REHAB26 repetition-view bag of the current13 index (same order
and units as form_units.json) the per-frame FORM_SIGNALS of the repetition are
canonicalised to active/passive side and linearly resampled to SEQ_LEN steps.
Seven video (set) units are not included: their label is video level.
Output: data/interim/rep_dataset/form_sequences.npz (X[N,SEQ_LEN,C], unit_row[N]).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.analysis.form_features import _canonical, form_signals  # noqa: E402
from ai_fitness_coach.analysis.form_sequence import SEQ_LEN, resample_segment  # noqa: E402

DATA = ROOT / "data/interim/rep_dataset"


def main():
    meta = json.loads((DATA / "form_units.json").read_text(encoding="utf-8"))
    index = json.loads((ROOT / meta["index"]).read_text(encoding="utf-8"))
    with open(DATA / "recordings.pkl", "rb") as f:
        recordings = {r["source_path"]: r for r in pickle.load(f)["recordings"]}
    bags = {b["bag_id"]: b for b in index["bags"]}
    seqs, rows, current, sig = [], [], None, None
    for row, unit in enumerate(meta["units"]):
        if unit["unit"] != "repetition_view":
            continue
        bag, rec = bags[unit["bag_id"]], recordings[unit["source_path"]]
        if current != unit["source_path"]:
            world = np.full((len(rec["world"]), 33, 4), np.nan)
            world[:, rec["joints"]] = rec["world"]
            sig, current = form_signals(world), unit["source_path"]
        t = rec["times"]
        mask = (t >= bag["source_first_frame"] / rec["fps"]) & (t <= bag["source_last_frame"] / rec["fps"])
        seg = _canonical(sig[mask], unit["exercise_id"])
        seqs.append(resample_segment(seg))
        rows.append(row)
    X = np.stack(seqs).astype(np.float32)
    np.savez_compressed(DATA / "form_sequences.npz", X=X, unit_row=np.array(rows))
    print("sequences", X.shape, "nan fraction", float(np.isnan(X).mean()))


if __name__ == "__main__":
    main()
