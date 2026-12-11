"""D80 counter replay: frozen D79 settings, E13 signal changed to arm_extension.

The E13 change (signal kind + minimum amplitude 8 deg) was chosen on TRAIN
recordings only (results/rep_counter_d80/e13_train_selection in the summary);
validation is replayed once here for all REHAB exercises, so the other
exercises must reproduce the D79 numbers exactly.
"""
from datetime import datetime, timezone
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_rep_counters import full_pose, match_events, run_counter, score  # noqa: E402
from ai_fitness_coach.analysis.live_coach import load_counter_settings  # noqa: E402
from ai_fitness_coach.analysis.rep_signals import exercise_channels  # noqa: E402

OUT = ROOT / "results/rep_counter_d80"
E13_TRAIN_SELECTION = {
    "criterion": "TRAIN macro normalized MAE over 9 REHAB26 E13 recordings (3 persons x 3 cameras)",
    "arm_elevation_10deg_D79": {"nMAE": 0.238, "event_F1": 0.774},
    "wrist_sagittal_6deg": {"nMAE": 0.128, "event_F1": 0.815},
    "wrist_sagittal_8deg_selected": {"nMAE": 0.137, "event_F1": 0.811},
    "wrist_sagittal_10deg": {"nMAE": 0.162, "event_F1": 0.797},
    "wrist_sagittal_12deg": {"nMAE": 0.219, "event_F1": 0.783},
    "why_not_6deg": "difference 0.009 on TRAIN; TRAIN recordings contain no rest periods, so the "
                    "false-count risk of a lower threshold during non-exercise cannot be measured",
}


def main():
    settings, _ = load_counter_settings(ROOT)
    with open(ROOT / "data/interim/rep_dataset/recordings.pkl", "rb") as f:
        recordings = pickle.load(f)["recordings"]
    rows = {"train": [], "validation": []}
    for rec in recordings:
        if not rec.get("reps") or rec["partition"] not in rows:
            continue
        channels = exercise_channels(rec["exercise_id"], full_pose(rec), visibility_threshold=settings.visibility_threshold)
        events = run_counter(rec["exercise_id"], channels, rec["times"], settings)
        rows[rec["partition"]].append(dict(exercise_id=rec["exercise_id"], gt=len(rec["reps"]), pred=len(events),
                                           tp=match_events(events, rec["reps"]), source_path=rec["source_path"]))
    d79 = json.loads((ROOT / "results/rep_counter_d79/summary.json").read_text(encoding="utf-8"))
    report = dict(schema="rep_counter_d80_v1", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  settings=settings.__dict__, e13_train_selection=E13_TRAIN_SELECTION,
                  train=score(rows["train"]), validation=score(rows["validation"]),
                  validation_D79=d79["validation_after"], validation_records=rows["validation"],
                  test_partition_used=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for eid, v in report["validation"].items():
        old = report["validation_D79"][eid]
        print(eid, "MAE", round(old["MAE"], 2), "->", round(v["MAE"], 2), "| F1", round(old["event_F1"], 3), "->",
              round(v["event_F1"], 3), "| nMAE", round(v["normalized_MAE"], 3), "exact", v["exact"], "+-1", v["off_by_one"])


if __name__ == "__main__":
    main()
