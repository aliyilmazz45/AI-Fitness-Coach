"""External counter check on UL-RED (University of Liverpool Rehabilitation Exercise Dataset).

Source: https://datacat.liverpool.ac.uk/2729/  (CC BY 4.0, 10 subjects). Each motion
was recorded once with 1 repetition (R1) and once with 3 repetitions (R3: normal,
fast, slow pace). Only the published repetition count (1 or 3) is used as ground
truth; nothing is annotated by us. Marker-less (Nuitrack, 19 joints, mm) "clean"
AMC files hold joint *positions* per frame; they are mapped to the Pose33 joints the
counter needs (shoulders, elbows, wrists, hips, knees, ankles; head -> nose).

The frozen D80 counter (configs/adaptive_counter.json, rep_signals.SPECS) is run
unchanged: UL-RED is an external test, nothing is tuned on it.
Known protocol differences (reported, not corrected): recordings start/end in a
T-pose with both arms abducted (affects arm-raise counting), exercises are done
without dumbbells, mini squat is a shallower squat variant, depth-sensor skeleton
instead of MediaPipe RGB. Assumed frame rate: 30 fps (Nuitrack default; the AMC
files carry no timestamps).
"""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_rep_counters import run_counter  # noqa: E402
from ai_fitness_coach.analysis.live_coach import load_counter_settings  # noqa: E402
from ai_fitness_coach.analysis.rep_signals import exercise_channels  # noqa: E402

DATA = ROOT / "data/raw/ulred/extracted"
OUT = ROOT / "results/counter_ulred_d80"
FPS = 30.0
MOTIONS = {"BicepCurls": "E03", "SidewaysBend": "E07", "SidewaysLegLift": "E11", "ArmRaise": "E10", "MiniSquat": "E01"}
# Definition difference (found by inspecting S02 joint trajectories; the counter is NOT changed):
# UL-RED counts one repetition = both arms curling together (BicepCurls), a bend to the left
# AND to the right (SidewaysBend), the left AND the right leg (SidewaysLegLift). Our E03
# (alternating curl) counts each arm, E07 each side bend, E11 each leg lift. Both ground
# truths are reported: "ulred_reps" and "side_movements" = reps x SIDE_MOVEMENTS_PER_REP.
SIDE_MOVEMENTS_PER_REP = {"BicepCurls": 2, "SidewaysBend": 2, "SidewaysLegLift": 2, "ArmRaise": 1, "MiniSquat": 1}
MAP = {"Head": 0, "LeftShoulder": 11, "RightShoulder": 12, "LeftElbow": 13, "RightElbow": 14, "LeftWrist": 15,
       "RightWrist": 16, "LeftHip": 23, "RightHip": 24, "LeftKnee": 25, "RightKnee": 26, "LeftAnkle": 27, "RightAnkle": 28}
NAME = re.compile(r"^(?P<motion>[A-Za-z]+)R(?P<reps>\d+)S(?P<subject>\d+)\.amc$")


def read_amc(path):
    frames, current = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith((":", "#")):
            continue
        parts = line.split()
        if len(parts) == 1 and parts[0].isdigit():
            current = {}
            frames.append(current)
        elif current is not None and len(parts) == 4:
            current[parts[0]] = [float(v) for v in parts[1:]]
    world = np.full((len(frames), 33, 4), np.nan)
    for t, frame in enumerate(frames):
        for name, j in MAP.items():
            if name in frame:
                x, y, z = frame[name]
                world[t, j] = (x / 1000.0, -y / 1000.0, -z / 1000.0, 1.0)  # y up -> MediaPipe y down
    hips = np.nanmean(world[:, [23, 24], :3], axis=1, keepdims=True)
    world[..., :3] -= hips  # hip-centred like MediaPipe world landmarks
    return world


def main():
    settings, _ = load_counter_settings(ROOT)
    rows = []
    for path in sorted(DATA.glob("S*/marker-less/clean/*.amc")):
        m = NAME.match(path.name)
        if not m or m["motion"] not in MOTIONS:
            continue
        eid = MOTIONS[m["motion"]]
        world = read_amc(path)
        times = np.arange(len(world)) / FPS
        channels = exercise_channels(eid, world, visibility_threshold=settings.visibility_threshold)
        events = run_counter(eid, channels, times, settings)
        rows.append(dict(file=path.name, motion=m["motion"], exercise_id=eid, subject=int(m["subject"]),
                         gt=int(m["reps"]), gt_side_movements=int(m["reps"]) * SIDE_MOVEMENTS_PER_REP[m["motion"]],
                         pred=len(events), frames=len(world)))
    per = defaultdict(list)
    for r in rows:
        per[(r["exercise_id"], r["motion"], r["gt"])].append(r)
    summary = {}
    for (eid, motion, gt), items in sorted(per.items()):
        err = np.array([r["pred"] - r["gt"] for r in items])
        err_side = np.array([r["pred"] - r["gt_side_movements"] for r in items])
        summary[f"{eid}|{motion}|R{gt}"] = dict(
            recordings=len(items), predictions=[r["pred"] for r in items],
            ulred_reps=dict(gt_each=gt, MAE=float(np.mean(np.abs(err))), exact=float(np.mean(err == 0)),
                            off_by_one=float(np.mean(np.abs(err) <= 1))),
            side_movements=dict(gt_each=items[0]["gt_side_movements"], MAE=float(np.mean(np.abs(err_side))),
                                exact=float(np.mean(err_side == 0)), off_by_one=float(np.mean(np.abs(err_side) <= 1))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(dict(
        schema="counter_ulred_d80_v1", checked_at_utc=datetime.now(timezone.utc).isoformat(), protocol=__doc__,
        subjects=sorted({r["subject"] for r in rows}), settings=settings.__dict__, summary=summary, records=rows),
        indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in summary.items():
        a, b = v["ulred_reps"], v["side_movements"]
        print(k, "n", v["recordings"], "| UL-RED reps: MAE", round(a["MAE"], 2), "exact", round(a["exact"], 2),
              "| side movements (gt", b["gt_each"], "): MAE", round(b["MAE"], 2), "exact", round(b["exact"], 2),
              "+-1", round(b["off_by_one"], 2), v["predictions"])


if __name__ == "__main__":
    main()
