"""End-to-end check of the D79 live path on real validation videos.

mode=cache : replays stored MediaPipe image+world landmarks through
             AnalysisSession (fast integration check, same code as live).
mode=video : decodes the real video and runs the real PoseEstimator per frame,
             exactly like CaptureWorker (pose + preparation gate + counter +
             form), and measures latency. Output: results/live_coach_d79/.
The preparation (Ghost/framing/countdown) gate is active, so repetitions done
before 'ready' are intentionally not counted.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_fitness_coach.analysis.session import AnalysisSession  # noqa: E402

EX_DIR = {"E10": "Ex1", "E12": "Ex2", "E08": "Ex3", "E11": "Ex4", "E09": "Ex5", "E01": "Ex6"}


def rehab24_gt(video_path):
    vid = Path(video_path).name.split("-")[0]
    with open(ROOT / "data/raw/rehab24/metadata/Segmentation.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter=";") if r["video_id"] == vid]
    return [(int(r["first_frame"]), int(r["last_frame"]), int(r["correctness"])) for r in rows]


def run_session(exercise_id, frames):
    session = AnalysisSession(ROOT)
    session.configure(0, exercise_id, 1)
    ready_at, events_seen, lat = None, [], []
    snapshot = None
    for t, image, world, size, latency in frames:
        start = perf_counter()
        snapshot = session.update(image, world, t, size, world_valid=world is not None, measurement_allowed=True)
        lat.append((perf_counter() - start) * 1000 + (latency or 0))
        if ready_at is None and snapshot.preparation is not None and snapshot.preparation.measurement_allowed:
            ready_at = t
    final = session.finish()
    events = [dict(index=e.index, started_s=e.started_s, completed_s=e.completed_s, channel=e.channel,
                   form=e.form, reason=e.form_reason) for e in session.coach.counter.events]
    return final, ready_at, events, lat


def cache_frames(cache_path):
    with np.load(ROOT / cache_path, allow_pickle=False) as z:
        image, world = z["image_landmarks"], z["world_landmarks"]
        detected, times = z["pose_detected"], z["timestamps_s"]
        meta = json.loads(str(z["metadata_json"]))
    size = (meta["width"], meta["height"])
    for i in range(len(times)):
        yield float(times[i]), (image[i] if detected[i] else None), (world[i] if detected[i] else None), size, None


def video_frames(video_path, max_frames=None):
    import cv2
    from ai_fitness_coach.pose.landmarker import PoseEstimator
    estimator = PoseEstimator(ROOT / "models/pose_landmarker_full.task")
    cap = cv2.VideoCapture(str(ROOT / video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and i >= max_frames):
                break
            t0 = perf_counter()
            image, world = estimator.predict(frame, i * 1000 / fps)
            yield i / fps, image, world, (frame.shape[1], frame.shape[0]), (perf_counter() - t0) * 1000
            i += 1
    finally:
        cap.release(); estimator.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cache", "video"], required=True)
    ap.add_argument("--video", required=True, help="source video path relative to project root")
    ap.add_argument("--exercise", required=True)
    ap.add_argument("--cache", help="pose cache path (mode=cache)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--out", default="results/live_coach_d79", help="output folder relative to project root")
    a = ap.parse_args()
    frames = cache_frames(a.cache) if a.mode == "cache" else video_frames(a.video, a.max_frames)
    t0 = perf_counter()
    final, ready_at, events, lat = run_session(a.exercise, frames)
    elapsed = perf_counter() - t0
    gt = rehab24_gt(a.video) if "rehab24" in a.video else None
    gt_after_ready = None
    if gt is not None and ready_at is not None:
        gt_after_ready = sum(1 for first, last, _ in gt if last / 30.0 >= ready_at + 0.5)
    out = dict(schema="live_coach_check_d79_v1", mode=a.mode, video=a.video, exercise_id=a.exercise,
               frames=len(lat), elapsed_s=elapsed, processing_fps=len(lat) / elapsed if elapsed else None,
               latency_p50_ms=float(np.percentile(lat, 50)), latency_p95_ms=float(np.percentile(lat, 95)),
               ready_at_s=ready_at, counter=final.counter if final else None, gt_repetitions=len(gt) if gt else None,
               gt_repetitions_after_ready=gt_after_ready, events=events)
    dest = ROOT / a.out; dest.mkdir(parents=True, exist_ok=True)
    name = f"{a.mode}_{a.exercise}_{Path(a.video).stem}.json"
    (dest / name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
