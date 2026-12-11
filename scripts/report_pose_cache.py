"""Validate current RGB pose caches and estimate remaining work from real runs."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from extract_pose_cache import ROOT, CACHE, REPORT, candidate_queue, extractor_spec, atomic_json
from ai_fitness_coach.data.pose_cache import BYTES_PER_FRAME, CacheInvalid, cache_key, validate_cache


def run():
    queue = candidate_queue()
    spec = extractor_spec(ROOT / "models/pose_landmarker_full.task")
    valid, invalid, pending = [], [], []
    for row in queue:
        key = cache_key(row["sha256"], spec)
        target = CACHE / (key + ".npz")
        if not target.exists(): pending.append(row); continue
        try:
            meta = validate_cache(target, key, row, spec)
            valid.append(dict(source_id=row["source_id"], exercise_id=row["exercise_id"],
                              cache_key=key, frames=meta["decoded_frames"],
                              pose_detected_frames=meta["pose_detected_frames"],
                              bytes=target.stat().st_size))
        except CacheInvalid as exc:
            invalid.append(dict(cache_key=key, source_id=row["source_id"], reason=str(exc)))
            pending.append(row)
    timings = {}
    for path in sorted((REPORT / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("extractor") != spec: continue
        for entry in record.get("entries", []):
            if entry["status"] == "extracted" and entry.get("elapsed_s", 0) > 0:
                timings[entry["cache_key"]] = entry
    by_source = {}
    estimated_s = 0.0
    estimate_complete = True
    for source in ("seven", "rehab24"):
        observed = [e for e in timings.values() if e["source_record"]["source_id"] == source]
        measured_frames = sum(e["frames"] for e in observed)
        measured_s = sum(e["elapsed_s"] for e in observed)
        remaining_frames = sum(int(r["frames"]) for r in pending if r["source_id"] == source)
        rate = measured_s / measured_frames if measured_frames else None
        remaining_s = rate * remaining_frames if rate is not None else None
        if remaining_s is None: estimate_complete = False
        else: estimated_s += remaining_s
        by_source[source] = dict(measured_videos=len(observed), measured_frames=measured_frames,
                                 measured_extraction_s=round(measured_s, 3), remaining_frames=remaining_frames,
                                 estimated_remaining_s=round(remaining_s, 1) if remaining_s is not None else None)
    total_bytes = sum({r["cache_key"]:r["bytes"] for r in valid}.values())
    completed_frames = sum(r["frames"] for r in valid)
    candidate_frames = sum(int(r["frames"]) for r in queue)
    report = dict(status="current_cache_inventory_not_training_acceptance", candidate_videos=len(queue),
                  candidate_frames=candidate_frames, completed_videos=len(valid), completed_frames=completed_frames,
                  remaining_videos=len(pending), invalid_caches=invalid,
                  unique_cache_files=len({r["cache_key"] for r in valid}), completed_cache_bytes=total_bytes,
                  uncompressed_pose_payload_bytes=candidate_frames*BYTES_PER_FRAME,
                  estimated_full_compressed_bytes=round(total_bytes/completed_frames*candidate_frames) if completed_frames else None,
                  completed_by_source=dict(Counter(r["source_id"] for r in valid)),
                  completed_by_exercise=dict(Counter(r["exercise_id"] for r in valid)), source_timings=by_source,
                  approximate_remaining_hours=round(estimated_s/3600, 2) if estimate_complete else None,
                  time_estimate_range_factor=[0.5, 2.0],
                  estimate_warning="Small hardware/workload-dependent sample; not guaranteed duration or live inference FPS",
                  sources_rehashed_here=False,
                  source_integrity_policy="Actual source SHA is checked on every extract/reuse; inventory checks cache provenance/CRC only",
                  final_split_created=False, training_started=False,
                  remaining_gates=["global participant overlap", "REHAB24 interval indexing",
                                   "posture participant/session provenance", "per-exercise visibility and identity gating"],
                  scope="1112 eligible RGB videos; REHAB26 world arrays and posture images are separate")
    atomic_json(REPORT / "inventory.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__": run()
