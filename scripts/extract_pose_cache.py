"""Bounded resumable pose extraction from audited Seven/REHAB24 videos only."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
from ai_fitness_coach.data.pose_cache import (
    SCHEMA, BYTES_PER_FRAME, ExtractionStopped, cache_key, cache_lock, extract_video, sha256,
)

CACHE = ROOT / "data/interim/rgb_pose_cache"
REPORT = ROOT / "results/g6_pose_extraction"
STOP_FILE = REPORT / "STOP"


def read(name):
    with (ROOT / "results/g4_data_audit" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def candidate_queue(dataset="all"):
    seven = read("seven_candidates.csv")
    rehab = [r for r in read("video_manifest.csv") if r["source_id"] == "rehab24"]
    if len(seven) != 982 or len(rehab) != 130:
        raise ValueError("G4 source inventory changed; inspect before extracting")
    groups = []
    for source, rows in (("seven", seven), ("rehab24", rehab)):
        if dataset not in {"all", source}: continue
        clean = []
        for row in rows:
            path = (ROOT / row["local_path"]).resolve()
            if not path.is_relative_to((ROOT / "data/raw").resolve()) or path.suffix.lower() != ".mp4":
                raise ValueError("Only local audited raw MP4 files are accepted")
            if row["decode_probe"] != "pass" or not row["sha256"]:
                raise ValueError("Missing audited hash/decode probe")
            if source == "seven" and row["quality_status"] != "source_candidate":
                raise ValueError("Quarantined/redundant Seven file cannot enter extraction queue")
            clean.append(row)
        groups.append(sorted(clean, key=lambda r: (r["exercise_id"], r["local_path"])))
    # Interleave sources so a small calibration batch measures both RGB sources.
    return [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    temporary.replace(path)


def extractor_spec(model):
    return dict(model_sha256=sha256(model), mediapipe_version=importlib.metadata.version("mediapipe"),
                opencv_version=cv2.__version__, num_poses=1, running_mode="VIDEO",
                pose_wrapper_sha256=sha256(ROOT / "src/ai_fitness_coach/pose/landmarker.py"),
                cache_implementation_sha256=sha256(ROOT / "src/ai_fitness_coach/data/pose_cache.py"))


def main(args):
    if args.offset < 0 or args.limit <= 0 or not math.isfinite(args.time_budget_s) or args.time_budget_s <= 0:
        raise ValueError("Positive limit/time budget and nonnegative offset required")
    queue = candidate_queue(args.dataset)
    selected = queue[args.offset:args.offset + args.limit]
    if not selected: raise ValueError("Empty extraction batch")
    free = shutil.disk_usage(ROOT).free
    plan = dict(schema=SCHEMA, candidate_videos=len(queue), selected_videos=len(selected),
                selected_frames=sum(int(r["frames"]) for r in selected),
                candidate_frames=sum(int(r["frames"]) for r in queue), free_disk_bytes=free,
                uncompressed_pose_bytes_estimate=sum(int(r["frames"]) for r in queue) * BYTES_PER_FRAME,
                reserve_bytes=2*2**30, dataset=args.dataset, offset=args.offset, limit=args.limit,
                time_budget_s=args.time_budget_s, training_started=False, final_split_created=False,
                scope="raw pose/full decode cache only, no form/window supervision or identity acceptance")
    if args.dry_run:
        atomic_json(REPORT / "plan.json", plan)
        print(json.dumps(plan, indent=2)); return 0
    if STOP_FILE.exists():
        raise RuntimeError("Extraction STOP file exists; remove it only when ready to resume")
    if free < plan["reserve_bytes"] + 2*plan["uncompressed_pose_bytes_estimate"]:
        raise OSError("Insufficient conservative whole-cache budget plus workspace reserve")
    model = ROOT / "models/pose_landmarker_full.task"
    spec = extractor_spec(model)
    from ai_fitness_coach.pose.landmarker import PoseEstimator
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    report_path = REPORT / "runs" / (run_id + ".json")
    started = perf_counter()
    report = dict(run_id=run_id, status="running_not_completed", plan=plan, extractor=spec, entries=[])

    def save():
        report["elapsed_s"] = round(perf_counter() - started, 3)
        atomic_json(report_path, report)
        atomic_json(REPORT / "latest.json", report)

    with cache_lock(CACHE):
        save()
        try:
            for row in selected:
                if perf_counter() - started >= args.time_budget_s or STOP_FILE.exists():
                    raise ExtractionStopped("Time budget or STOP request reached between videos")
                key = cache_key(row["sha256"], spec)
                target = CACHE / (key + ".npz")
                entry = dict(source_record=row, cache_path=target.relative_to(ROOT).as_posix())
                try:
                    result = extract_video(ROOT / row["local_path"], row, target, spec,
                                           lambda: PoseEstimator(model),
                                           should_stop=lambda: perf_counter() - started >= args.time_budget_s or STOP_FILE.exists())
                    entry.update(result)
                    entry["output_sha256"] = sha256(target)
                    report["entries"].append(entry)
                    save()
                    print(json.dumps({k:v for k,v in entry.items() if k not in {"source_record", "cache_path"}}), flush=True)
                except ExtractionStopped:
                    entry["status"] = "interrupted_video_restart_required"
                    report["entries"].append(entry)
                    raise
                except Exception as exc:
                    entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    report["entries"].append(entry)
                    raise
            report["status"] = "completed_selected_batch_not_full_corpus"
            return_code = 0
        except (ExtractionStopped, KeyboardInterrupt) as exc:
            report.update(status="stopped_resumable", stop_reason=str(exc) or "KeyboardInterrupt")
            return_code = 2
        except Exception as exc:
            report.update(status="failed_resumable", stop_reason=str(exc))
            return_code = 1
        finally:
            report["extracted_videos"] = sum(r["status"] == "extracted" for r in report["entries"])
            report["reused_videos"] = sum(r["status"] == "reused" for r in report["entries"])
            report["completed_videos_in_batch"] = report["extracted_videos"] + report["reused_videos"]
            report["completed_frames_in_batch"] = sum(r.get("frames", 0) for r in report["entries"] if r["status"] in {"extracted", "reused"})
            save()
    print(json.dumps({k:v for k,v in report.items() if k not in {"entries", "extractor", "plan"}}), flush=True)
    return return_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "seven", "rehab24"), default="all")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2, help="Maximum candidate videos visited, including reused caches")
    parser.add_argument("--time-budget-s", type=float, default=300)
    parser.add_argument("--dry-run", action="store_true")
    raise SystemExit(main(parser.parse_args()))
