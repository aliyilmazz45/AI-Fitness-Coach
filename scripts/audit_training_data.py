"""G4: read-only audit of downloaded assets, labels, duplicate and capture groups.

Writes derived manifests/reports only. Does not split, train, relabel or delete raw data.
Video probes are three decoded frames, not a full-video integrity guarantee.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import logging
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("g4_audit")


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle,delimiter=delimiter))


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def duplicate_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        if row.get(key):
            groups[row[key]].append(row["local_path"])
    return [dict(fingerprint=value,paths=paths) for value,paths in groups.items() if len(paths)>1]


def video_probe(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return dict(fps=0,frames=0,width=0,height=0,duration_s=0,
                        decode_probe="open_failed",probed_frame_indices="")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width,height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        indices = sorted({0,max(0,count//2),max(0,count-1)})
        decoded = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame = cap.read()
            decoded.append(bool(ok and frame is not None and frame.size))
        return dict(fps=fps,frames=count,width=width,height=height,
                    duration_s=count/fps if fps>0 else 0,
                    decode_probe="pass" if all(decoded) and count>0 and fps>0 else "probe_failed",
                    probed_frame_indices=";".join(map(str,indices)))
    finally:
        cap.release()


def parse_rehab24_filename(stem):
    # PM_117a / PM_117b are distinct annotated source recordings, not duplicates.
    match = re.fullmatch(r"(PM_\d+[a-z]*)-Camera(17|18)-30fps(-transposed)?",stem)
    if not match:
        raise ValueError(f"Unrecognized REHAB24 filename: {stem}")
    return match.groups()


def npy_probe(path):
    arr = np.load(path,mmap_mode="r",allow_pickle=False)
    if arr.ndim!=3 or arr.shape[1:]!=(33,4):
        raise ValueError(f"Unexpected array shape: {path}, {arr.shape}")
    invalid = low = total = 0
    for start in range(0,len(arr),4096):
        chunk = arr[start:start+4096]
        finite = np.isfinite(chunk).all(axis=2)
        invalid += int((~finite).sum())
        low += int(((chunk[:,:,3]<0.7) | ~finite).sum())
        total += int(finite.size)
    result = dict(frames=len(arr),dtype=str(arr.dtype),invalid_joint_frames=invalid,
                  low_visibility_joint_fraction=low/total if total else 1)
    del arr
    return result


def interval_status(first,last,frame_count):
    if frame_count<=0:
        return "missing_or_unreadable_asset"
    if first<0 or last<first:
        return "invalid_interval"
    return "in_bounds" if last<frame_count else "out_of_bounds"


def dhash(image):
    array = np.asarray(image.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    bits = array[:,1:] > array[:,:-1]
    value = 0
    for bit in bits.ravel():
        value = (value<<1) | int(bit)
    return value


def audit(output, near_distance=4):
    started = perf_counter()
    output.mkdir(parents=True,exist_ok=True)
    catalog = json.loads((ROOT / "configs/exercises.json").read_text(encoding="utf-8"))["exercises"]
    maps = {source:{e["source_exercise_ids"][source]:e["id"] for e in catalog
                    if source in e["source_exercise_ids"]} for source in ("rehab24","rehab26")}
    annotations = {source:read_csv(ROOT / f"data/raw/{source}/metadata/Segmentation.csv",";")
                   for source in maps}
    for source,rows in annotations.items():
        label_key="correctness" if source=="rehab24" else "correctness_score"
        legal_labels={"1","0"} if source=="rehab24" else {"1","5"}
        if any(r[label_key] not in legal_labels or r["exercise_id"] not in maps[source] for r in rows):
            raise ValueError(f"Unknown label/exercise in {source}; do not infer a good/bad label")
    by_record = {source:defaultdict(list) for source in maps}
    for source,rows in annotations.items():
        for row in rows:
            by_record[source][row["video_id"]].append(row)
    videos = []
    issues = []
    for row in read_csv(ROOT / "data/manifests/seven_videos.csv"):
        copy = dict(row)
        copy["recording_id"] = f'{row["subject_id"]}:{row["source_class"]}:{row["form_label"]}'
        copy["capture_group_id"] = "seven:" + copy["recording_id"]
        copy["group_provenance"] = "conservative same subject/exercise/form; camera synchronization not asserted"
        copy["extra_person_flag"] = "unknown"
        videos.append(copy)
    for path in sorted((ROOT / "data/raw/rehab24/extracted").rglob("*.mp4")):
        record,camera,_ = parse_rehab24_filename(path.stem)
        labels = by_record["rehab24"].get(record,[])
        first = labels[0] if labels else {}
        ids = {r["person_id"] for r in labels}
        if len(ids)!=1:
            issues.append(dict(source="rehab24",path=record,reason="missing_or_inconsistent_subject"))
        videos.append(dict(source_id="rehab24",local_path=path.relative_to(ROOT).as_posix(),
                           bytes=path.stat().st_size,exercise_id=maps["rehab24"].get(first.get("exercise_id"),""),
                           source_class=first.get("exercise_id",""),subject_id="rehab24:"+first.get("person_id","unknown"),
                           form_label="per_repetition",camera_view="camera"+camera,annotation_unit="repetition",
                           recording_id=record,capture_group_id="rehab24:"+record,
                           group_provenance="synchronized camera17/camera18 recording identifier",
                           extra_person_flag=";".join(sorted({r["extra_person_in_cam"+camera] for r in labels}))))
    LOG.info("Auditing %d RGB videos with hash and first/middle/last decode probes",len(videos))
    cache_path=output/"video_probe_cache.json"
    cache=json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    for index,row in enumerate(videos,1):
        path = ROOT / row["local_path"]
        stamp=f"{path.stat().st_size}:{path.stat().st_mtime_ns}:{cv2.__version__}:probe3-v1"
        try:
            saved=cache.get(row["local_path"],{})
            if saved.get("stamp")==stamp:
                probe=saved["probe"]
            else:
                probe=dict(sha256=sha256(path),**video_probe(path))
                cache[row["local_path"]]=dict(stamp=stamp,probe=probe)
            row.update(probe)
        except (OSError,cv2.error) as exc:
            row.update(dict(sha256="",fps=0,frames=0,width=0,height=0,duration_s=0,
                            decode_probe="audit_error",probed_frame_indices=""))
            issues.append(dict(source=row["source_id"],path=row["local_path"],reason=str(exc)))
        if index%50==0:
            LOG.info("Video %d/%d",index,len(videos))
            temporary=cache_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(cache),encoding="utf-8"); temporary.replace(cache_path)
    cache_path.write_text(json.dumps(cache),encoding="utf-8")
    write_csv(output/"video_manifest.csv",videos)

    arrays = []
    for path in sorted((ROOT / "data/raw/rehab26/extracted").rglob("*.npy")):
        match = re.fullmatch(r"(ex\d+_[^_]+)_cam([123])_(2d|3d)",path.stem)
        if not match:
            issues.append(dict(source="rehab26",path=path.name,reason="unrecognized_filename")); continue
        record,camera,space = match.groups()
        labels = by_record["rehab26"].get(record,[])
        first = labels[0] if labels else {}
        row = dict(source_id="rehab26",local_path=path.relative_to(ROOT).as_posix(),
                   exercise_id=maps["rehab26"].get(first.get("exercise_id"),""),
                   subject_id="rehab26:"+first.get("person","unknown"),recording_id=record,
                   capture_group_id="rehab26:"+record,camera_view="cam"+camera,
                   coordinate_space="image_pixel_xy" if space=="2d" else "world_xyz",bytes=path.stat().st_size)
        try:
            row.update(npy_probe(path)); row["read_status"]="pass"
        except (ValueError,OSError) as exc:
            row.update(dict(frames=0,dtype="",invalid_joint_frames=0,low_visibility_joint_fraction=1,read_status="failed"))
            issues.append(dict(source="rehab26",path=row["local_path"],reason=str(exc)))
        arrays.append(row)
    write_csv(output/"pose_array_manifest.csv",arrays)
    LOG.info("Audited %d pose arrays",len(arrays))

    # A physical repetition is counted once; its synchronized views are separate rows.
    rep_views = []
    for source,assets in (("rehab24",[r for r in videos if r["source_id"]=="rehab24"]),
                          ("rehab26",[r for r in arrays if r["coordinate_space"]=="world_xyz"])):
        grouped = defaultdict(list)
        for row in assets:
            grouped[row["recording_id"]].append(row)
        for label in annotations[source]:
            record = label["video_id"]
            first,last = int(label["first_frame"]),int(label["last_frame"])
            physical_id = f"{source}:{record}:{first}:{last}"
            form = label["correctness"] if source=="rehab24" else label["correctness_score"]
            if record not in grouped:
                issues.append(dict(source=source,path=record,reason="annotation_without_asset"))
            for asset in grouped[record]:
                orientation = label.get("person_orientation",label.get("cam17_orientation",""))
                if source=="rehab26":
                    offsets={"cam1":0,"cam2":45,"cam3":90}
                    camera_angle = str(offsets[asset["camera_view"]]-int(orientation))
                else:
                    camera_angle = ""  # Preserve source orientation; no invented degree value.
                rep_views.append(dict(source_id=source,physical_rep_id=physical_id,
                    local_path=asset["local_path"],exercise_id=asset["exercise_id"],
                    subject_id=asset["subject_id"] ,capture_group_id=asset["capture_group_id"],
                    camera_view=asset["camera_view"],relative_camera_angle_deg=camera_angle,
                    source_orientation=orientation,source_subtype=label.get("exercise_subtype",""),
                    first_frame=first,last_frame=last,asset_frames=asset["frames"],
                    interval_check=interval_status(first,last,asset["frames"]),
                    frame_indexing="0_based_inclusive" if source=="rehab26" else "source_bounds_verified_index_convention_pending",
                    form_label="correct" if form=="1" else "incorrect",annotation_unit="repetition",
                    error_labels=";".join(filter(None,[label.get("error_description",""),label.get("additional_errors","")]))))
    write_csv(output/"repetition_view_manifest.csv",rep_views)

    images = read_csv(ROOT / "data/manifests/sitting_images.csv")
    clean_paths = {r["local_path"] for r in read_csv(ROOT / "data/manifests/sitting_clean_candidates.csv")}
    hashes = []
    for index,row in enumerate(images,1):
        path = ROOT / row["local_path"]
        item = dict(row)
        item["single_label_candidate"] = path.as_posix() in clean_paths or row["local_path"] in clean_paths
        try:
            item["sha256"] = sha256(path)
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                item.update(width=image.width,height=image.height,
                            pixel_sha256=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest(),read_status="pass")
                rotations = [dhash(image.rotate(angle,expand=True)) for angle in (0,90,180,270)]
                item["dhash_rotations"] = ";".join(f"{v:016x}" for v in rotations)
                hashes.append(rotations)
        except (OSError,ValueError) as exc:
            item.update(sha256="",pixel_sha256="",width=0,height=0,read_status="failed",dhash_rotations="")
            hashes.append([])
            issues.append(dict(source="sitting",path=row["local_path"],reason=str(exc)))
        images[index-1]=item
    write_csv(output/"sitting_fingerprint_manifest.csv",images)
    # Perceptual similarity proposes review candidates, never asserts identity or relabels.
    near = []
    LOG.info("Comparing sitting rotation-invariant dHash candidates; threshold %d/64 bits",near_distance)
    for i,hash_i in enumerate(hashes):
        if not hash_i:
            continue
        for j in range(i):
            if not hashes[j] or images[i]["original_filename_family"]==images[j]["original_filename_family"]:
                continue
            distance = min((a^b).bit_count() for a in hash_i for b in hashes[j])
            if distance<=near_distance:
                near.append(dict(path_a=images[j]["local_path"],path_b=images[i]["local_path"],
                    hamming_distance=distance,crosses_provided_split=images[j]["provided_split"]!=images[i]["provided_split"],
                    conflicting_source_label=images[j]["source_label"]!=images[i]["source_label"],
                    status="review_candidate_not_verified_duplicate"))
    write_csv(output/"sitting_near_duplicate_candidates.csv",near)

    matrix = []
    for ex in catalog:
        for source in ex["candidate_dataset_ids"]:
            source_videos=[r for r in videos if r["exercise_id"]==ex["id"] and r["source_id"]==source]
            source_arrays=[r for r in arrays if r["exercise_id"]==ex["id"] and r["coordinate_space"]=="world_xyz"] if source=="rehab26" else []
            view_reps=[r for r in rep_views if r["source_id"]==source and r["exercise_id"]==ex["id"]]
            physical={r["physical_rep_id"]:r for r in view_reps}
            label_units=source_videos if source=="seven" else list(physical.values())
            assets=source_videos+source_arrays
            matrix.append(dict(exercise_id=ex["id"],exercise=ex["name"],source_id=source,
                asset_count=len(assets),source_subject_count=len({r["subject_id"] for r in assets}),
                correct_label_units=sum(r["form_label"]=="correct" for r in label_units),
                incorrect_label_units=sum(r["form_label"]=="incorrect" for r in label_units),
                label_unit="video" if source=="seven" else "physical_repetition",
                physical_repetitions=len(physical) if source!="seven" else "unknown",
                repetition_view_rows=len(view_reps),out_of_bounds_rep_views=sum(r["interval_check"]!="in_bounds" for r in view_reps),
                detailed_error_labels=source=="rehab26",camera_views=";".join(sorted({r["camera_view"] for r in assets}))))
    write_csv(output/"exercise_source_matrix.csv",matrix)
    exact_pixels=duplicate_groups(images,"pixel_sha256")
    image_by_path={r["local_path"]:r for r in images}
    cross_pixel=[g for g in exact_pixels if len({image_by_path[p]["provided_split"] for p in g["paths"]})>1]
    exact_video=duplicate_groups(videos,"sha256")
    report=dict(stage="G4",date="2026-12-07",elapsed_s=round(perf_counter()-started,2),
        source_counts={"seven_videos":sum(r["source_id"]=="seven" for r in videos),
                       "rehab24_videos":sum(r["source_id"]=="rehab24" for r in videos),
                       "rehab26_arrays":len(arrays),"sitting_images":len(images)},
        all_13_exercises_have_assets=all(any(r["exercise_id"]==e["id"] and r["asset_count"]>0 for r in matrix) for e in catalog),
        video_probe_counts=dict(Counter(r["decode_probe"] for r in videos)),
        video_full_decode_completed=False,total_rgb_duration_s=round(sum(r["duration_s"] for r in videos),2),
        exact_video_duplicate_groups=exact_video,
        physical_repetitions={s:len({r["physical_rep_id"] for r in rep_views if r["source_id"]==s}) for s in maps},
        interval_checks={s:dict(Counter(r["interval_check"] for r in rep_views if r["source_id"]==s)) for s in maps},
        rehab24_extra_person_video_flags=dict(Counter(r["extra_person_flag"] for r in videos if r["source_id"]=="rehab24")),
        rehab26_invalid_joint_frames=sum(r["invalid_joint_frames"] for r in arrays),
        sitting_exact_pixel_duplicate_groups=exact_pixels,sitting_exact_pixel_cross_split_groups=cross_pixel,
        sitting_near_duplicate_candidates=len(near),
        sitting_near_candidates_cross_split=sum(r["crosses_provided_split"] for r in near),
        near_duplicate_status="perceptual review candidates only; false positives possible; no grouping/relabelling asserted",
        participant_independence={"seven":"subject IDs available; all subject views must stay together",
            "rehab24_vs_rehab26":"unresolved; different IDs do not prove different people",
            "sitting":"person IDs unavailable; filename/pixel grouping does not establish person independence"},
        issues=issues,split_written=False,training_started=False,
        pending=["full RGB decode and precise frame-index convention for REHAB24",
                 "review near-duplicate sitting candidates and person/session provenance",
                 "REHAB24/26 participant alias evidence",
                 "resolve each out-of-bounds repetition view without silently clipping",
                 "G5 common coordinate/pose/version pilot"])
    (output/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    LOG.info("G4 report: %s; %.1fs; no training or split",output/"audit.json",report["elapsed_s"])
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results/g4_data_audit")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    audit(args.output)
