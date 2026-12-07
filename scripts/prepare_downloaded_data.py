"""Safely extract verified V3 archives and inspect real files without training."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
import re
import shutil
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("prepare_data")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def extract(source_id: str, report: dict):
    archive_path = ROOT / report["local_path"]
    target = (ROOT / "data/raw" / source_id / "extracted").resolve()
    marker = target / "extraction_complete.json"
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved["archive_checksum"] == report["checksum_actual"]:
            LOG.info("%s already extracted from verified archive", source_id)
            return target
        raise ValueError(f"{source_id}: existing extraction belongs to another checksum")
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        expanded = sum(f.file_size for f in members)
        if shutil.disk_usage(ROOT).free < expanded + 5 * 1024**3:
            raise OSError(f"{source_id}: insufficient free disk for {expanded} expanded bytes and reserve")
        destinations = []
        for info in members:
            name = info.filename.replace("\\", "/")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ":" in name or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP path: {name}")
            path = (target / Path(*relative.parts)).resolve()
            if path != target and target not in path.parents:
                raise ValueError(f"Path escaped dataset directory: {name}")
            destinations.append((info, path))
        target.mkdir(parents=True, exist_ok=True)
        LOG.info("%s extracting %d members (%.2f GB)", source_id, len(members), expanded / 1e9)
        for index, (info, path) in enumerate(destinations, 1):
            if info.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".extracting")
            with archive.open(info) as src, temporary.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            if temporary.stat().st_size != info.file_size:
                raise ValueError(f"Wrong extracted size: {info.filename}")
            temporary.replace(path)
            if index % 100 == 0:
                LOG.info("%s extracted %d/%d members", source_id, index, len(members))
    dump(marker, dict(archive_checksum=report["checksum_actual"], expanded_bytes=expanded,
                      member_count=len(members), all_member_crc_verified_by_extraction=True,
                      completed_at_utc=datetime.now(timezone.utc).isoformat()))
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--dataset", choices=["seven", "rehab24", "rehab26", "sitting"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    summary = json.loads((ROOT / "results/downloads/summary.json").read_text(encoding="utf-8"))
    if not summary["passed"]:
        raise ValueError("Resolve download errors before extraction")
    catalog = json.loads((ROOT / "configs/exercises.json").read_text(encoding="utf-8"))["exercises"]
    seven_mapping = {e["source_class_labels"]["seven"]: e["id"] for e in catalog if "seven" in e["source_class_labels"]}
    manifests = []
    inspections = {}
    sources = summary["verified"]
    sitting_report = ROOT / "results/downloads/sitting.json"
    if sitting_report.exists():
        sources = sources + [json.loads(sitting_report.read_text(encoding="utf-8"))]
    for verified in sources:
        source_id = verified["dataset_id"]
        if args.dataset and source_id != args.dataset:
            continue
        if verified["status"] not in {"verified", "verified_existing", "verified_local_zip"}:
            raise ValueError("Source archive is not verified")
        if args.extract:
            target = extract(source_id, verified)
        else:
            target = ROOT / "data/raw" / source_id / "extracted"
            if not (target / "extraction_complete.json").exists():
                raise FileNotFoundError(f"{source_id}: run --extract first")
        files = [p for p in target.rglob("*") if p.is_file() and p.name != "extraction_complete.json"]
        inventory = dict(file_count=len(files), extension_counts=dict(collections.Counter(p.suffix.lower() for p in files)),
                         expanded_bytes=sum(p.stat().st_size for p in files), sample_paths=[p.relative_to(target).as_posix() for p in files[:8]])
        if source_id == "seven":
            counts = collections.Counter()
            unmatched = []
            for path in files:
                if path.suffix.lower() != ".mp4":
                    continue
                normalized = path.relative_to(target).as_posix().lower()
                subject = re.search(r"subject[_ -]?(\d+)", normalized)
                quality = re.search(r"(?:^|[/_ -])(good|bad)(?:[/_. -]|$)", normalized)
                view = re.search(r"(?:^|[/_ -])(front|side|diagonal)(?:[/_. -]|$)", normalized)
                exercise = next((alias for alias in sorted(seven_mapping, key=len, reverse=True)
                                 if re.search(r"(?:^|[/_ -])" + re.escape(alias) + r"(?:[/_. -]|$)", normalized)), None)
                row = dict(source_id=source_id, local_path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                           exercise_id=seven_mapping.get(exercise, ""), source_class=exercise or "",
                           subject_id=f"seven_{int(subject[1]):03}" if subject else "",
                           form_label={"good": "correct", "bad": "incorrect"}.get(quality[1], "unknown") if quality else "unknown",
                           camera_view=view[1] if view else "unknown", annotation_unit="video")
                manifests.append(row)
                if not row["exercise_id"] or not row["subject_id"] or row["form_label"] == "unknown":
                    unmatched.append(row["local_path"])
                counts[(row["exercise_id"], row["form_label"])] += 1
            inventory.update(class_form_counts=[dict(exercise_id=k[0], form_label=k[1], videos=n) for k, n in sorted(counts.items())], unmatched_paths=unmatched)
        elif source_id == "rehab26":
            arrays = []
            invalid = []
            for path in files:
                if path.suffix.lower() != ".npy":
                    continue
                try:
                    arr = np.load(path, mmap_mode="r", allow_pickle=False)
                    if arr.ndim != 3 or tuple(arr.shape[1:]) != (33, 4):
                        raise ValueError(f"unexpected shape {arr.shape}")
                    arrays.append(dict(path=path.relative_to(ROOT).as_posix(), shape=list(arr.shape), dtype=str(arr.dtype),
                                       coordinate_space="image_pixel_xy" if path.stem.endswith("_2d") else "world_xyz" if path.stem.endswith("_3d") else "unrecognized"))
                    del arr
                except (ValueError, OSError) as exc:
                    invalid.append(dict(path=path.relative_to(ROOT).as_posix(), error=str(exc)))
            inventory.update(npy_arrays=arrays, invalid_arrays=invalid)
        elif source_id == "sitting":
            from PIL import Image
            counts = collections.Counter()
            families = collections.defaultdict(set)
            invalid_images = []
            image_rows = []
            for path in files:
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                relative = path.relative_to(target)
                split, label = relative.parts[:2]
                family = path.name.split(".rf.")[0]
                families[family].add(split)
                counts[(split, label)] += 1
                try:
                    with Image.open(path) as img:
                        img.verify()
                except (OSError, ValueError) as exc:
                    invalid_images.append(dict(path=relative.as_posix(), error=str(exc)))
                image_rows.append(dict(local_path=path.relative_to(ROOT).as_posix(), source_label=label,
                                       provided_split=split, original_filename_family=family))
            inventory.update(image_count=sum(counts.values()),
                             split_class_counts=[dict(provided_split=k[0], label=k[1], images=n) for k, n in sorted(counts.items())],
                             filename_family_count=len(families),
                             filename_families_crossing_provided_splits=[k for k, v in families.items() if len(v) > 1],
                             invalid_images=invalid_images, person_ids_available=False,
                             leakage_audit_complete=False, near_duplicate_check="pending")
            with (ROOT / "data/manifests/sitting_images.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(image_rows[0]))
                writer.writeheader()
                writer.writerows(image_rows)
        inspections[source_id] = inventory
        LOG.info("%s real extracted files: %d", source_id, len(files))
    if manifests:
        with (ROOT / "data/manifests/seven_videos.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifests[0]))
            writer.writeheader()
            writer.writerows(manifests)
    inventory_path = ROOT / "results/archive_inventory_v3.json"
    if args.dataset and inventory_path.exists():
        previous = json.loads(inventory_path.read_text(encoding="utf-8"))["datasets"]
        previous.update(inspections)
        inspections = previous
    dump(inventory_path, dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),
         scope="actual extracted files; no model training; video decoding and participant split checks still pending", datasets=inspections))


if __name__ == "__main__":
    main()
