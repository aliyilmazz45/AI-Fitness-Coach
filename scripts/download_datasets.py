"""Download only the approved V3 archives, with resume, hashes and ZIP inventory."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import logging
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import requests

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/downloads"
LOG = logging.getLogger("dataset_download")


def save(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checksum(path: Path, specification: str):
    algorithm, expected = specification.split(":", 1)
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest(), digest.hexdigest() == expected


def zip_inventory(path: Path):
    with zipfile.ZipFile(path) as archive:
        files = archive.infolist()
        for entry in files:
            posix = PurePosixPath(entry.filename.replace("\\", "/"))
            if posix.is_absolute() or ".." in posix.parts or ":" in entry.filename:
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symbolic link in archive: {entry.filename}")
        return dict(member_count=len(files), file_count=sum(not f.is_dir() for f in files),
                    expanded_bytes=sum(f.file_size for f in files),
                    extensions=dict(__import__("collections").Counter(Path(f.filename).suffix.lower() for f in files if not f.is_dir())),
                    sample_paths=[f.filename for f in files if not f.is_dir()][:12],
                    extraction_path_safety_checked=True, all_member_crc_tested=False)


def download(entry: dict):
    dataset = entry["dataset_id"]
    folder = ROOT / "data/raw" / dataset / "archives"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / entry["filename"]
    partial = destination.with_suffix(destination.suffix + ".part")
    status_path = AUDIT / f"{dataset}.json"
    status = dict(dataset_id=dataset, filename=entry["filename"], expected_bytes=entry["size_bytes"],
                  checksum_expected=entry["checksum"], local_path=destination.relative_to(ROOT).as_posix(),
                  started_at_utc=datetime.now(timezone.utc).isoformat(), status="starting")
    save(status_path, status)
    if destination.exists():
        actual, valid = checksum(destination, entry["checksum"])
        if destination.stat().st_size == entry["size_bytes"] and valid:
            status.update(status="verified_existing", checksum_actual=actual, bytes_received=destination.stat().st_size,
                          zip=zip_inventory(destination))
            save(status_path, status)
            LOG.info("%s already downloaded and verified", dataset)
            return status
        raise ValueError(f"{dataset}: existing archive differs; retained for inspection: {destination}")
    if partial.exists() and partial.stat().st_size > entry["size_bytes"]:
        raise ValueError(f"{dataset}: partial file exceeds expected size; retained")
    started = time.monotonic()
    for attempt in range(1, 4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == entry["size_bytes"]:
            break
        headers = {"Accept-Encoding": "identity", "User-Agent": "AI-Fitness-Coach academic dataset downloader"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            LOG.info("%s starting attempt %d at %.1f MB", dataset, attempt, offset / 1e6)
            with requests.get(entry["url"], headers=headers, stream=True, timeout=(25, 60)) as response:
                response.raise_for_status()
                if offset and response.status_code == 206:
                    match = re.match(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or int(match[3]) != entry["size_bytes"]:
                        raise ValueError(f"{dataset}: invalid resume Content-Range")
                    mode = "ab"
                elif response.status_code == 200:
                    mode, offset = "wb", 0
                else:
                    raise ValueError(f"{dataset}: unexpected HTTP status {response.status_code}")
                length = response.headers.get("Content-Length")
                if length and int(length) != entry["size_bytes"] - offset:
                    raise ValueError(f"{dataset}: server content size does not match source manifest")
                received = offset
                last_report = 0.0
                with partial.open(mode) as output:
                    for block in response.iter_content(chunk_size=2 * 1024 * 1024):
                        if not block:
                            continue
                        output.write(block)
                        received += len(block)
                        if received > entry["size_bytes"]:
                            raise ValueError(f"{dataset}: received more bytes than expected")
                        now = time.monotonic()
                        if now - last_report >= 15:
                            status.update(status="downloading", bytes_received=received,
                                          percent=round(100 * received / entry["size_bytes"], 2), attempt=attempt)
                            save(status_path, status)
                            LOG.info("%s %.1f%% (%.0f / %.0f MB)", dataset, status["percent"], received / 1e6, entry["size_bytes"] / 1e6)
                            last_report = now
            if partial.stat().st_size != entry["size_bytes"]:
                raise requests.ConnectionError("Stream ended before expected size")
            break
        except (requests.RequestException, OSError) as exc:
            status.update(status="retry_pending", error=str(exc), attempt=attempt)
            save(status_path, status)
            LOG.warning("%s attempt %d failed: %s", dataset, attempt, exc)
            if attempt == 3:
                raise
            time.sleep(2)
    status.update(status="verifying_checksum", bytes_received=partial.stat().st_size)
    save(status_path, status)
    actual, valid = checksum(partial, entry["checksum"])
    if not valid:
        status.update(status="checksum_failed", checksum_actual=actual)
        save(status_path, status)
        raise ValueError(f"{dataset}: checksum mismatch; partial file retained")
    inventory = zip_inventory(partial)
    partial.replace(destination)
    status.update(status="verified", checksum_actual=actual, zip=inventory,
                  completed_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=round(time.monotonic() - started, 2))
    save(status_path, status)
    LOG.info("%s VERIFIED; %d files, %.2f GB expanded", dataset, inventory["file_count"], inventory["expanded_bytes"] / 1e9)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(AUDIT / "download.log", encoding="utf-8")])
    manifest_path = ROOT / "configs/downloads.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [e for e in manifest["files"] if e["priority"] == "required" and e["filename"].endswith(".zip")]
    outstanding = sum(e["size_bytes"] for e in entries if not (ROOT / "data/raw" / e["dataset_id"] / "archives" / e["filename"]).exists())
    free = shutil.disk_usage(ROOT).free
    if free < outstanding + 10 * 1024**3:
        raise OSError("Insufficient free space for selected archives plus working reserve")
    results, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, entry): entry for entry in entries}
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                result = future.result()
                results.append(result)
                entry.update(local_downloaded=True, local_path=result["local_path"], checksum_verified=True)
            except Exception as exc:
                failures.append(dict(dataset_id=entry["dataset_id"], error=str(exc)))
                LOG.exception("%s failed", entry["dataset_id"])
    save(manifest_path, manifest)
    fieldnames = list(dict.fromkeys(k for entry in manifest["files"] for k in entry))
    with (ROOT / "data/manifests/downloads_v3.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest["files"])
    sitting_path = AUDIT / "sitting.json"
    sitting_status = json.loads(sitting_path.read_text(encoding="utf-8"))["status"] if sitting_path.exists() else "account_export_pending"
    save(AUDIT / "summary.json", dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
         passed=not failures, verified=results, failures=failures, sitting_status=sitting_status))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
