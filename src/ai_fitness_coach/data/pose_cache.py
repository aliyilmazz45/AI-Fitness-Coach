"""Content-addressed full-video pose cache, independent of labels and splits.

Only fully decoded, validated videos are committed. Resume is per video: a
partial video is replayed from frame zero, preserving MediaPipe tracking state.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import zipfile

import cv2
import numpy as np

SCHEMA = "mp33_rgb_native_v1"
BYTES_PER_FRAME = 2 * 33 * 4 * 4 + 8 + 8 + 1


class CacheInvalid(ValueError):
    pass


class ExtractionStopped(RuntimeError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""): digest.update(block)
    return digest.hexdigest()


def cache_key(source_sha256, extractor_spec):
    payload = {"source_sha256": source_sha256, "extractor": extractor_spec, "schema": SCHEMA}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def cache_lock(directory):
    """OS-released lock: a crashed process cannot leave a permanently held lease."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "cache.lock").open("a+b")
    locked = False
    try:
        if handle.seek(0, 2) == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            raise RuntimeError("Another extraction process holds this cache") from exc
        yield
    finally:
        if locked:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def validate_cache(path, key, row, spec):
    """Read every array/CRC; a filename or old run report is not completion proof."""
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"]))
            count = int(row["frames"])
            if (meta["schema"] != SCHEMA or meta["cache_key"] != key
                    or meta["source_sha256"] != row["sha256"] or meta["extractor"] != spec
                    or meta["full_decode_complete"] is not True or meta["decoded_frames"] != count):
                raise CacheInvalid("Cache provenance/completion mismatch")
            if (meta["image_coordinate_space"] != "image_normalized_xy"
                    or meta["world_coordinate_space"] != "world_xyz"):
                raise CacheInvalid("Image/world coordinate spaces cannot be mixed")
            if (meta["width"] != int(row["width"]) or meta["height"] != int(row["height"])
                    or not np.isclose(meta["fps"], float(row["fps"]), rtol=1e-7)):
                raise CacheInvalid("Cache video geometry/FPS mismatch")
            for name in ("image_landmarks", "world_landmarks"):
                array = data[name]
                if array.shape != (count, 33, 4) or array.dtype != np.float32 or not np.isfinite(array).all():
                    raise CacheInvalid("Invalid pose shape/dtype/nonfinite data")
                if np.any((array[:, :, 3] < 0) | (array[:, :, 3] > 1)):
                    raise CacheInvalid("Invalid visibility values")
            detected = data["pose_detected"]
            if detected.shape != (count,) or detected.dtype != bool:
                raise CacheInvalid("Invalid pose detection mask")
            if int(detected.sum()) != meta["pose_detected_frames"]:
                raise CacheInvalid("Pose detection count mismatch")
            if (data["image_landmarks"][~detected].any() or data["world_landmarks"][~detected].any()):
                raise CacheInvalid("Missing observations must be zero with a false mask")
            if data["frame_indices"].dtype != np.int64 or not np.array_equal(data["frame_indices"], np.arange(count, dtype=np.int64)):
                raise CacheInvalid("Missing/reordered source frames")
            times = data["timestamps_s"]
            if times.dtype != np.float64 or not np.array_equal(times, np.arange(count) / meta["fps"]):
                raise CacheInvalid("Invalid native-rate timestamps")
            if meta.get("training_labels_assigned") is not False or meta.get("split") is not None:
                raise CacheInvalid("Pose cache must not assign training labels or splits")
            return meta
    except CacheInvalid:
        raise
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, EOFError) as exc:
        raise CacheInvalid("Unreadable/incomplete pose cache") from exc


def extract_video(source, row, target, spec, estimator_factory, *, should_stop=None,
                  reserve_bytes=2 * 2**30, capture_factory=cv2.VideoCapture):
    """Hash source, reuse a valid cache, or atomically commit one complete video."""
    source, target = Path(source), Path(target)
    before = source.stat()
    fingerprint = (before.st_size, before.st_mtime_ns)
    actual_hash = sha256(source)
    after_hash = source.stat()
    if (before.st_size != int(row["bytes"]) or actual_hash != row["sha256"]
            or (after_hash.st_size, after_hash.st_mtime_ns) != fingerprint):
        raise ValueError("Source changed since audit; no cache reuse or extraction allowed")
    key = cache_key(actual_hash, spec)
    if target.name != key + ".npz":
        raise ValueError("Cache target must match the content/extractor key")
    invalid_reason = None
    if target.exists():
        try:
            meta = validate_cache(target, key, row, spec)
            return dict(status="reused", cache_key=key, frames=meta["decoded_frames"],
                        pose_detected_frames=meta["pose_detected_frames"], output_bytes=target.stat().st_size,
                        elapsed_s=0.0, previous_invalid_cache=None)
        except CacheInvalid as exc:
            invalid_reason = str(exc)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = int(row["frames"])
    if not 0 < count <= 200000:
        raise ValueError("Invalid or unbudgeted video length")
    required = reserve_bytes + count * BYTES_PER_FRAME * 2 + 2**20
    if shutil.disk_usage(target.parent).free < required:
        raise OSError("Insufficient free space for reserved workspace and atomic cache")
    temporary = target.with_suffix(".partial")
    capture = estimator = None
    started = perf_counter()
    try:
        capture = capture_factory(str(source))
        if not capture.isOpened(): raise RuntimeError("Cannot open audited video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0 or not np.isclose(fps, float(row["fps"]), rtol=1e-7):
            raise ValueError("Container FPS differs from audit; no fallback timestamps")
        image = np.zeros((count, 33, 4), dtype=np.float32)
        world = np.zeros_like(image)
        detected = np.zeros(count, dtype=bool)
        estimator = estimator_factory()
        decoded = 0
        while True:
            if should_stop is not None and should_stop():
                raise ExtractionStopped("Budget/interruption reached; current video will restart from zero")
            ok, frame = capture.read()
            if not ok: break
            if decoded >= count: raise ValueError("Decoded more frames than audited header")
            if frame.shape[:2] != (int(row["height"]), int(row["width"])):
                raise ValueError("Decoded image dimensions differ from audit")
            a, b = estimator.predict(frame, decoded * 1000 / fps)
            if (a is None) != (b is None): raise ValueError("Incomplete image/world pose pair")
            if a is not None:
                if np.shape(a) != (33, 4) or np.shape(b) != (33, 4):
                    raise ValueError("Unexpected pose shape")
                image[decoded], world[decoded], detected[decoded] = a, b, True
            decoded += 1
        if decoded != count:
            raise ValueError(f"Full decode mismatch: expected {count}, decoded {decoded}")
        current = source.stat()
        if (current.st_size, current.st_mtime_ns) != fingerprint:
            raise ValueError("Source changed during extraction")
        meta = dict(schema=SCHEMA, cache_key=key, source_sha256=actual_hash, extractor=spec,
                    fps=fps, decoded_frames=decoded, width=int(row["width"]), height=int(row["height"]),
                    full_decode_complete=True, image_coordinate_space="image_normalized_xy",
                    world_coordinate_space="world_xyz", pose_detected_frames=int(detected.sum()),
                    time_basis="frame_index_divided_by_container_fps", variable_frame_rate_validated=False,
                    training_labels_assigned=False, split=None, identity_tracking_verified=False)
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, image_landmarks=image, world_landmarks=world,
                                frame_indices=np.arange(count, dtype=np.int64),
                                timestamps_s=np.arange(count, dtype=np.float64) / fps,
                                pose_detected=detected, metadata_json=np.array(json.dumps(meta, sort_keys=True)))
            handle.flush(); os.fsync(handle.fileno())
        validate_cache(temporary, key, row, spec)
        os.replace(temporary, target)
        return dict(status="extracted", cache_key=key, frames=decoded,
                    pose_detected_frames=int(detected.sum()), output_bytes=target.stat().st_size,
                    elapsed_s=round(perf_counter() - started, 6), previous_invalid_cache=invalid_reason)
    finally:
        if capture is not None: capture.release()
        if estimator is not None: estimator.close()
        temporary.unlink(missing_ok=True)
