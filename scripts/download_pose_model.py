"""Fetch the single Full pose bundle used by the simple application."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fetch(name, url, metadata_name=None):
    target = ROOT / "models" / f"{name}.task"
    target.parent.mkdir(exist_ok=True)
    metadata = target.parent / (metadata_name or f"{name}.manifest.json")
    if target.exists():
        if not metadata.exists():
            raise RuntimeError("Existing model has no provenance manifest; inspect it before reusing.")
        expected = json.loads(metadata.read_text(encoding="utf-8"))["sha256"]
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Existing model checksum differs; refusing silent reuse.")
        print(f"Verified {name}; no download.")
        return
    temporary = target.with_suffix(".task.partial")
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    if temporary.stat().st_size < 1000000:
        raise RuntimeError("Unexpectedly small pose bundle; download not accepted.")
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    temporary.replace(target)
    metadata.write_text(json.dumps({"model": name, "version": "float16/1",
                                   "source_url": url, "size_bytes": target.stat().st_size,
                                   "sha256": digest, "checksum_kind": "local SHA256; no upstream digest asserted",
                                   "documentation": "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
                                   "purpose": "pretrained landmark estimation, not exercise classification"}, indent=2), encoding="utf-8")
    print(f"Downloaded {name}: {target.stat().st_size} bytes; SHA256 {digest}")


def main():
    name = "pose_landmarker_full"
    url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/{name}/float16/1/{name}.task"
    fetch(name, url, "pose_model_manifest.json")


if __name__ == "__main__":
    main()
