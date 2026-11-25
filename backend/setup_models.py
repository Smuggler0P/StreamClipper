"""One-time download of the models StreamClipper needs (setup.bat runs this). Safe to run again.

  models/yamnet_float.tflite   Google's float YAMNet (sound tags), checksum-pinned
  models/yamnet.tflite         MediaPipe's int8 YAMNet, only a fallback (skipped if it can't be fetched)
  models/whisper/              faster-whisper "base" (what the streamer says), ~140 MB
  models/yamnet_classes.json   ships with the repo
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODELS = Path(__file__).resolve().parent.parent / "models"
MEDIAPIPE_YAMNET = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
MEDIAPIPE_YAMNET_SHA256 = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"


def fetch(url: str, dest: Path, sha256: str | None) -> None:
    if dest.exists():
        print(f"  ok   {dest.name}")
        return
    print(f"  get  {dest.name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{dest.name}: checksum mismatch, not saved")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    print("Models:")
    import audio                      # also puts ffmpeg/deno from .venv on PATH
    audio.ensure_float_model()
    print("  ok   yamnet_float.tflite")
    try:
        fetch(MEDIAPIPE_YAMNET, MODELS / "yamnet.tflite", MEDIAPIPE_YAMNET_SHA256)
    except Exception as exc:          # only used if LiteRT is missing
        print(f"  skip yamnet.tflite (fallback only): {exc}")
    print("  get  whisper base (first time ~140 MB) ...", flush=True)
    import speech
    speech._load("base")
    print("  ok   whisper base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
