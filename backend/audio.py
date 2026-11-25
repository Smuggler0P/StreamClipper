"""Streamer-audio excitement, computed WITHOUT saving any audio to disk.

    yt-dlp (audio only, stdout) -> ffmpeg (decode to 16 kHz mono PCM, stdout) -> numpy, 1 s at a time

Only per-second numbers are kept (loudness, pitch, brightness): ~100 KB for a 3 h stream,
cached as data/<id>/audio_features.npz. The audio itself only ever exists in RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

import tools  # noqa: F401  (puts .venv/Scripts with ffmpeg + deno on PATH)

SR = 16000
VENV_SCRIPTS = Path(sys.executable).parent
# webm/opus streams decode cleanly from a pipe; m4a (DASH) may not
AUDIO_FORMAT = "ba[ext=webm]/ba"          # webm/opus decodes cleanly from a pipe
AUDIO_SORT = "lang,abr:48"                  # ORIGINAL language first (videos can carry ~19 AI dubs), then ~48 kbps
AUDIO_WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2 - 2))   # worker processes


def _ffmpeg() -> str:
    from tools import ensure_ffmpeg
    return ensure_ffmpeg()


def _env() -> dict:
    env = os.environ.copy()
    env["PATH"] = str(VENV_SCRIPTS) + os.pathsep + env.get("PATH", "")  # deno for yt-dlp
    return env


def _ytdlp() -> str:
    exe = VENV_SCRIPTS / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    return str(exe) if exe.exists() else "yt-dlp"


def _f0(frame: np.ndarray) -> float:
    """Rough pitch (Hz) of a short frame via autocorrelation, 0 if unvoiced."""
    frame = frame - frame.mean()
    if not frame.any():
        return 0.0
    n = len(frame)
    spec = np.fft.rfft(frame * np.hanning(n), 2 * n)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
    if ac[0] <= 0:
        return 0.0
    lo, hi = SR // 600, SR // 80          # 80-600 Hz: speaking to screaming
    seg = ac[lo:hi]
    k = int(np.argmax(seg))
    if seg[k] / ac[0] < 0.35:              # weak periodicity -> noise / music / unvoiced
        return 0.0
    return SR / (lo + k)


def second_features(x: np.ndarray) -> tuple[float, float, float, float]:
    """x: 1 s of float audio. Returns (loud_max_db, loud_mean_db, centroid_hz, f0_hz)."""
    frames = x[: len(x) // 1600 * 1600].reshape(-1, 1600)          # 100 ms frames
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-10)
    db = 20 * np.log10(rms + 1e-10)
    loud_max, loud_mean = float(db.max()), float(db.mean())
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    centroid = float((mag * freqs).sum() / (mag.sum() + 1e-9))
    loudest = frames[int(np.argmax(rms))][:800]                     # 50 ms of the loudest frame
    return loud_max, loud_mean, centroid, _f0(loudest)


# --------------------------------------------------------------------------- #
# Sound events (YAMNet, 521 AudioSet classes, ~170x real-time on CPU)
# --------------------------------------------------------------------------- #
MODELS = Path(__file__).resolve().parent.parent / "models"
SOUND_GROUPS = {
    "shout": {"Shout", "Yell", "Screaming", "Battle cry", "Children shouting", "Whoop", "Bellow", "Wail, moan", "Gasp"},
    "laugh": {"Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter", "Breathing"},
    "cheer": {"Cheering", "Applause", "Crowd", "Clapping", "Hubbub, speech noise, speech babble", "Children playing"},
    "speech": {"Speech", "Conversation", "Narration, monologue", "Male speech, man speaking", "Female speech, woman speaking"},
    "music": {"Music", "Musical instrument", "Pop music", "Hip hop music", "Electronic music", "Song", "Singing"},
}
SOUND_KEYS = list(SOUND_GROUPS)
_breathing = "Breathing"  # weak laugh cue, counted at half weight


SOUND_MODEL = "yamnet_float_v1"     # bump to invalidate cached sound tags
YAMNET_FLOAT = MODELS / "yamnet_float.tflite"
YAMNET_SHA256 = "141fba1cdaae842c816f28edc4937e8b4f0af4c8df21862ccc6b52dc567993c3"
YAMNET_URL = "https://tfhub.dev/google/lite-model/yamnet/tflite/1?lite-format=tflite"
YAMNET_WIN = 15600                  # samples per YAMNet window (0.975 s): one window per second


def _class_index() -> dict[str, int]:
    names = json.loads((MODELS / "yamnet_classes.json").read_text(encoding="utf-8"))
    return {n: i for i, n in enumerate(names)}


def ensure_float_model() -> Path:
    """Google's float YAMNet (16 MB), downloaded once and checksum-pinned.
    MediaPipe's yamnet.tflite is int8 inside: scores come in 1/256 steps, which hides faint
    laughter under game audio. The float model sees it."""
    if not YAMNET_FLOAT.exists():
        import urllib.request
        with urllib.request.urlopen(YAMNET_URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != YAMNET_SHA256:
            raise RuntimeError("YAMNet model checksum mismatch; refusing to use it")
        tmp = YAMNET_FLOAT.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(YAMNET_FLOAT)
    return YAMNET_FLOAT


class SoundTagger:
    """Per-second probabilities of shouting / laughter / cheering / speech / music (float YAMNet via
    LiteRT, one 0.975 s window per second). Falls back to MediaPipe's int8 YAMNet if LiteRT is missing."""

    def __init__(self):
        idx = _class_index()
        self.groups = [[idx[n] for n in SOUND_GROUPS[k] if n in idx] for k in SOUND_KEYS]
        self.half = {idx[_breathing]} if _breathing in idx else set()
        try:
            from ai_edge_litert.interpreter import Interpreter
            it = Interpreter(model_path=str(ensure_float_model()), num_threads=1)
            self.inp = it.get_input_details()[0]["index"]
            it.resize_tensor_input(self.inp, [YAMNET_WIN])
            it.allocate_tensors()
            self.out = next(o["index"] for o in it.get_output_details() if o["shape"][-1] == 521)
            self.it, self.kind = it, "float"
        except Exception:
            from mediapipe.tasks.python import audio as mpa
            from mediapipe.tasks.python.core import base_options as bo
            from mediapipe.tasks.python.components.containers import audio_data as ad
            self._ad = ad
            opts = mpa.AudioClassifierOptions(base_options=bo.BaseOptions(model_asset_path=str(MODELS / "yamnet.tflite")),
                                              max_results=-1, running_mode=mpa.RunningMode.AUDIO_CLIPS)
            self.clf, self.kind = mpa.AudioClassifier.create_from_options(opts), "int8"

    def _group_max(self, scores: np.ndarray) -> np.ndarray:
        row = np.zeros(len(SOUND_KEYS), dtype=np.float32)
        for j, ids in enumerate(self.groups):
            row[j] = max((scores[i] * (0.5 if i in self.half else 1.0) for i in ids), default=0.0)
        return row

    def tag(self, x: np.ndarray) -> np.ndarray:
        """x: float32 audio (n seconds). Returns (n, len(SOUND_KEYS)) max prob per second."""
        n = len(x) // SR
        out = np.zeros((n, len(SOUND_KEYS)), dtype=np.float32)
        if n == 0:
            return out
        if self.kind == "float":
            for i in range(n):
                self.it.set_tensor(self.inp, np.ascontiguousarray(x[i * SR: i * SR + YAMNET_WIN], dtype=np.float32))
                self.it.invoke()
                out[i] = self._group_max(self.it.get_tensor(self.out).reshape(-1)[:521])
            return out
        res = self.clf.classify(self._ad.AudioData.create_from_array(x.astype(np.float64), SR))
        for r in res:
            sec = int(r.timestamp_ms / 1000)
            if sec < n:
                scores = np.zeros(521)
                for c in r.classifications[0].categories:
                    scores[c.index] = c.score
                out[sec] = np.maximum(out[sec], self._group_max(scores))
        return out


_PROC_TAGGER = None
_PROC_TAGGER_OK = True


def _proc_init():
    """Runs once in each audio worker process."""
    global _PROC_TAGGER, _PROC_TAGGER_OK
    try:
        _PROC_TAGGER = SoundTagger()
    except Exception:
        _PROC_TAGGER, _PROC_TAGGER_OK = None, False


def _proc_block(blk: np.ndarray):
    """Loudness/pitch per second + sound tags for one block of int16 audio (in a worker process)."""
    x = blk.astype(np.float32) / 32768.0
    n = len(x) // SR
    feats = [second_features(x[i * SR:(i + 1) * SR]) for i in range(n)]
    tags = _PROC_TAGGER.tag(x[: n * SR]) if _PROC_TAGGER is not None else None
    return feats, tags


def _stream_pcm(url: str):
    """Yield (int16 chunk) blocks of decoded mono 16 kHz audio straight from YouTube."""
    p1 = subprocess.Popen([_ytdlp(), "-q", "--no-warnings", "--no-part", "--ffmpeg-location", _ffmpeg(),
                           "-f", AUDIO_FORMAT, "-S", AUDIO_SORT, "-o", "-", url],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_env())
    p2 = subprocess.Popen([_ffmpeg(), "-loglevel", "error", "-i", "pipe:0", "-vn", "-ac", "1",
                           "-ar", str(SR), "-f", "s16le", "pipe:1"],
                          stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p1.stdout.close()
    chunk = SR * 2 * 30           # 30 s of int16
    buf = b""
    try:
        while True:
            data = p2.stdout.read(chunk)
            if not data:
                break
            buf += data
            n = len(buf) // (SR * 2)
            if n:
                yield np.frombuffer(buf[: n * SR * 2], dtype=np.int16).copy()
                buf = buf[n * SR * 2:]
    finally:
        p2.kill()
        p1.kill()
        p2.wait()
        p1.wait()


class ProgressivePCM:
    """Decoded audio that fills up in the background while it streams (RAM only, never on disk).
    Readers call wait_until(seconds) and then slice it like an array, so speech recognition can
    start on early clips while later parts of the stream are still arriving."""

    def __init__(self, url: str, duration: int, progress: Callable[[str, str], None]):
        self.buf = np.zeros(int((max(duration, 1) + 10) * SR), dtype=np.int16)
        self.n, self.done, self.duration, self.progress = 0, False, duration, progress
        self.cv = threading.Condition()
        threading.Thread(target=self._run, args=(url,), daemon=True).start()

    def _run(self, url: str):
        last = 0.0
        try:
            for blk in _stream_pcm(url):
                with self.cv:
                    if self.n + len(blk) > len(self.buf):
                        self.buf = np.concatenate([self.buf, np.zeros(len(blk) + 60 * SR, dtype=np.int16)])
                    self.buf[self.n:self.n + len(blk)] = blk
                    self.n += len(blk)
                    self.cv.notify_all()
                if time.time() - last > 1.5:
                    last = time.time()
                    self.progress("audio", f"re-streaming audio for speech: {self.n // SR // 60} of "
                                           f"{self.duration // 60} min (transcribing as it arrives)")
        finally:
            with self.cv:
                self.done = True
                self.cv.notify_all()

    def wait_until(self, sec: float):
        with self.cv:
            while not self.done and self.n < sec * SR:
                self.cv.wait(1.0)

    def __len__(self):
        return self.n if self.done else len(self.buf)

    def __getitem__(self, sl):
        return self.buf[sl]


def load_pcm(url: str, progress: Callable[[str, str], None], duration: int) -> np.ndarray | None:
    """Decode the whole audio into RAM (int16, ~115 MB per hour). Never written to disk."""
    parts, got, last = [], 0, 0.0
    for blk in _stream_pcm(url):
        parts.append(blk)
        got += len(blk) // SR
        if time.time() - last > 1.5:
            last = time.time()
            progress("audio", f"Loading audio into memory for speech analysis... {got // 60} of {duration // 60} min")
    return np.concatenate(parts) if parts else None


def audio_features(url: str, vdir: Path, progress: Callable[[str, str], None],
                   duration: int, refresh: bool = False, keep_pcm: bool = True) -> dict | None:
    """One streaming pass: loudness/pitch/brightness + sound events for every second.
    Returns the features (cached as a tiny .npz) and, if keep_pcm, the decoded audio under
    "_pcm" in RAM only, so the speech step can use it without downloading again."""
    cache = vdir / "audio_features.npz"
    if cache.exists() and not refresh:
        d = np.load(cache)
        out = {k: d[k] for k in d.files}
        if "sound" in out and str(out.get("sound_model", "")) == SOUND_MODEL:
            return out
        progress("audio", "Upgrading cached audio analysis with sound recognition...")

    # each 30 s block is analyzed in a separate worker PROCESS (true parallelism, no GIL),
    # while the next blocks are still downloading
    progress("audio", "streaming (nothing saved to disk)...")
    parts, futures = [], []
    t0, last, got = time.time(), 0.0, 0
    with ProcessPoolExecutor(max_workers=AUDIO_WORKERS, initializer=_proc_init) as pool:
        for blk in _stream_pcm(url):
            futures.append(pool.submit(_proc_block, blk))
            got += len(blk) // SR
            if keep_pcm:
                parts.append(blk)
            if time.time() - last > 1.5:
                last = time.time()
                done = sum(f.done() for f in futures)
                pct = f" ({got / duration:.0%})" if duration else ""
                progress("audio", f"{got // 60} of {duration // 60} min streamed{pct}, "
                                  f"{done * 30 // 60} min analyzed ({AUDIO_WORKERS} processes)")
        progress("audio", "finishing sound recognition...")
        results = [f.result() for f in futures]
    feats = [row for f, _ in results for row in f]
    sounds = [t for f, t in results if t is not None] if all(t is not None for _, t in results) else []

    if len(feats) < 30:
        progress("warning", "Could not stream the audio for this video - continuing with chat only.")
        return None
    arr = np.asarray(feats, dtype=np.float32)
    out = {"loud_max": arr[:, 0], "loud_mean": arr[:, 1], "centroid": arr[:, 2], "f0": arr[:, 3]}
    if sounds:
        out["sound"] = np.concatenate(sounds)[: len(arr)]
        out["sound_model"] = np.array(SOUND_MODEL)
    np.savez_compressed(cache, **out)
    progress("audio", f"{len(feats) // 60} min analyzed in {time.time() - t0:.0f}s")
    if keep_pcm and parts:
        out["_pcm"] = np.concatenate(parts)
    return out
