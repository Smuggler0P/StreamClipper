"""Step 3b: what did the streamer SAY? (faster-whisper on the top clips only)

* Audio comes from RAM (decoded during the streaming pass) - never written to disk.
* task="translate" so Hindi / Hinglish / Spanish ... speech comes out as English text
  that the emotion lexicon understands ("goal!", "what!", "oh my god", "no way").
* Uses: spoken reaction cues (small score boost), clip edges snapped to sentence
  boundaries, transcript shown on each clip card.
* Transcripts are cached per clip window in data/<id>/transcripts.json.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

import store
from lexicon import EMOTION_LABELS, STOPWORDS, classify, excitement, tokens

SR = 16000
MODELS = Path(__file__).resolve().parent.parent / "models" / "whisper"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_MODEL = None
_LOCK = threading.Lock()
SPEECH_WORKERS = max(1, min(4, (os.cpu_count() or 4) // 4))
SPEECH_THREADS = max(2, (os.cpu_count() or 4) // SPEECH_WORKERS - 1)


def _model(size: str = "base"):
    global _MODEL
    with _LOCK:
        return _load(size)


def _load(size):
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        # num_workers lets several clips be transcribed at the same time
        _MODEL = WhisperModel(size, device="cpu", compute_type="int8", download_root=str(MODELS),
                              num_workers=SPEECH_WORKERS, cpu_threads=SPEECH_THREADS)
    return _MODEL


def _key(c: dict) -> str:
    return f"{int(c['start'])}-{int(c['end'])}"


def transcribe_window(pcm: np.ndarray, s0: float, s1: float) -> list[dict]:
    a, b = max(0, int(s0 * SR)), min(len(pcm), int(s1 * SR))
    if b - a < SR:
        return []
    x = pcm[a:b].astype(np.float32) / 32768.0
    segs = list(_model().transcribe(x, task="translate", beam_size=1, vad_filter=True,
                                    condition_on_previous_text=False)[0])
    # the voice-activity filter often throws away screaming - exactly the part we want
    if sum(len(sg.text.split()) for sg in segs) < 0.15 * (b - a) / SR:   # (almost) nothing heard
        segs = list(_model().transcribe(x, task="translate", beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False)[0])
    out = []
    for sg in segs:
        text = sg.text.strip()
        if text:
            out.append({"start": round(s0 + sg.start, 2), "end": round(s0 + sg.end, 2), "text": text})
    return out


def _snap(t: float, candidates: list[float], before: float, after: float) -> float:
    near = [c for c in candidates if t - before <= c <= t + after]
    return min(near, key=lambda c: abs(c - t)) if near else t


def _spoken_cue(text: str, prev_text: str, chat_terms: dict) -> list[str]:
    """Why a transcript line counts as a spoken reaction (empty list = it doesn't)."""
    why = [EMOTION_LABELS[e] for e in sorted(classify({"x": text, "e": []}) - {"clip"})]
    toks = tokens({"x": text})
    for tok in toks:
        for term, emo in chat_terms.items():
            if len(term) >= 4 and len(tok) >= 4 and (tok.startswith(term[:4]) and term.startswith(tok[:4])):
                why.append(f'chat word "{term}"')
                break
    # repeated exclamations ("Vini Vini", "goal goal goal", "we got it, we got it") - short lines only
    words = [w.strip(".,!?'\"").lower() for w in text.split()]
    content = [w for w in words if w and w not in STOPWORDS and len(w) >= 2]
    short = len(words) <= 7
    same_as_prev = prev_text and len(prev_text.split()) <= 4 and \
        text.strip(" .!?").lower() == prev_text.strip(" .!?").lower()
    if short and (len(content) != len(set(content)) or same_as_prev):
        why.append("repeated")
    if excitement({"x": text, "e": []}):
        why.append("excited")
    return sorted(set(why))


# --------------------------------------------------------------------------- #
# Coverage cache: which time ranges are already transcribed (any clip can reuse them)
# --------------------------------------------------------------------------- #
class Transcripts:
    def __init__(self, vdir: Path):
        self.vdir = vdir
        self.lock = threading.Lock()
        raw = store.load(vdir, "transcripts", {}) or {}
        if "intervals" in raw:
            self.intervals, self.segments = raw["intervals"], raw["segments"]
        else:  # old format {"start-end": [segments]}
            self.intervals, self.segments = [], []
            for k, segs in raw.items():
                try:
                    a_, b_ = map(float, k.split("-"))
                except ValueError:
                    continue
                self.intervals.append([a_, b_])
                self.segments.extend(segs)
            self._normalize()

    def _normalize(self):
        iv = sorted(self.intervals)
        merged = []
        for a_, b_ in iv:
            if merged and a_ <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b_)
            else:
                merged.append([a_, b_])
        self.intervals = merged
        seen, segs = set(), []
        for sg in sorted(self.segments, key=lambda x: x["start"]):
            k = (round(sg["start"]), sg["text"][:20])
            if k not in seen:
                seen.add(k)
                segs.append(sg)
        self.segments = segs

    def missing(self, a_: float, b_: float) -> list[tuple[float, float]]:
        """Parts of [a_, b_] not transcribed yet."""
        gaps, cur = [], a_
        for x, y in self.intervals:
            if y < cur:
                continue
            if x > b_:
                break
            if x > cur + 1:
                gaps.append((cur, x))
            cur = max(cur, y)
        if cur < b_ - 1:
            gaps.append((cur, b_))
        return [(x, y) for x, y in gaps if y - x >= 2]

    def add(self, a_: float, b_: float, segs: list[dict]):
        with self.lock:
            self.intervals.append([a_, b_])
            self.segments.extend(segs)
            self._normalize()

    def window(self, a_: float, b_: float) -> list[dict]:
        return [sg for sg in self.segments if sg["end"] >= a_ and sg["start"] <= b_]

    def save(self):
        with self.lock:
            store.save(self.vdir, "transcripts", {"intervals": self.intervals, "segments": self.segments})


def transcribe_ranges(pcm: np.ndarray, ranges: list[tuple[float, float]], tr: Transcripts,
                      progress: Callable[[str, str], None], label: str = "clips",
                      keep_going: Callable[[], bool] | None = None) -> int:
    """Transcribe the not-yet-covered parts of `ranges`, SPEECH_WORKERS at a time."""
    todo = []
    for a_, b_ in ranges:
        todo.extend(tr.missing(max(0.0, a_), min(len(pcm) / SR, b_)))
    # merge neighbouring gaps so each Whisper call gets a sensible chunk
    todo.sort()
    merged = []
    for a_, b_ in todo:
        if merged and a_ <= merged[-1][1] + 3 and b_ - merged[-1][0] <= 120:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b_))
        else:
            merged.append((a_, b_))
    if not merged:
        return 0
    _model()
    done = {"n": 0}

    def work(rng):
        try:
            if hasattr(pcm, "wait_until"):   # audio still streaming in: wait for this window only
                pcm.wait_until(rng[1])
            segs = transcribe_window(pcm, *rng)
        except Exception as exc:
            progress("warning", f"Speech recognition failed on one window: {exc}")
            segs = []
        tr.add(rng[0], rng[1], segs)
        done["n"] += 1
        progress("speech", f"{done['n']} of {len(merged)} {label} transcribed ({SPEECH_WORKERS} at a time)")

    with ThreadPoolExecutor(max_workers=SPEECH_WORKERS) as pool:
        # in batches, so an optional prefetch can stop as soon as it is no longer useful
        for i in range(0, len(merged), SPEECH_WORKERS):
            if keep_going and not keep_going():
                break
            list(pool.map(work, merged[i:i + SPEECH_WORKERS]))
    tr.save()
    return done["n"]


def prefetch(pcm: np.ndarray, moments: list[float], vdir: Path, progress: Callable[[str, str], None],
             keep_going: Callable[[], bool] | None = None) -> None:
    """Called as soon as audio is analyzed (while chat may still be downloading):
    transcribe around the strongest streamer reactions so the final step is mostly cached."""
    tr = Transcripts(vdir)
    n = transcribe_ranges(pcm, [(t - 20, t + 40) for t in moments], tr, progress, "top audio moments",
                          keep_going=keep_going)
    if n:
        progress("speech", f"pre-transcribed {n} top audio moments while chat downloads")


def enrich(result: dict, pcm: np.ndarray | None, vdir: Path, progress: Callable[[str, str], None],
           top_n: int = 20, pad: float = 4.0) -> dict:
    tr = Transcripts(vdir)
    clips = result["clips"][:top_n]
    t0 = time.time()
    ranges = [(c["start"] - pad, c["end"] + pad) for c in clips]
    if any(tr.missing(a_, b_) for a_, b_ in ranges):
        if pcm is None:
            progress("warning", "Speech step skipped for some clips: audio not in memory.")
        else:
            n = transcribe_ranges(pcm, ranges, tr, progress)
            progress("speech", f"{n} new windows transcribed in {time.time() - t0:.0f}s (rest from cache)")
    else:
        progress("speech", "all clips already transcribed")

    chat_terms = {t["term"]: t["emotion"] for t in result.get("learned_terms", []) if t.get("emotion")}
    for c in clips:
        if tr.missing(c["start"] - pad, c["end"] + pad):
            continue
        segs = tr.window(c["start"] - pad, c["end"] + pad)
        # spoken reactions near the moment (from 3 s before the cause to the end of the clip)
        cues, prev = [], ""
        for sg in segs:
            inside = not (sg["end"] < c["cause"] - 3 or sg["start"] > c["end"])
            why = _spoken_cue(sg["text"], prev, chat_terms) if inside else []
            prev = sg["text"]
            if why:
                cues.append({"t": sg["start"], "text": sg["text"], "emotions": why})
        # snap clip edges to sentence boundaries so no clip starts/ends mid-word
        starts = [sg["start"] for sg in segs]
        ends = [sg["end"] for sg in segs]
        new_start = _snap(c["start"], [x for x in starts if x <= c["cause"] - 2], 6, 3)
        new_end = _snap(c["end"], [x for x in ends if x >= c["cause"] + 5], 4, 8)
        if new_end - new_start >= 15:
            c["start"], c["end"] = round(new_start, 1), round(new_end, 1)
        c["transcript"] = [sg for sg in segs if c["start"] - 1 <= sg["start"] <= c["end"]][:14]
        c["speech_cues"] = cues[:5]
        c["signals"]["speech_cues"] = len(cues)
        if cues:
            c["score"] = round(c["score"] + min(6.0, 2.0 * len(cues)), 1)
            if "speech" not in c["sources"]:
                c["sources"].append("speech")

    result["clips"].sort(key=lambda c: -c["score"])
    for i, c in enumerate(result["clips"], 1):
        c["rank"] = i
        c["start_fmt"], c["end_fmt"] = _fmt(c["start"]), _fmt(c["end"])
    result["stats"]["speech_clips"] = sum(1 for c in clips if "transcript" in c)
    return result


def _fmt(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
