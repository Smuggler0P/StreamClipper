"""StreamClipper API + UI server.

Run:  run.bat (after setup.bat)   (or)   .venv\\Scripts\\python -m uvicorn app:app --app-dir backend --port 18400
Open: http://localhost:18400
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import store
import tools  # noqa: F401  ffmpeg + deno from .venv on PATH
from analyze import _peaks, analyze, audio_score
from audio import ProgressivePCM, audio_features
import profiles
from speech import Transcripts, enrich as speech_enrich, prefetch
from ingest import DATA_DIR, ingest, video_id_from_url

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="StreamClipper")
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


@app.middleware("http")
async def local_only(request, call_next):
    """Reject requests whose Host isn't this machine (blocks DNS-rebinding from websites) and
    non-JSON POSTs (blocks cross-site form posts). Idea from the cliplsg project."""
    from fastapi.responses import JSONResponse
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].lower()
    if host.startswith("[") and "]" in host:
        host = host[: host.index("]") + 1]
    if host not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "bad host"}, status_code=403)
    if request.method == "POST" and "application/json" not in (request.headers.get("content-type") or ""):
        return JSONResponse({"detail": "json only"}, status_code=415)
    return await call_next(request)
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


class Scoring(BaseModel):
    """Everything that changes the ranking but needs no new download."""
    lag: float | None = None       # None = auto
    threshold: float = 3.0
    max_clips: int = 20
    per_hour: float = 0            # >0: best N clips per hour instead of max_clips
    pre_context: float = 15
    comment_min_likes: int = 2
    weights: dict[str, float] | None = None   # {"chat", "audio", "comments", "heat"} 0..1
    use_profile: bool = True       # use what we learned from this channel's earlier streams

    def params(self) -> dict:
        w = {k: max(0.0, min(1.0, float(v))) for k, v in (self.weights or {}).items()
             if k in ("chat", "audio", "comments", "heat")}
        return {"lag": self.lag, "threshold": self.threshold, "max_clips": max(1, min(100, self.max_clips)),
                "per_hour": max(0.0, min(60.0, self.per_hour)), "pre_context": self.pre_context,
                "comment_min_likes": max(0, self.comment_min_likes), "weights": w or None,
                "use_profile": self.use_profile}


class AnalyzeRequest(Scoring):
    url: str
    refresh: bool = False          # re-download chat/comments instead of using cache
    audio: bool = True             # analyze streamer audio (streamed in memory, never saved)
    speech: bool = True            # transcribe the top clips (Whisper, from memory)
    speech_clips: int = 20


class RescoreRequest(Scoring):
    id: str


class FeedbackRequest(BaseModel):
    id: str
    start: float
    end: float
    vote: int                      # 1 = good clip, -1 = bad clip, 0 = clear


def _needs_transcripts(vdir: Path, clips: list[dict], n: int, pad: float = 4.0) -> bool:
    tr = Transcripts(vdir)
    return any(tr.missing(c["start"] - pad, c["end"] + pad) for c in clips[:n])


def _valid_id(video_id: str) -> bool:
    return len(video_id) == 11 and video_id.replace("-", "").replace("_", "").isalnum()


VIDEO_KEYS = ("id", "title", "channel", "duration", "thumbnail", "view_count",
              "live_status", "upload_date", "webpage_url", "has_chat_replay")
PART_LABELS = {"chat": "Chat", "comments": "Comments", "audio": "Audio", "speech": "Speech"}


def _channel_prior(info: dict) -> dict | None:
    try:
        return profiles.prior(profiles.channel_key(info), exclude=info.get("id"))
    except Exception:
        traceback.print_exc()
        return None


def _finish_profile(info: dict, result: dict) -> None:
    """Pop the stream's contribution out of the result and merge it into its channel profile."""
    contrib = result.pop("_profile_contrib", None)
    try:
        prof = profiles.save_contribution(info, contrib)
        if prof:
            result.setdefault("channel_profile", {})["saved_streams"] = len(prof.get("streams") or {})
    except Exception:
        traceback.print_exc()


def _set(job_id: str, **kw):
    with LOCK:
        JOBS[job_id].update(kw)


def _run(job_id: str, req: AnalyzeRequest):
    def progress(stage: str, message: str):
        """Several parts run at once; each keeps its own line, shown together in the UI."""
        with LOCK:
            job = JOBS[job_id]
            if stage == "warning":
                job["warnings"].append(message[:300])
                return
            job["stage"] = stage
            if stage == "chat" and message.endswith("messages"):
                chat_done.set()
            if stage in PART_LABELS:
                job["parts"][PART_LABELS[stage]] = message
                job["message"] = "  ·  ".join(f"{k}: {v}" for k, v in job["parts"].items())
            else:
                job["message"] = message

    chat_done = threading.Event()

    def audio_job(info: dict, vdir: Path):
        try:
            feats = audio_features(req.url, vdir, progress, int(info.get("duration") or 0), refresh=req.refresh)
        except Exception as exc:
            progress("warning", f"Audio analysis failed, continuing without it: {exc}")
            return None
        # chat still downloading? show early results from audio + comments right away
        if feats is not None and not chat_done.is_set():
            try:
                early = analyze(info, [], store.load(vdir, "comments", []) or [], req.params(), audio=feats,
                                profile=_channel_prior(info))
                early.pop("_profile_contrib", None)
                early["video"] = {k: info.get(k) for k in VIDEO_KEYS}
                early["partial"] = "Early results from streamer audio and comments. Chat is still downloading; the list will update automatically."
                _set(job_id, partial=early)
            except Exception as exc:
                progress("warning", f"Early results skipped: {exc}")
        # ...and use the wait: transcribe the strongest streamer reactions now
        if feats is not None and req.speech and feats.get("_pcm") is not None and not chat_done.is_set():
            try:
                T = len(feats["loud_max"])
                aud = audio_score(feats, T, 600)
                moments = [pk["peak"] for pk in _peaks(aud, 2.5, 45, req.speech_clips, 20, 30)]
                prefetch(feats["_pcm"], moments, vdir, progress, keep_going=lambda: not chat_done.is_set())
            except Exception as exc:
                progress("warning", f"Speech prefetch skipped: {exc}")
        return feats

    try:
        t0 = time.time()
        # chat, comments and audio all download / analyze at the same time
        data = ingest(req.url, progress, refresh=req.refresh, extra={"audio": audio_job} if req.audio else None)
        audio = (data.get("extra") or {}).get("audio")
        timings = {"download_and_audio": round(time.time() - t0, 1)}
        progress("analyze", f"Analyzing {len(data['messages']):,} chat messages, "
                            f"{len(data['comments']):,} comments" + (" and streamer audio..." if audio else "..."))
        t1 = time.time()
        prof = _channel_prior(data["info"])
        if prof:
            progress("analyze", f"Using the {prof['channel']} channel profile learned from "
                                f"{prof['streams']} earlier stream(s)...")
        result = analyze(data["info"], data["messages"], data["comments"], req.params(), audio=audio, profile=prof)
        _finish_profile(data["info"], result)
        timings["analysis"] = round(time.time() - t1, 1)
        t2 = time.time()
        if req.audio and req.speech and audio is not None:
            pcm = audio.get("_pcm")
            needs = _needs_transcripts(Path(data["dir"]), result["clips"], req.speech_clips)
            if pcm is None and needs:
                # transcribe each clip as soon as its part of the audio has streamed in
                pcm = ProgressivePCM(req.url, int(data["info"].get("duration") or 0), progress)
            try:
                result = speech_enrich(result, pcm, Path(data["dir"]), progress, top_n=req.speech_clips)
            except Exception as exc:
                progress("warning", f"Speech step failed, showing results without it: {exc}")
            del pcm
        if audio is not None:
            audio.pop("_pcm", None)  # free the in-memory audio
        timings["speech"] = round(time.time() - t2, 1)
        timings["total"] = round(time.time() - t0, 1)
        result["timings"] = timings
        result["storage"] = {k: v for k, v in store.compact(Path(data["dir"])).items()}
        result["video"] = {k: data["info"].get(k) for k in VIDEO_KEYS}
        store.save(Path(data["dir"]), "result", result)
        _set(job_id, status="done", stage="done", message="Done", result=result, finished=time.time())
    except Exception as exc:
        traceback.print_exc()
        _set(job_id, status="error", stage="error", message=str(exc), finished=time.time())


@app.post("/api/analyze")
def start(req: AnalyzeRequest):
    vid = video_id_from_url(req.url)
    if not vid:
        raise HTTPException(400, "That doesn't look like a YouTube video / live link.")
    with LOCK:
        running = JOBS.get(vid)
        if running and running["status"] == "running":
            return {"job_id": vid}
        JOBS[vid] = {"status": "running", "stage": "queued", "message": "Starting...",
                     "warnings": [], "result": None, "partial": None, "started": time.time(), "parts": {}}
    threading.Thread(target=_run, args=(vid, req), daemon=True).start()
    return {"job_id": vid}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return {**j, "elapsed": round((j.get("finished") or time.time()) - j["started"], 1)}


@app.get("/api/history")
def history():
    out = []
    for d in sorted(DATA_DIR.glob("*/info.json"), key=lambda p: -p.stat().st_mtime):
        try:
            info = json.loads(d.read_text(encoding="utf-8"))
            out.append({"id": info.get("id"), "title": info.get("title"), "channel": info.get("channel"),
                        "analyzed": store.exists(d.parent, "result")})
        except Exception:
            continue
    return out[:30]


@app.post("/api/rescore")
def rescore(req: RescoreRequest):
    """Re-rank a stream with new weights / threshold / N-per-hour from cached data: no download.
    Speech uses cached transcripts only (new windows are simply shown without a transcript)."""
    if not _valid_id(req.id):
        raise HTTPException(400, "bad video id")
    vdir = DATA_DIR / req.id
    if not (store.exists(vdir, "info") and store.exists(vdir, "messages")):
        raise HTTPException(404, "Analyze this stream first")
    info = store.load(vdir, "info")
    audio = None
    if (vdir / "audio_features.npz").exists():
        import numpy as np
        audio = dict(np.load(vdir / "audio_features.npz"))
    t0 = time.time()
    result = analyze(info, store.load(vdir, "messages") or [], store.load(vdir, "comments") or [],
                     req.params(), audio=audio, profile=_channel_prior(info))
    _finish_profile(info, result)
    result = speech_enrich(result, None, vdir, lambda *_: None)
    result["video"] = {k: info.get(k) for k in VIDEO_KEYS}
    result["timings"] = {"rescore": round(time.time() - t0, 1)}
    store.save(vdir, "result", result)
    return result


@app.get("/api/channels")
def channels():
    """Every channel profile we have, with what was learned."""
    return profiles.list_all()


@app.get("/api/channels/{channel_id}")
def channel(channel_id: str):
    prof = profiles.load(channel_id)
    if not prof:
        raise HTTPException(404, "No profile for this channel yet")
    return profiles.overview(prof)


@app.get("/api/feedback/{video_id}")
def get_feedback(video_id: str):
    if not _valid_id(video_id):
        raise HTTPException(400, "bad video id")
    return store.load(DATA_DIR / video_id, "feedback", []) or []


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    """Remember which clips were good / bad: labels for calibrating the scoring later."""
    if not _valid_id(req.id) or req.vote not in (-1, 0, 1):
        raise HTTPException(400, "bad feedback")
    vdir = DATA_DIR / req.id
    if not vdir.exists():
        raise HTTPException(404, "unknown stream")
    with LOCK:
        votes = [v for v in (store.load(vdir, "feedback", []) or [])
                 if not (abs(v["start"] - req.start) < 1 and abs(v["end"] - req.end) < 1)]
        if req.vote:
            votes.append({"start": round(req.start, 1), "end": round(req.end, 1), "vote": req.vote,
                          "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        store.save(vdir, "feedback", votes)
    return {"ok": True, "votes": len(votes)}


@app.get("/api/result/{video_id}")
def saved_result(video_id: str):
    vdir = DATA_DIR / video_id
    if not _valid_id(video_id) or not store.exists(vdir, "result"):
        raise HTTPException(404, "No saved result for this video")
    return store.load(vdir, "result")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
