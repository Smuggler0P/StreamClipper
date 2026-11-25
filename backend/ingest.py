"""Download everything we need about a finished YouTube live stream.

Sources (no video download in phase 1):
  * metadata + "Most replayed" heatmap  -> info.json
  * live chat replay                    -> chat.jsonl (raw yt-dlp output) + messages.json (parsed)
  * top comments                        -> comments.json

Everything is cached under data/<video_id>/ so re-analysis is instant.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from yt_dlp import YoutubeDL

import chat_fast
import store
from tools import ensure_ffmpeg  # also puts .venv/Scripts (ffmpeg, deno) on PATH

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

Progress = Callable[[str, str], None]  # (stage, message)

_ID_PATTERNS = [
    r"(?:v=|/live/|/shorts/|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})",
    r"^([A-Za-z0-9_-]{11})$",
]

INFO_KEYS = [
    "id", "title", "channel", "channel_id", "uploader", "duration", "live_status",
    "was_live", "upload_date", "release_timestamp", "thumbnail", "view_count",
    "like_count", "comment_count", "concurrent_view_count", "heatmap", "webpage_url",
]


def video_id_from_url(url: str) -> str | None:
    url = url.strip()
    for pat in _ID_PATTERNS:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def video_dir(video_id: str) -> Path:
    d = DATA_DIR / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


class _QuietLogger:
    def __init__(self, progress: Progress):
        self.progress = progress

    def debug(self, msg):  # yt-dlp sends normal output here
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        msg = str(msg)
        # yt-dlp's own retry chatter is not useful to the user (it usually recovers)
        if "Retrying" in msg or "Incomplete data received" in msg or "No supported JavaScript runtime" in msg:
            return
        self.progress("warning", msg)

    def error(self, msg):
        self.progress("warning", str(msg))


# --------------------------------------------------------------------------- #
# Metadata, then chat
# --------------------------------------------------------------------------- #
def fetch_info(url: str, vdir: Path, progress: Progress) -> tuple[dict, dict]:
    """Returns (slim info saved to info.json, full yt-dlp info needed to download chat)."""
    progress("metadata", "Reading stream metadata...")
    with YoutubeDL(_chat_opts(vdir, progress)) as ydl:
        info = ydl.extract_info(url, download=False)
    status = info.get("live_status")
    if status in ("is_live", "is_upcoming"):
        raise RuntimeError(f"This stream is '{status}'. Run the analysis after the stream has ended.")
    slim = {k: info.get(k) for k in INFO_KEYS}
    slim["has_chat_replay"] = "live_chat" in (info.get("subtitles") or {})
    store.save(vdir, "info", slim)
    return slim, info


def _chat_opts(vdir: Path, progress: Progress) -> dict:
    def hook(d):
        if d.get("status") == "downloading":
            mb = (d.get("downloaded_bytes") or 0) / 1_048_576
            progress("chat", f"downloading replay, {mb:.0f} MB so far")

    return {
        "skip_download": True,
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],
        "outtmpl": {"default": str(vdir / "raw.%(ext)s")},
        "quiet": True,
        "ffmpeg_location": ensure_ffmpeg(),
        "no_warnings": False,
        "noprogress": True,
        "logger": _QuietLogger(progress),
        "progress_hooks": [hook],
    }


def download_chat(full_info: dict, vdir: Path, progress: Progress, fast: bool = True) -> list[dict]:
    """Download chat replay, parse it to compact messages (gzipped) and delete the raw dump."""
    if store.exists(vdir, "messages"):
        return store.load(vdir, "messages")
    if "live_chat" not in (full_info.get("subtitles") or {}):
        progress("warning", "No chat replay on this video - using comments + heatmap only.")
        store.save(vdir, "messages", [])
        return []
    messages = None
    if fast:
        t0 = time.time()
        try:
            objs = chat_fast.download(full_info["id"], int(full_info.get("duration") or 0), progress)
            progress("chat", "parsing messages...")
            messages = parse_chat_objects(objs)
            del objs
            progress("chat", f"fast download: {len(messages):,} messages in {time.time() - t0:.0f}s")
        except Exception as exc:
            progress("warning", f"Fast chat download failed ({exc}); using the standard downloader.")
            messages = None
    if messages is None:
        raw = vdir / "raw.live_chat.json"
        if not raw.exists():
            progress("chat", "downloading replay (standard)...")
            with YoutubeDL(_chat_opts(vdir, progress)) as ydl:
                ydl.process_info(full_info)
        progress("chat", "parsing messages...")
        messages = parse_chat(raw)
    store.save(vdir, "messages", messages)
    store.compact(vdir)   # raw dump (often 100+ MB) is no longer needed
    progress("chat", f"{len(messages):,} messages")
    return messages


# --------------------------------------------------------------------------- #
# Chat parsing
# --------------------------------------------------------------------------- #
def _runs_to_parts(runs: list) -> tuple[str, list[str]]:
    """Return (plain text, list of emoji tokens). Emoji tokens are either the
    unicode emoji itself or a custom-emoji shortcut like ':face-blue-laughing:'."""
    text, emojis = [], []
    for r in runs or []:
        if "text" in r:
            text.append(r["text"])
        elif "emoji" in r:
            e = r["emoji"]
            if e.get("isCustomEmoji"):
                sc = (e.get("shortcuts") or [e.get("emojiId", "")])[0]
                emojis.append(sc.lower())
            else:
                emojis.append(e.get("emojiId", ""))
    return "".join(text), emojis


def _jsonl_objects(chat_path: Path):
    if not chat_path.exists():
        return
    with chat_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def parse_chat(chat_path: Path) -> list[dict]:
    """Parse yt-dlp's live_chat JSONL file (see parse_chat_objects)."""
    return parse_chat_objects(_jsonl_objects(chat_path))


def parse_chat_objects(objects) -> list[dict]:
    """Flatten replay chat actions into messages:
    {t: seconds-into-video, a: author id, n: author name, x: text, e: [emojis],
     k: kind ('text'|'paid'|'member'), r: role ('owner'|'mod'|'member'|'')}
    Messages are de-duplicated by YouTube's message id (parallel segments overlap)."""
    out: list[dict] = []
    seen_ids: set[str] = set()
    if True:
        for obj in objects:
            replay = obj.get("replayChatItemAction")
            if not replay:
                continue
            try:
                t = int(replay.get("videoOffsetTimeMsec", 0)) / 1000.0
            except (TypeError, ValueError):
                continue
            if t < 0:
                continue
            for act in replay.get("actions", []):
                item = (act.get("addChatItemAction") or {}).get("item") or {}
                for kind_key, kind in (
                    ("liveChatTextMessageRenderer", "text"),
                    ("liveChatPaidMessageRenderer", "paid"),
                    ("liveChatMembershipItemRenderer", "member"),
                ):
                    r = item.get(kind_key)
                    if not r:
                        continue
                    mid = r.get("id")
                    if mid:
                        if mid in seen_ids:
                            continue
                        seen_ids.add(mid)
                    text, emojis = _runs_to_parts((r.get("message") or {}).get("runs"))
                    role = ""
                    for b in r.get("authorBadges") or []:
                        tip = ((b.get("liveChatAuthorBadgeRenderer") or {}).get("tooltip") or "").lower()
                        if "owner" in tip:
                            role = "owner"
                        elif "moderator" in tip and role != "owner":
                            role = "mod"
                        elif "member" in tip and not role:
                            role = "member"
                    out.append({
                        "t": round(t, 2),
                        "a": r.get("authorExternalChannelId", ""),
                        "n": (r.get("authorName") or {}).get("simpleText", ""),
                        "x": text,
                        "e": emojis,
                        "k": kind,
                        "r": role,
                    })
    out.sort(key=lambda m: m["t"])
    return out


# --------------------------------------------------------------------------- #
# Comments
# --------------------------------------------------------------------------- #
def fetch_comments(url: str, vdir: Path, progress: Progress, max_comments: int = 1500) -> list[dict]:
    if store.exists(vdir, "comments"):
        return store.load(vdir, "comments")
    progress("comments", f"fetching top {max_comments}...")
    opts = {
        "skip_download": True,
        "getcomments": True,
        "quiet": True,
        "ffmpeg_location": ensure_ffmpeg(),
        "noprogress": True,
        "logger": _QuietLogger(progress),
        "extractor_args": {"youtube": {
            "comment_sort": ["top"],
            # max-comments, max-parents, max-replies, max-replies-per-thread
            "max_comments": [str(max_comments), str(max_comments), "300", "5"],
        }},
    }
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        comments = [
            {"text": c.get("text", ""), "likes": c.get("like_count") or 0,
             "author": c.get("author", ""), "reply": c.get("parent", "root") != "root"}
            for c in (info.get("comments") or [])
        ]
    except Exception as exc:  # comments disabled etc.
        progress("warning", f"Could not fetch comments: {exc}")
        comments = []
    store.save(vdir, "comments", comments)
    progress("comments", f"{len(comments):,} comments")
    return comments


# --------------------------------------------------------------------------- #
# Orchestration: metadata first, then chat + comments + extra jobs IN PARALLEL
# --------------------------------------------------------------------------- #
def _cached_messages(vdir: Path, progress: Progress) -> list[dict]:
    messages = store.load(vdir, "messages") or []
    progress("chat", f"{len(messages):,} messages")
    return messages


def ingest(url: str, progress: Progress, refresh: bool = False,
           extra: dict[str, Callable] | None = None) -> dict:
    """extra: {name: fn(slim_info, vdir) -> result} run alongside chat and comments
    (used for the audio pass). Results come back under data["extra"][name]."""
    vid = video_id_from_url(url)
    if not vid:
        raise ValueError("Could not find a YouTube video id in that link.")
    vdir = video_dir(vid)
    if refresh:
        for name in ("info", "messages", "comments"):
            store.delete(vdir, name)
        for f in ("chat.jsonl", "raw.live_chat.json"):
            (vdir / f).unlink(missing_ok=True)
    store.compact(vdir)

    cached = store.exists(vdir, "info") and store.exists(vdir, "messages")
    if cached:
        info, full = store.load(vdir, "info"), None
        progress("metadata", "Using cached chat download.")
    else:
        info, full = fetch_info(url, vdir, progress)

    jobs: dict[str, Callable] = {
        "messages": (lambda: _cached_messages(vdir, progress)) if cached else (lambda: download_chat(full, vdir, progress)),
        "comments": lambda: fetch_comments(url, vdir, progress),
    }
    for name, fn in (extra or {}).items():
        jobs[name] = (lambda f=fn: f(info, vdir))

    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futs = {pool.submit(fn): name for name, fn in jobs.items()}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                results[name] = fut.result()
            except Exception as exc:
                errors[name] = exc
    if "messages" in errors:
        raise errors["messages"]
    for name, exc in errors.items():
        progress("warning", f"{name} failed: {exc}")
    return {"info": info, "messages": results.get("messages") or [], "comments": results.get("comments") or [],
            "extra": {k: results.get(k) for k in (extra or {})}, "dir": str(vdir)}
