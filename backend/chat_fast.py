"""Parallel YouTube chat-replay downloader.

yt-dlp fetches the replay as one long chain of requests (each response holds the token
for the next), so a busy 6 h stream can take 45+ minutes. The replay endpoint also takes a
player position (`playerOffsetMs`), so we split the stream into time segments and follow
one chain per segment, many at once. Same data, same endpoint yt-dlp uses.

Gentle by design: a bounded number of concurrent requests, retries with back-off on
429/5xx, and the caller falls back to yt-dlp if anything looks wrong.
"""
from __future__ import annotations

import gzip
import http.client
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0 Safari/537.36")
WORKERS = 16          # concurrent requests (each on its own kept-alive connection)
SEGMENTS = 64         # more segments than workers -> busy and quiet parts balance out


class ChatFastError(RuntimeError):
    pass


_local = threading.local()


def _conn() -> http.client.HTTPSConnection:
    """One kept-alive HTTPS connection per worker thread (no new TLS handshake per request)."""
    c = getattr(_local, "conn", None)
    if c is None:
        c = _local.conn = http.client.HTTPSConnection("www.youtube.com", timeout=30)
    return c


def _drop_conn():
    c = getattr(_local, "conn", None)
    if c is not None:
        try:
            c.close()
        except Exception:
            pass
    _local.conn = None


_API_HEADERS: dict = {}   # set by _setup: YouTube client headers (visitor id, client name/version)


def _request(url: str, body: dict | None = None, retries: int = 5) -> bytes:
    """GET/POST on www.youtube.com with keep-alive, gzip and retries/back-off."""
    if not url.startswith("https://www.youtube.com/"):
        raise ChatFastError("unexpected host")
    path = url[len("https://www.youtube.com"):]
    data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
    headers = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9", "Accept-Encoding": "gzip",
               "Connection": "keep-alive"}
    if data is not None:
        headers.update(_API_HEADERS)
        headers["Content-Type"] = "application/json"
    delay = 1.0
    for attempt in range(retries):
        try:
            c = _conn()
            c.request("POST" if data is not None else "GET", path, body=data, headers=headers)
            r = c.getresponse()
            raw = r.read()
            if r.status in (429, 500, 502, 503, 504):
                raise _Retry(r.status)
            if r.status >= 400:
                raise ChatFastError(f"HTTP {r.status}")
            if r.getheader("Content-Encoding", "") == "gzip":
                raw = gzip.decompress(raw)
            if (r.getheader("Connection", "") or "").lower() == "close":
                _drop_conn()
            return raw
        except (_Retry, http.client.HTTPException, OSError) as exc:
            _drop_conn()
            if attempt < retries - 1:
                time.sleep(delay + random.random())
                delay *= 2
                continue
            raise ChatFastError(f"request failed: {exc}")
    raise ChatFastError("unreachable")


class _Retry(Exception):
    pass


def _json_after(html: str, marker: str):
    i = html.find(marker)
    if i < 0:
        return None
    i = html.find("{", i + len(marker) - 1)
    return json.JSONDecoder().raw_decode(html[i:])[0]


def _setup_ytdlp(video_id: str) -> tuple[str, dict, str, dict]:
    """Same as _setup, but using yt-dlp's own YouTube page/ytcfg parsing and API headers, so it keeps
    working when YouTube changes its pages (it tracks yt-dlp updates). Idea from the cliplsg project."""
    from yt_dlp import YoutubeDL
    from yt_dlp.extractor.youtube import YoutubeBaseInfoExtractor
    from yt_dlp.utils import try_get

    with YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        ie = YoutubeBaseInfoExtractor(ydl)
        html = ie._download_webpage(f"https://www.youtube.com/watch?v={video_id}", video_id, note=False)
        data = ie.extract_yt_initial_data(video_id, html)
        cont = try_get(data, lambda x: x["contents"]["twoColumnWatchNextResults"]["conversationBar"]
                       ["liveChatRenderer"]["continuations"][0]["reloadContinuationData"]["continuation"])
        if not cont:
            raise ChatFastError("this video has no chat replay")
        ytcfg = ie.extract_ytcfg(video_id, html)
        key, ctx = ytcfg["INNERTUBE_API_KEY"], ytcfg["INNERTUBE_CONTEXT"]
        visitor = try_get(ctx, lambda x: x["client"]["visitorData"], str)
        page = ie._download_webpage("https://www.youtube.com/live_chat_replay?continuation=" + cont,
                                    video_id, note=False)
        lc = (ie.extract_yt_initial_data(video_id, page).get("continuationContents") or {}).get(
            "liveChatContinuation") or {}
        # sub-menu item 1 = "Live chat replay" (every message), item 0 = filtered "Top chat"
        ref = try_get(lc, lambda x: x["header"]["liveChatHeaderRenderer"]["viewSelector"]
                      ["sortFilterSubMenuRenderer"]["subMenuItems"][1]["continuation"]["reloadContinuationData"], dict)
        headers = {k: v for k, v in ie.generate_api_headers(ytcfg=ytcfg, visitor_data=visitor).items()
                   if k.lower() not in ("content-type", "user-agent")}
    return key, ctx, (ref or {}).get("continuation") or cont, headers


def setup(video_id: str) -> tuple[str, dict, str]:
    """yt-dlp-based setup, falling back to our own page parser."""
    global _API_HEADERS
    try:
        key, ctx, cont, headers = _setup_ytdlp(video_id)
        _API_HEADERS = headers
        return key, ctx, cont
    except ChatFastError:
        raise
    except Exception:
        _API_HEADERS = {}
        return _setup(video_id)


def _setup(video_id: str) -> tuple[str, dict, str]:
    """Returns (api_key, innertube_context, continuation for the unfiltered 'Live chat replay')."""
    html = _request(f"https://www.youtube.com/watch?v={video_id}&hl=en").decode("utf-8", "replace")
    m = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', html)
    if not m:
        raise ChatFastError("could not read YouTube page config")
    key = m.group(1)
    ctx = _json_after(html, '"INNERTUBE_CONTEXT":')
    data = _json_after(html, "var ytInitialData =") or _json_after(html, "ytInitialData =")
    try:
        cont = (data["contents"]["twoColumnWatchNextResults"]["conversationBar"]["liveChatRenderer"]
                ["continuations"][0]["reloadContinuationData"]["continuation"])
    except (KeyError, TypeError, IndexError):
        raise ChatFastError("this video has no chat replay")
    # switch from "Top chat replay" (filtered) to "Live chat replay" (everything), like yt-dlp does
    page = _request(f"https://www.youtube.com/live_chat_replay?continuation={cont}&hl=en").decode("utf-8", "replace")
    d2 = _json_after(page, 'window["ytInitialData"] =') or _json_after(page, "ytInitialData =")
    try:
        items = (d2["continuationContents"]["liveChatContinuation"]["header"]["liveChatHeaderRenderer"]
                 ["viewSelector"]["sortFilterSubMenuRenderer"]["subMenuItems"])
        cont = items[1]["continuation"]["reloadContinuationData"]["continuation"]
    except (KeyError, TypeError, IndexError):
        pass  # keep the default continuation
    return key, ctx, cont


def download(video_id: str, duration_s: int, progress: Callable[[str, str], None],
             workers: int = WORKERS, segments: int = SEGMENTS) -> list[dict]:
    """Returns chat as a list of replayChatItemAction objects (same shape as yt-dlp's
    live_chat JSON lines), sorted by time and de-duplicated."""
    if duration_s <= 0:
        raise ChatFastError("unknown duration")
    key, ctx, cont0 = setup(video_id)
    api = f"https://www.youtube.com/youtubei/v1/live_chat/get_live_chat_replay?key={key}&prettyPrint=false"
    total_ms = duration_s * 1000
    n = max(1, min(segments, duration_s // 60))
    bounds = [(i * total_ms // n, (i + 1) * total_ms // n) for i in range(n)]
    covered = [0] * n
    lock = threading.Lock()
    stats = {"requests": 0, "last": 0.0}

    def report():
        if time.time() - stats["last"] < 1.5:
            return
        stats["last"] = time.time()
        pct = sum(covered) / total_ms
        progress("chat", f"fast parallel download {pct:.0%} ({workers} at a time, {stats['requests']:,} requests)")

    def run_segment(idx: int) -> list[dict]:
        a, b = bounds[idx]
        token, offset, out, stalls, track, first = cont0, a, [], 0, None, True
        while True:
            body = {"context": {**ctx, **({"clickTracking": {"clickTrackingParams": track}} if track else {})},
                    "continuation": token,
                    "currentPlayerState": {"playerOffsetMs": str(int(offset if first else max(offset - 5000, 0)))}}
            first = False
            resp = json.loads(_request(api, body))
            with lock:
                stats["requests"] += 1
            lcc = (resp.get("continuationContents") or {}).get("liveChatContinuation") or {}
            newest = offset
            for act in lcc.get("actions", []):
                rp = act.get("replayChatItemAction")
                if not rp:
                    continue
                try:
                    t = int(rp.get("videoOffsetTimeMsec", 0))
                except (TypeError, ValueError):
                    continue
                if a <= t < b:
                    out.append({"replayChatItemAction": rp})
                newest = max(newest, t)
            nxt = None
            for c in lcc.get("continuations", []):
                d = c.get("liveChatReplayContinuationData") or {}
                if d.get("continuation"):
                    nxt, track = d["continuation"], d.get("clickTrackingParams") or track
            with lock:
                covered[idx] = min(b, max(newest, offset)) - a
                report()
            if not nxt or newest >= b:
                break
            if newest <= offset:          # no progress: jump ahead a little, give up after a few
                stalls += 1
                if stalls >= 3:
                    break
                newest = offset + 5000
            else:
                stalls = 0
            token, offset = nxt, newest
        with lock:
            covered[idx] = b - a
        return out

    results: list[dict] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_segment, i) for i in range(n)]
        for f in as_completed(futs):
            try:
                results.extend(f.result())
            except Exception:
                errors += 1
    if errors > n // 10:
        raise ChatFastError(f"{errors} of {n} segments failed")
    progress("chat", f"fast download done: {len(results):,} chat actions in {stats['requests']:,} requests")
    results.sort(key=lambda o: int(o["replayChatItemAction"].get("videoOffsetTimeMsec", 0)))
    return results
