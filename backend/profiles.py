"""Channel profiles (step 4): what we learn about a channel's audience and streamer, carried
across every stream we analyze from that channel.

data/channels/<channel_id>.json  (plain JSON, a few KB - readable, safe to delete to reset)

    {"channel_id", "channel", "updated",
     "streams": {video_id: <contribution>}}

Each analyzed stream stores its own contribution, keyed by video id, so re-running a stream
replaces its entry instead of counting it twice. A contribution holds:
  * terms  - this chat's burst words with the emotions they co-occurred with
             ({"vini": {"votes": {"hype": 31}, "n": 40, "exc": 22, "peak": 9}})
  * emoji  - what each emoji / channel emote was typed next to, judged by the WORDS of the
             message only ({"😭": {"votes": {"funny": 80, "sad": 6}, "n": 300}})
  * audio  - the streamer's normal voice (median loudness / pitch / brightness) and how strong
             their best moments usually are (level of the top ~3 per hour, per audio family)

When a new stream is analyzed, prior() sums the OTHER streams of its channel (never the stream
itself, so a stream can't confirm its own guesses) into:
  * prior terms   -> known reaction words need a smaller burst, and keep their emotion
  * emoji meaning -> overrides the built-in emoji list for this community
  * audio levels  -> a calm stream's "best" moment must reach the streamer's usual level to
                     get full audio credit (loud streams are unaffected)
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from ingest import DATA_DIR
from lexicon import default_emoji_emotion

CHANNELS_DIR = DATA_DIR / "channels"
_SAFE_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")

MAX_TERMS = 300            # per stream contribution
MAX_EMOJI = 300
EMOJI_MIN_VOTES = 12       # unknown emoji / emote: chatters whose words carried an emotion next to it
EMOJI_MIN_SHARE = 0.6      # ...and the dominant emotion's share of those votes
OVERRIDE_MIN_VOTES = 40    # changing what a well-known emoji means needs much more evidence
OVERRIDE_MIN_SHARE = 0.7
AUDIO_KEYS = ("loud_med", "f0_med", "cent_med", "acoustic_hi", "shout_hi", "laugh_hi")


def channel_key(info: dict) -> str | None:
    cid = info.get("channel_id") or info.get("uploader_id") or ""
    return cid if _SAFE_RE.match(cid) else None


def _path(cid: str) -> Path:
    return CHANNELS_DIR / f"{cid}.json"


def load(cid: str | None) -> dict | None:
    if not cid or not _SAFE_RE.match(cid):
        return None
    p = _path(cid)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_all() -> list[dict]:
    out = []
    if not CHANNELS_DIR.exists():
        return out
    for p in sorted(CHANNELS_DIR.glob("*.json"), key=lambda p: -p.stat().st_mtime):
        try:
            prof = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append(overview(prof))
    return out


def save_contribution(info: dict, contrib: dict | None) -> dict | None:
    """Store (or replace) this stream's contribution in its channel's profile."""
    cid = channel_key(info)
    if not cid or not contrib:
        return None
    prof = load(cid) or {"channel_id": cid, "streams": {}}
    prof["channel"] = info.get("channel") or info.get("uploader") or prof.get("channel")
    prof["updated"] = int(time.time())
    vid = info.get("id") or "unknown"
    old = prof["streams"].get(vid) or {}
    entry = {"title": info.get("title"), "date": info.get("upload_date"), "analyzed": int(time.time()),
             "terms": contrib.get("terms") or {}, "emoji": contrib.get("emoji") or {},
             "audio": contrib.get("audio") or {}}
    # a run without chat / audio (e.g. audio switched off) keeps what an earlier run learned
    for k in ("terms", "emoji", "audio"):
        if not entry[k] and old.get(k):
            entry[k] = old[k]
    prof["streams"][vid] = entry
    CHANNELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _path(cid).with_suffix(".tmp")
    tmp.write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_path(cid))
    return prof


def _is_flag(tok: str) -> bool:
    # country flags (regional indicators) are "hello from X", not a reaction
    return any(0x1F1E6 <= ord(c) <= 0x1F1FF for c in tok)


def _emoji_meaning(tok: str, votes: Counter) -> tuple[str | None, float, int]:
    total = sum(votes.values())
    if total < EMOJI_MIN_VOTES or _is_flag(tok):
        return None, 0.0, total
    emo, n = votes.most_common(1)[0]
    share = n / total
    default = default_emoji_emotion(tok)
    if default is None or default == emo:
        ok = share >= EMOJI_MIN_SHARE
    else:
        ok = total >= OVERRIDE_MIN_VOTES and share >= OVERRIDE_MIN_SHARE
    return (emo if ok else None), share, total


def emoji_meanings(emoji_stats: dict) -> dict[str, dict]:
    """{tok: {"votes", "n"}} -> {tok: {"emotion", "share", "votes"}} for emojis with a clear meaning.
    Unknown emotes need a little evidence; overriding the built-in meaning of a known emoji
    (😭 = laughing here, sad there) needs a lot."""
    out = {}
    for tok, st in emoji_stats.items():
        emo, share, total = _emoji_meaning(tok, Counter(st.get("votes") or {}))
        if emo:
            out[tok] = {"emotion": emo, "share": round(share, 2), "votes": total}
    return out


def merge_emoji(*stats: dict) -> dict:
    acc: dict[str, dict] = {}
    for st in stats:
        for tok, s in (st or {}).items():
            a = acc.setdefault(tok, {"votes": Counter(), "n": 0})
            a["votes"].update(s.get("votes") or {})
            a["n"] += int(s.get("n") or 0)
    return acc


def prior(cid: str | None, exclude: str | None = None) -> dict | None:
    """Everything learned from this channel's OTHER streams, ready for analyze()."""
    prof = load(cid)
    if not prof:
        return None
    streams = {v: s for v, s in (prof.get("streams") or {}).items() if v != exclude}
    if not streams:
        return None
    terms: dict[str, dict] = {}
    for s in streams.values():
        for t, ts in (s.get("terms") or {}).items():
            a = terms.setdefault(t, {"votes": Counter(), "n": 0, "exc": 0, "streams": 0})
            a["votes"].update(ts.get("votes") or {})
            a["n"] += int(ts.get("n") or 0)
            a["exc"] += int(ts.get("exc") or 0)
            a["streams"] += 1
    for t, a in terms.items():
        n = max(1, a["n"])
        top = a["votes"].most_common(1)
        if top and top[0][1] / n >= 0.25:
            a["emotion"] = top[0][0]
        elif a["exc"] / n >= 0.5:
            a["emotion"] = "hype"
        else:
            a["emotion"] = None
        a["votes"] = dict(a["votes"])
    emoji = merge_emoji(*(s.get("emoji") for s in streams.values()))
    audio_rows = [s["audio"] for s in streams.values() if s.get("audio")]
    audio = {}
    for k in AUDIO_KEYS:
        vals = sorted(r[k] for r in audio_rows if r.get(k) is not None)
        if vals:
            audio[k] = vals[len(vals) // 2]
    return {"channel_id": prof.get("channel_id"), "channel": prof.get("channel"),
            "streams": len(streams), "stream_titles": [s.get("title") for s in streams.values()][:10],
            "terms": terms, "emoji": {t: {"votes": dict(e["votes"]), "n": e["n"]} for t, e in emoji.items()},
            "audio": audio}


def overview(prof: dict) -> dict:
    """Small summary of a whole profile for the UI."""
    allp = prior(prof.get("channel_id")) or {}
    terms = allp.get("terms") or {}
    known = sorted(((t, a) for t, a in terms.items() if a.get("emotion")),
                   key=lambda x: (-x[1]["streams"], -x[1]["n"]))
    em = emoji_meanings(allp.get("emoji") or {})
    return {"channel_id": prof.get("channel_id"), "channel": prof.get("channel"),
            "streams": [{"id": v, "title": s.get("title"), "date": s.get("date")}
                        for v, s in (prof.get("streams") or {}).items()],
            "known_terms": [{"term": t, "emotion": a["emotion"], "streams": a["streams"], "messages": a["n"]}
                            for t, a in known[:60]],
            "emoji": sorted(({"emoji": t, **m} for t, m in em.items()), key=lambda r: -r["votes"])[:40],
            "audio": allp.get("audio") or {}}


def trim(contrib: dict) -> dict:
    """Keep contributions small: strongest terms / most used emojis only."""
    terms = contrib.get("terms") or {}
    if len(terms) > MAX_TERMS:
        keep = sorted(terms, key=lambda t: -terms[t].get("peak", 0))[:MAX_TERMS]
        contrib["terms"] = {t: terms[t] for t in keep}
    emoji = contrib.get("emoji") or {}
    if len(emoji) > MAX_EMOJI:
        keep = sorted(emoji, key=lambda t: -emoji[t].get("n", 0))[:MAX_EMOJI]
        contrib["emoji"] = {t: emoji[t] for t in keep}
    return contrib
