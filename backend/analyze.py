"""Phase-1 highlight finder: chat + comments + "Most replayed" heatmap.

Pipeline
  1. Clean chat (bots, commands, polls, greetings, streamer's own messages).
  2. Per-second signals, counted as UNIQUE chatters (so one spammer can't make a spike):
       active[t]     - chatters talking
       emo[k][t]     - chatters expressing emotion k
       reaction[t]   - chatters expressing any emotion
  3. 5-second rolling sums -> robust z-score against a rolling 10-minute baseline
     (median / MAD), so a busy stream and a quiet stream are judged on their own normal.
  4. hype score = 0.6 z(reaction) + 0.4 z(active) + clip-request bonus.
  5. Peaks -> reaction window [onset, end] -> shift back by the chat lag to get the clip.
  6. Chat lag is calibrated from timestamped comments when possible, otherwise default.
  7. Every candidate is scored by fusing chat strength, comment votes and heatmap.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque

import numpy as np

from burst import discover_bursts, summarize
from lexicon import (EMOTION_LABELS, EMOTIONS, classify_text, default_emoji_emotion, emoji_emotions,
                     emoji_tokens, excitement, is_noise, normalize, tokens)
import profiles

DEFAULT_WEIGHTS = {"chat": 0.35, "audio": 0.35, "comments": 0.15, "heat": 0.15}

DEFAULTS = {
    "lag": None,            # seconds; None = auto-calibrate
    "default_lag": 10.0,    # used when calibration isn't possible
    "threshold": 3.0,       # min hype score (robust z) for a chat peak
    "max_clips": 20,
    "min_gap": 45,          # seconds between two peaks
    "pre_context": 15,      # seconds of setup before the estimated cause
    "smooth": 5,            # rolling window (s)
    "baseline": 600,        # rolling baseline window (s)
    "timeline_bin": 5,      # seconds per point sent to the UI
    "skip_start": 120,      # ignore chat peaks in the greeting flood at the start (s)
    "skip_end": 30,         # ... and in the goodbye flood at the end (s)
    "audio_threshold": 3.0, # audio peak = at least half of this stream's best (0..6 scale)
    "min_clips": 8,         # adapt thresholds down until at least this many spikes (calm streams)
    "min_threshold": 1.5,   # ...but never below this
    "anchor_window": 45,    # look this far back from a chat spike for the streamer's reaction (s)
    "anchor_min_audio": 2.0,  # audio excitement needed to anchor a chat spike on it
    "active_at": 0.35,      # a source "fires" for a clip above this strength (0..1)
    "single_source_cap": 0.5, # clips backed by fewer than 2 firing sources stay below this
    "extra_source_bonus": 0.1,  # per firing source beyond the two strongest
    "weights": None,        # per-source weights, e.g. {"chat": .35, "audio": .35, "comments": .15, "heat": .15}
    "comment_min_likes": 2, # timestamped comments with fewer likes are ignored
    "per_hour": 0,          # >0: return the best N clips per hour of stream instead of max_clips
    "use_profile": True,    # use what this channel's earlier streams taught us (profiles.py)
    "channel_vocab": True,  # ...including its confirmed reaction words everywhere in the stream
    "vocab_min_messages": 10,
    "spam_filter": True,
    "spam_repeat_s": 30.0,  # same author + same text within this -> counts 0
    "spam_author_s": 10.0,  # an author's n-th message in this window counts 1/n
    "spam_text_s": 15.0,    # the j-th copy of the same text in this window counts 1/sqrt(j)
}

# H:MM:SS or M:SS - not part of a longer number/clock ("1:02:07:55") and not a clock time ("3:30 pm")
TS_RE = re.compile(r"(?<![\d:.])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])(?!\s?[ap]\.?m\b)", re.IGNORECASE)
# "stream starts at 1:51", "skip to 8:24": navigation aids, not moments
NAV_RE = re.compile(r"(start|begin|skip|intro|gameplay|chapter|outro|timestamps?)\w*[^.!?\n]*$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(float)
    return np.convolve(x, np.ones(w), mode="same")


def _robust_z(x: np.ndarray, win: int, step: int = 15, min_scale: float | None = None) -> np.ndarray:
    """z = (x - rolling median) / robust scale, baseline sampled every `step` s."""
    n = len(x)
    if n == 0:
        return x.astype(float)
    half = win // 2
    centers = np.arange(0, n, step)
    meds, scales = [], []
    for c in centers:
        seg = x[max(0, c - half): min(n, c + half)]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        meds.append(med)
        # Poisson-like floor so near-silent chats don't explode on 2 messages
        if min_scale is None:
            scales.append(max(1.4826 * mad, math.sqrt(max(med, 0.0) + 1.0), 1.0))
        else:  # continuous signals (dB, Hz)
            scales.append(max(1.4826 * mad, min_scale))
    idx = np.arange(n)
    med_i = np.interp(idx, centers, meds)
    sc_i = np.interp(idx, centers, scales)
    return (x - med_i) / sc_i


def _rolling_max(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, w).max(axis=1)


def _peaks(sig: np.ndarray, thr: float, min_gap: int, limit: int, back: int, fwd: int) -> list[dict]:
    """Local maxima above thr, at least min_gap apart, with onset/end where the
    signal falls below 35% of the peak."""
    T = len(sig)
    if T < 3:
        return []
    cand = np.where((sig[1:-1] >= sig[:-2]) & (sig[1:-1] > sig[2:]) & (sig[1:-1] >= thr))[0] + 1
    taken: list[int] = []
    for i in sorted(cand, key=lambda i: -sig[i]):
        if all(abs(i - j) >= min_gap for j in taken):
            taken.append(int(i))
        if len(taken) >= limit:
            break
    out = []
    for pk in taken:
        h = float(sig[pk])
        lvl = max(1.0, 0.35 * h)
        on = pk
        while on > 0 and pk - on < back and sig[on - 1] > lvl:
            on -= 1
        end = pk
        while end < T - 1 and end - pk < fwd and sig[end + 1] > lvl:
            end += 1
        out.append({"peak": pk, "onset": on, "end": end, "height": h})
    return out


def _nan_rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling mean that skips NaN (silence); NaN where less than half the window has data."""
    k = np.ones(w)
    valid = ~np.isnan(x)
    tot = np.convolve(np.where(valid, x, 0.0), k, mode="same")
    n = np.convolve(valid.astype(float), k, mode="same")
    return np.where(n >= w / 2, tot / np.maximum(n, 1), np.nan)


def _nan_robust_z(x: np.ndarray, win: int, min_scale: float, step: int = 15) -> np.ndarray:
    """Robust z against a rolling baseline that ignores NaN (silent / muted seconds)."""
    T = len(x)
    centers = np.arange(0, T, step)
    meds, scales, ok = [], [], []
    half = win // 2
    for c in centers:
        seg = x[max(0, c - half): c + half]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 20:
            ok.append(False)
            meds.append(0.0)
            scales.append(1.0)
            continue
        m = float(np.median(seg))
        ok.append(True)
        meds.append(m)
        scales.append(max(1.4826 * float(np.median(np.abs(seg - m))), min_scale))
    ok = np.array(ok)
    if not ok.any():
        return np.zeros(T)
    idx = np.arange(T)
    med = np.interp(idx, centers[ok], np.array(meds)[ok])
    sc = np.interp(idx, centers[ok], np.array(scales)[ok])
    return np.nan_to_num((x - med) / sc)


AUDIO_SCALE = 6.0   # audio curve is 0..1 internally, shown/thresholded on a 0..6 scale


def _rate_ramp(v: np.ndarray, hi_per_h: float = 3.0, lo_per_h: float = 12.0,
               floor: float | None = None, gap: int = 45, hi_min: float | None = None,
               levels: dict | None = None) -> np.ndarray:
    """Score a curve by how it ranks among its OWN separate peaks (>= gap s apart): 1 for the
    strongest `hi_per_h` per hour, fading to 0 at `lo_per_h` per hour. Fires on each stream's best
    moments whatever its absolute level (a fixed threshold made audio fire 10-25x/hour and "agree"
    with everything). `floor` (absolute) stops a quiet stream from promoting its least-bad noise.
    `hi_min` (channel profile): full score needs at least the level this streamer's best moments
    usually reach, so a calm stream doesn't hand full credit to its least-calm minute.
    `levels` (out): the stream's own hi / lo before any floor, stored in the channel profile."""
    n = len(v)
    hours = max(n / 3600.0, 1e-9)
    if n < 3:
        return np.zeros(n)
    cand = np.where((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]))[0] + 1
    taken: list[int] = []
    for i in sorted(cand, key=lambda i: -v[i]):
        if all(abs(i - j) >= gap for j in taken):
            taken.append(int(i))
    if len(taken) < 3:
        return np.zeros(n)
    h = np.sort(v[taken])[::-1]
    hi = h[min(len(h) - 1, max(0, int(round(hi_per_h * hours)) - 1))]
    lo = h[min(len(h) - 1, max(1, int(round(lo_per_h * hours)) - 1))]
    if levels is not None:
        levels.update({"hi": float(hi), "lo": float(lo)})
    if hi_min is not None and hi_min > hi:
        lo, hi = lo + (hi_min - hi) * 0.5, hi_min   # keep the ramp's width roughly the same
    if floor is not None:
        lo, hi = max(lo, floor), max(hi, floor + 0.3 * abs(floor) + 1e-9)
    if hi <= lo:
        hi = lo + 1e-9
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


def audio_score(audio: dict, T: int, base: int, win: int = 6, channel: dict | None = None,
                stats_out: dict | None = None) -> np.ndarray:
    """Streamer excitement on a 0..AUDIO_SCALE scale. Three alternative kinds of evidence, each scored by
    how it ranks among THIS stream's own peaks (best ~3 per hour = full score):
      * acoustic: held loudness + raised pitch + brighter voice vs the streamer's rolling normal
        (silent/muted seconds ignored; compressed YouTube audio peaks near 0 dB, so a HELD shout counts)
      * recognised shouting / screaming / gasps (float YAMNet), on log probability
      * recognised laughter
    A family's strength is its best member (a laugh need not also be loud).
    channel: profiles.prior()["audio"] - this streamer's usual best-moment levels from earlier streams.
    stats_out: filled with this stream's voice norms + levels (for the channel profile / UI)."""
    ch = channel or {}

    def hi_min(key):   # 90%: a slightly calmer stream still gets nearly full credit
        v = ch.get(key)
        return None if v is None else 0.9 * float(v)
    def fit(x):
        x = np.asarray(x, dtype=float)
        out = np.full(T, np.nan)
        n = min(T, len(x))
        out[:n] = x[:n]
        return out
    loud, cent, f0 = (fit(audio[k]) for k in ("loud_max", "centroid", "f0"))
    silent = np.isnan(loud) | (loud < -45)
    loud = np.where(silent, np.nan, loud)
    cent = np.where(silent, np.nan, cent)
    f0 = np.where(silent | (f0 <= 0) | (f0 >= 600), np.nan, f0)   # 600 = estimator ceiling
    z_l = _nan_robust_z(_nan_rolling_mean(loud, win), base, 1.5)
    z_c = np.clip(_nan_robust_z(_nan_rolling_mean(cent, win), base, 100.0), -2, 6)
    z_p = np.clip(_nan_robust_z(_nan_rolling_mean(f0, win), base, 15.0), -2, 6)
    lv_a: dict = {}
    acoustic = _rate_ramp(0.4 * z_l + 0.3 * z_c + 0.3 * z_p, hi_min=hi_min("acoustic_hi"), levels=lv_a)
    snd = sound_signals(audio, T, channel=ch)
    best = 0.8 * acoustic if snd is None else np.maximum.reduce([0.8 * acoustic, snd["shout_r"], snd["laugh_r"]])
    if stats_out is not None:
        def med(x):
            x = x[~np.isnan(x)]
            return round(float(np.median(x)), 2) if len(x) else None
        contrib = {"loud_med": med(loud), "f0_med": med(f0), "cent_med": med(cent),
                   "acoustic_hi": round(lv_a["hi"], 3) if lv_a else None}
        if snd is not None:
            contrib["shout_hi"] = snd["levels"].get("shout")
            contrib["laugh_hi"] = snd["levels"].get("laugh")
        stats_out["contrib"] = {k: v for k, v in contrib.items() if v is not None}
        # how this stream's voice compares with the channel's usual (UI)
        stats_out["loudness_db"] = contrib["loud_med"]
        stats_out["pitch_hz"] = contrib["f0_med"]
        if ch:
            stats_out["channel_loudness_db"] = ch.get("loud_med")
            stats_out["channel_pitch_hz"] = ch.get("f0_med")
            stats_out["calibrated"] = [k for k in ("acoustic_hi", "shout_hi", "laugh_hi") if ch.get(k) is not None]
    return AUDIO_SCALE * best


def sound_signals(audio: dict, T: int, channel: dict | None = None) -> dict | None:
    """Shouting / laughter from the YAMNet tags: raw probability (widened 5 s, a laugh is a moment)
    and a 0..1 rank score on log probability with an absolute floor (faint laughter under game
    audio is p~0.01, so a linear scale would hide it)."""
    if audio is None or "sound" not in audio:
        return None
    S = np.zeros((T, audio["sound"].shape[1]), dtype=float)
    n = min(T, len(audio["sound"]))
    S[:n] = audio["sound"][:n]
    ch = channel or {}
    out = {"levels": {}}
    for j, key, floor in ((0, "shout", 0.01), (1, "laugh", 0.005)):
        wide = _rolling_max(S[:, j], 5)
        out[key] = wide
        lv: dict = {}
        hm = ch.get(key + "_hi")
        hm = None if hm is None else float(hm) - math.log10(1 / 0.9)   # ~90% of the usual probability
        out[key + "_r"] = _rate_ramp(np.log10(wide + 1e-9), floor=math.log10(floor), hi_min=hm, levels=lv)
        if lv:
            out["levels"][key] = round(lv["hi"], 3)
    return out


def fuse_families(fams: dict[str, float], wts: dict[str, float], p: dict) -> tuple[float, int]:
    """Confidence 0..1 = weighted mean of the TWO strongest sources (silent ones don't dilute two that
    agree), +bonus per further firing source. Fewer than 2 firing sources -> soft cap below
    `single_source_cap` (order kept), so one loud source alone (a meme flood, a mic glitch) stays low."""
    act = [(v, wts[k]) for k, v in fams.items() if wts.get(k, 0) > 0]
    if not act:
        return 0.0, 0
    firing = sum(1 for v, _ in act if v >= float(p["active_at"]))
    top = sorted(act, key=lambda t: -t[0])[:2]
    conf = sum(v * w for v, w in top) / max(1e-9, sum(w for _, w in top))
    conf = min(1.0, conf + float(p["extra_source_bonus"]) * max(0, firing - 2))
    if firing < 2:
        cap = float(p["single_source_cap"])
        conf = cap * (1.0 - math.exp(-conf / cap))
    return conf, firing


def _profile_view(prof: dict | None, meanings: dict, here: dict, terms: dict, audio_stats: dict) -> dict:
    """What the channel profile + this stream taught us, for the UI."""
    rows = []
    for tok, m in meanings.items():
        default = default_emoji_emotion(tok)
        here_n = sum((here.get(tok) or {}).get("votes", {}).values())
        rows.append({"emoji": tok, "emotion": m["emotion"], "default": default, "share": m["share"],
                     "votes": m["votes"], "changed": default != m["emotion"],
                     "source": "this stream" if here_n >= m["votes"] else ("channel" if here_n == 0 else "channel + this stream")})
    rows.sort(key=lambda r: (not r["changed"], -r["votes"]))
    return {
        "channel": (prof or {}).get("channel"),
        "previous_streams": int((prof or {}).get("streams") or 0),
        "previous_titles": (prof or {}).get("stream_titles") or [],
        "known_terms": sorted([t for t, i in terms.items() if i.get("known") and i.get("emotion")],
                              key=lambda t: -terms[t]["peak"])[:30],
        "prior_terms": sum(1 for a in ((prof or {}).get("terms") or {}).values() if a.get("emotion")),
        "emoji": rows[:40],
        "audio": {k: v for k, v in audio_stats.items() if k != "contrib"},
    }


def _fmt(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# --------------------------------------------------------------------------- #
# comments -> timestamp votes
# --------------------------------------------------------------------------- #
def message_weights(kept: list[dict], p: dict) -> np.ndarray:
    """How much each chat message counts, in [0, 1] (idea and numbers from the cliplsg project):
      1. the same author repeating the same text within `spam_repeat_s` -> 0 (a flood)
      2. an author's n-th message inside `spam_author_s` -> 1/n (one person spamming)
      3. the j-th copy of the same text inside `spam_text_s` -> 1/sqrt(j): 800 copies of a chant
         ("W", "2121") count like ~55 messages - still strong, no longer dominant.
    Text is compared case/space/stretched-letter insensitive. `kept` must be sorted by time."""
    w = np.ones(len(kept))
    last_same: dict[tuple, float] = {}
    by_author: dict[str, deque] = defaultdict(deque)
    by_text: dict[str, deque] = defaultdict(deque)
    rs, ra, rt = float(p["spam_repeat_s"]), float(p["spam_author_s"]), float(p["spam_text_s"])
    for i, k in enumerate(kept):
        t = k["t"]
        key = normalize(k["x"]) if k["x"] else " ".join(k["e"][:3])
        prev = last_same.get((k["a"], key))
        last_same[(k["a"], key)] = t
        if prev is not None and t - prev < rs:
            w[i] = 0.0
            continue
        aq = by_author[k["a"]]
        while aq and t - aq[0] > ra:
            aq.popleft()
        tq = by_text[key]
        while tq and t - tq[0] > rt:
            tq.popleft()
        w[i] = 1.0 / (1 + len(aq)) / math.sqrt(1 + len(tq))
        aq.append(t)
        tq.append(t)
    return w


def comment_timestamps(comments: list[dict], duration: int, min_likes: int = 0) -> list[dict]:
    """Each timestamp mention is a vote. Weight = 1 + up to 4 for likes, scaled
    against the most-liked comment on this video (so it works for small & huge channels)."""
    out = []
    max_likes = max([c.get("likes") or 0 for c in comments] + [1])
    for c in comments:
        text = c.get("text") or ""
        if (c.get("likes") or 0) < min_likes or c.get("reply"):
            continue
        stamps = set()
        for mt in TS_RE.finditer(text):
            if NAV_RE.search(text[max(0, mt.start() - 24): mt.start()]):
                continue  # "stream starts at 1:51"
            h, m, s = mt.groups()
            h_i, m_i, s_i = int(h or 0), int(m), int(s)
            if s_i >= 60 or (h and m_i >= 60):
                continue
            sec = h_i * 3600 + m_i * 60 + s_i
            if 0 < sec <= duration:
                stamps.add(sec)
        if not stamps:
            continue
        # a comment listing 30 timestamps (a "timestamps" index) is a weaker vote each
        share = 1.0 / math.sqrt(len(stamps))
        weight = (1.0 + 4.0 * math.log1p(c.get("likes") or 0) / math.log1p(max_likes)) * share
        clean = TS_RE.sub("", text).strip(" -:|\n")
        for sec in stamps:
            out.append({"t": sec, "w": weight, "text": clean[:200], "likes": c.get("likes") or 0,
                        "raw": text[:300]})
    return out


def cluster_stamps(stamps: list[dict], gap: int = 20) -> list[dict]:
    if not stamps:
        return []
    stamps = sorted(stamps, key=lambda s: s["t"])
    clusters, cur = [], [stamps[0]]
    for s in stamps[1:]:
        if s["t"] - cur[-1]["t"] <= gap:
            cur.append(s)
        else:
            clusters.append(cur)
            cur = [s]
    clusters.append(cur)
    out = []
    for cl in clusters:
        w = sum(s["w"] for s in cl)
        # weighted median time = where people point
        acc, t_med = 0.0, cl[0]["t"]
        for s in cl:
            acc += s["w"]
            if acc >= w / 2:
                t_med = s["t"]
                break
        top = sorted(cl, key=lambda s: -s["likes"])[:3]
        out.append({"t": t_med, "start": cl[0]["t"], "end": cl[-1]["t"], "w": w, "n": len(cl),
                    "top": [{"text": s["raw"], "likes": s["likes"]} for s in top]})
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def analyze(info: dict, messages: list[dict], comments: list[dict], params: dict | None = None,
            audio: dict | None = None, profile: dict | None = None) -> dict:
    """profile: profiles.prior() for this stream's channel (its OTHER streams), or None."""
    p = {**DEFAULTS, **{k: v for k, v in (params or {}).items() if v is not None or k == "lag"}}
    last_t = messages[-1]["t"] if messages else 0
    duration = int(max(info.get("duration") or 0, last_t)) + 1
    T = max(duration, 1)
    if float(p.get("per_hour") or 0) > 0:   # "best N clips per hour of stream"
        p["max_clips"] = max(1, math.ceil(float(p["per_hour"]) * T / 3600))

    # ---- 1+2. clean + per-second unique-chatter signals ---------------------
    active = np.zeros(T)
    react = np.zeros(T)
    clip_req = np.zeros(T)
    emo = np.zeros((len(EMOTIONS), T))
    emo_idx = {e: i for i, e in enumerate(EMOTIONS)}
    seen_a, seen_e = set(), set()
    noise = Counter()
    kept: list[dict] = []   # messages that passed cleaning, with emotions
    authors = set()

    # pass 1: clean, classify the WORDS with the fixed lexicon, collect emoji, tokenize
    cls_cache: dict = {}
    emo_cache: dict = {}
    for m in messages:
        reason = is_noise(m)
        if reason:
            noise[reason] += 1
            continue
        if int(m["t"]) >= T:
            continue
        a = m.get("a") or m.get("n")
        authors.add(a)
        # chat repeats itself a lot ("W", "LMAO"): classify each distinct message once
        ck = (m.get("x") or "", tuple(m.get("e") or ()))
        cls = cls_cache.get(ck)
        if cls is None:
            cls = cls_cache[ck] = (frozenset(classify_text(m)), excitement(m), frozenset(tokens(m)),
                                   tuple(emoji_tokens(m)), ck)
        kept.append({"t": m["t"], "x": m.get("x", ""), "e": m.get("e", []), "a": a,
                     "temos": cls[0], "exc": cls[1], "toks": cls[2], "etoks": cls[3], "ck": cls[4]})

    # what does each emoji mean to THIS audience? judged by the words typed next to it
    # (once per chatter per minute, so one spammer can't define an emoji), plus earlier streams
    use_prof = profile if p.get("use_profile", True) else None
    emo_stats: dict[str, dict] = {}
    seen_em: set = set()
    for k in kept:
        if not k["etoks"]:
            continue
        mnt = int(k["t"]) // 60
        for tok in k["etoks"]:
            key = (k["a"], tok, mnt)
            if key in seen_em:
                continue
            seen_em.add(key)
            st = emo_stats.setdefault(tok, {"votes": Counter(), "n": 0})
            st["n"] += 1
            for e in k["temos"]:
                if e != "clip":
                    st["votes"][e] += 1
    merged_em = profiles.merge_emoji((use_prof or {}).get("emoji"), emo_stats)
    meanings = profiles.emoji_meanings(merged_em)
    learned_emoji = {t: m["emotion"] for t, m in meanings.items()}
    for k in kept:
        e = emo_cache.get(k["ck"])
        if e is None:
            e = emo_cache[k["ck"]] = frozenset(k["temos"] | emoji_emotions(list(k["etoks"]), learned_emoji))
        k["emos"] = e

    # learn this stream's own reaction words (any language) and their emotions,
    # starting from what this channel's chat used to mean in earlier streams
    prior_terms = (use_prof or {}).get("terms") or None
    terms = discover_bursts(kept, T, prior=prior_terms)
    # this channel's confirmed reaction words work like built-in vocabulary everywhere in the
    # stream (a small chat's two "vini!!" count even without a burst); words learned only in this
    # stream count inside their bursts only (outside them "vini" may just be talk about the player)
    vocab = {t: a["emotion"] for t, a in (prior_terms or {}).items()
             if a.get("emotion") and a.get("n", 0) >= int(p["vocab_min_messages"])} if p["channel_vocab"] else {}
    learned_hits = 0
    for k in kept:
        sec = int(k["t"])
        for tok in k["toks"]:
            term = terms.get(tok)
            emo_ = vocab.get(tok)
            if emo_ is None and term and term["emotion"] and term["mask"][sec]:
                emo_ = term["emotion"]
            if emo_ and emo_ not in k["emos"]:
                k["emos"] = set(k["emos"]) | {emo_}
                k["learned"] = True
        learned_hits += 1 if k.get("learned") else 0

    # pass 2: per-second signals, every chatter counted once per second by their best
    # (least spammy) message: floods, one-person spam and copy-pasted chants are weighted down
    excite = np.zeros(T)
    mw = message_weights(kept, p) if p["spam_filter"] else np.ones(len(kept))
    best_a: dict[tuple, tuple] = {}
    best_e: dict[tuple, float] = {}
    for k, wt in zip(kept, mw):
        if wt <= 0:
            continue
        sec, a = int(k["t"]), k["a"]
        prev = best_a.get((sec, a))
        r = 1.0 if (k["emos"] or k["exc"]) else 0.0
        x = 1.0 if k["exc"] else 0.0
        if prev is None:
            best_a[(sec, a)] = (wt, wt * r, wt * x)
        else:
            best_a[(sec, a)] = (max(prev[0], wt), max(prev[1], wt * r), max(prev[2], wt * x))
        for e in k["emos"]:
            key = (sec, a, e)
            if wt > best_e.get(key, 0.0):
                best_e[key] = wt
    for (sec, _a), (w_act, w_react, w_exc) in best_a.items():
        active[sec] += w_act
        react[sec] += w_react
        excite[sec] += w_exc
    for (sec, _a, e), wt in best_e.items():
        emo[emo_idx[e], sec] += wt
        if e == "clip":
            clip_req[sec] += wt
    spam_share = float(1 - mw.sum() / max(1, len(mw)))
    kept_t = [k["t"] for k in kept]

    # ---- 3+4. normalize + hype score ---------------------------------------
    w = int(p["smooth"])
    act_s = _rolling_sum(active, w)
    react_s = _rolling_sum(react, w)
    clip_s = _rolling_sum(clip_req, w)
    has_chat = len(kept) > 50
    if has_chat:
        base = int(p["baseline"])
        z_act = _robust_z(act_s, base)
        z_react = _robust_z(react_s, base)
        # composition shift: one emotion surging even when total volume is flat
        # (big chats are often capped by slow mode / simulcast, so volume saturates)
        z_emo = np.vstack([_robust_z(_rolling_sum(emo[i], w), base)
                           for i, e in enumerate(EMOTIONS) if e != "clip"])
        z_emo_max = z_emo.max(axis=0)
        z_exc = _robust_z(_rolling_sum(excite, w), base)
        score = (0.35 * z_react + 0.20 * z_act + 0.25 * z_emo_max + 0.20 * z_exc
                 + 0.5 * np.minimum(clip_s, 6))
        # the first minutes are always greeting floods; the last seconds "bye" floods
        score[: int(p["skip_start"])] = np.minimum(score[: int(p["skip_start"])], 0)
        if p["skip_end"]:
            score[-int(p["skip_end"]):] = np.minimum(score[-int(p["skip_end"]):], 0)
        score = np.convolve(score, np.ones(3) / 3, mode="same")
    else:
        score = np.zeros(T)

    # ---- heatmap ------------------------------------------------------------
    heat = np.zeros(T)
    heatmap = info.get("heatmap") or []
    for seg in heatmap:
        a_, b_ = int(seg.get("start_time", 0)), int(math.ceil(seg.get("end_time", 0)))
        heat[max(0, a_):min(T, b_)] = seg.get("value", 0)
    has_heat = bool(heatmap)
    heat_med = float(np.median(heat)) if has_heat else 0.0

    # ---- comments -----------------------------------------------------------
    stamps = comment_timestamps(comments, duration, int(p["comment_min_likes"]))
    clusters = cluster_stamps(stamps)

    # ---- streamer audio -----------------------------------------------------
    has_audio = audio is not None and len(audio.get("loud_max", [])) > 60
    audio_stats: dict = {}
    aud = (audio_score(audio, T, int(p["baseline"]), channel=(use_prof or {}).get("audio"), stats_out=audio_stats)
           if has_audio else np.zeros(T))
    snd = sound_signals(audio, T, channel=(use_prof or {}).get("audio")) if has_audio else None
    if has_audio:
        aud[: int(p["skip_start"]) // 2] = np.minimum(aud[: int(p["skip_start"]) // 2], 0)

    # ---- 5. chat peaks ------------------------------------------------------
    thr = float(p["threshold"])
    # calm streams still have their best moments: if too few spikes clear the normal bar,
    # lower it to this stream's own top 0.5% (never below `min_threshold`)
    def adaptive(sig: np.ndarray, base_thr: float) -> float:
        n = len(_peaks(sig, base_thr, int(p["min_gap"]), int(p["min_clips"]), 45, 60))
        if n >= int(p["min_clips"]):
            return base_thr
        pos = sig[sig > 0]
        rel = float(np.percentile(pos, 99.5)) if len(pos) > 100 else base_thr
        return max(float(p["min_threshold"]), min(base_thr, rel))

    thr_used = adaptive(score, thr) if has_chat else thr
    athr_used = float(p["audio_threshold"])   # audio is already ranked per stream (_rate_ramp)
    peaks = _peaks(score, thr_used, int(p["min_gap"]), int(p["max_clips"]) * 3, 45, 60) if has_chat else []
    apeaks = (_peaks(aud, athr_used, int(p["min_gap"]), int(p["max_clips"]) * 2, 20, 30)
              if has_audio else [])

    # ---- 6. anchor chat spikes on the streamer's reaction + measure chat lag ----
    # Chat reacts some seconds AFTER the moment; the streamer's shout/laugh IS the moment.
    # For each chat spike, look back up to `anchor_window` s for the strongest audio reaction.
    pre = float(p["pre_context"])
    anchors: dict[int, dict] = {}
    if has_audio and has_chat:
        win = int(p["anchor_window"])
        for i, pk in enumerate(peaks):
            lo, hi = max(0, pk["onset"] - win), max(0, pk["onset"] - 2)
            if hi - lo < 3:
                continue
            j = lo + int(np.argmax(aud[lo:hi]))
            h = float(aud[j])
            if h < float(p["anchor_min_audio"]):
                continue
            lvl = max(1.0, 0.35 * h)
            on = j
            while on > 0 and j - on < 20 and aud[on - 1] > lvl:
                on -= 1
            end = j
            while end < T - 1 and end - j < 30 and aud[end + 1] > lvl:
                end += 1
            anchors[i] = {"peak": j, "onset": on, "end": end, "height": h, "delay": pk["onset"] - j}

    lag_source = "manual"
    delays = [a_["delay"] for a_ in anchors.values()]
    if p["lag"] is not None:
        lag = float(p["lag"])
    elif len(delays) >= 2:
        lag = float(np.median(delays))
        lag_source = f"measured: chat reacted a median {lag:.0f}s after the streamer at {len(delays)} moments"
    else:
        diffs = []
        for cl in clusters:
            if cl["w"] < 1.5:
                continue
            near = [pk for pk in peaks if 0 <= pk["onset"] - cl["t"] <= 40]
            if near:
                best = min(near, key=lambda pk: pk["onset"] - cl["t"])
                diffs.append(best["onset"] - cl["t"])
        if len(diffs) >= 3:
            lag = float(min(40.0, max(2.0, np.median(diffs))))
            lag_source = f"calibrated from {len(diffs)} comment timestamps"
        else:
            lag = float(p["default_lag"])
            lag_source = "default (not enough audio or timestamped comments to measure)"

    # ---- build candidates ---------------------------------------------------
    cands = []
    for i, pk in enumerate(peaks):
        an = anchors.get(i)
        # an anchor whose delay is far from this stream's typical delay is probably a coincidence
        # strong streamer reactions are trusted; weak ones must fit this stream's usual delay
        if an and (an["height"] >= float(p["audio_threshold"]) or abs(an["delay"] - lag) <= max(12.0, 0.6 * lag)):
            start = max(0.0, an["onset"] - pre)
            end = max(an["end"] + 8.0, pk["end"] - lag)
            end = min(max(end, start + 20), start + 90, T)
            cands.append({"start": start, "end": end, "cause": float(an["onset"]), "source": ["chat", "audio"],
                          "chat": pk, "anchor": an})
        else:
            cause = pk["onset"] - lag
            start = max(0.0, cause - pre)
            end = max(pk["peak"] - lag + 8, pk["end"] - lag)
            end = min(max(end, start + 20), start + 90, T)
            cands.append({"start": start, "end": end, "cause": max(0.0, cause), "source": ["chat"], "chat": pk})

    def overlaps(a0, a1):
        return any(not (a1 < c["start"] - 5 or a0 > c["end"] + 5) for c in cands)

    # strong audio reactions with no chat spike of their own become clips too
    for ap in apeaks:
        a_start = max(0.0, ap["onset"] - pre)
        a_end = ap["end"] + 8.0
        if not overlaps(a_start, a_end):
            end = min(max(a_end, a_start + 20), a_start + 90, T)
            cands.append({"start": a_start, "end": end, "cause": float(ap["onset"]), "source": ["audio"],
                          "chat": None})

    for cl in sorted(clusters, key=lambda c: -c["w"]):
        if cl["w"] < 2.0:
            continue
        s0, s1 = max(0.0, cl["t"] - 8), min(T, cl["t"] + 35)
        if overlaps(s0, s1):
            continue
        cands.append({"start": s0, "end": s1, "cause": float(cl["t"]), "source": ["comments"], "chat": None})

    if has_heat:
        hm_peaks = [s for i, s in enumerate(heatmap)
                    if s.get("value", 0) >= 0.6
                    and (i == 0 or s["value"] >= heatmap[i - 1].get("value", 0))
                    and (i == len(heatmap) - 1 or s["value"] >= heatmap[i + 1].get("value", 0))]
        added = 0
        for s in sorted(hm_peaks, key=lambda s: -s["value"]):
            mid = (s["start_time"] + s["end_time"]) / 2
            half = min(45.0, max(15.0, (s["end_time"] - s["start_time"]) / 2))
            s0, s1 = max(0.0, mid - half), min(T, mid + half)
            if s0 < 60:   # the start of every VOD is "most replayed" because people click in
                continue
            if overlaps(s0, s1):
                continue
            cands.append({"start": s0, "end": s1, "cause": s0, "source": ["heatmap"], "chat": None})
            added += 1
            if added >= 5:
                break

    # ---- 7. fuse + describe -------------------------------------------------
    user_w = {**DEFAULT_WEIGHTS, **(p.get("weights") or {})}
    wts = {"chat": user_w["chat"] if has_chat else 0, "audio": user_w["audio"] if has_audio else 0,
           "comments": user_w["comments"] if stamps else 0, "heat": user_w["heat"] if has_heat else 0}
    wsum = sum(wts.values()) or 1.0
    clips = []
    for c in cands:
        s0, s1 = c["start"], c["end"]
        pk = c["chat"]
        if pk:
            chat_z = pk["height"]
        elif has_chat:  # comment/heatmap candidate: how much did chat react in its window?
            a0, a1 = int(s0 + lag), int(min(T, s1 + lag))
            chat_z = max(0.0, float(score[a0:max(a0 + 1, a1)].max())) if a0 < T else 0.0
        else:
            chat_z = 0.0
        chat_n = 1 - math.exp(-chat_z / 8)
        audio_z = max(0.0, float(aud[int(s0):max(int(s0) + 1, int(s1))].max())) if has_audio else 0.0
        audio_n = min(1.0, audio_z / AUDIO_SCALE)
        streamer_sound = None
        if snd is not None:
            a0, a1 = int(s0), max(int(s0) + 1, int(s1))
            sh, la = float(snd["shout_r"][a0:a1].max()), float(snd["laugh_r"][a0:a1].max())
            if max(sh, la) >= 0.5:
                streamer_sound = "shouting" if sh >= la else "laughing"
        if has_audio and audio_z >= float(p["audio_threshold"]) and "audio" not in c["source"]:
            c["source"].append("audio")
        votes = [cl for cl in clusters if s0 - 10 <= cl["t"] <= s1 + 10]
        vote_w = sum(cl["w"] for cl in votes)
        com_n = 1 - math.exp(-vote_w / 4)
        h = float(heat[int(s0):max(int(s0) + 1, int(s1))].max()) if has_heat else 0.0
        heat_n = max(0.0, min(1.0, (h - heat_med) / max(1e-6, 1 - heat_med))) if has_heat else 0.0
        if votes and "comments" not in c["source"]:
            c["source"].append("comments")
        if has_heat and heat_n >= 0.5 and "heatmap" not in c["source"]:
            c["source"].append("heatmap")

        # reaction window in chat time
        r0 = pk["onset"] if pk else s0 + lag
        r1 = pk["end"] if pk else s1 + lag
        mix = emo[:, int(r0):int(r1) + 1].sum(axis=1)
        total = float(mix.sum())
        mix_pct = {e: (float(mix[i]) / total if total else 0.0) for i, e in enumerate(EMOTIONS)}
        dominant = max(mix_pct, key=mix_pct.get) if total >= 3 else None

        lo, hi = bisect_left(kept_t, r0 - 2), bisect_right(kept_t, r1)
        window = kept[lo:hi]
        norm_counts = Counter()
        first_seen = {}
        for k in window:
            key = normalize(k["x"]) if k["x"] else " ".join(k["e"][:3])
            if not key:
                continue
            norm_counts[key] += 1
            first_seen.setdefault(key, k["x"] or " ".join(k["e"][:6]))
        n_msgs = len(window)
        n_chatters = len({k["a"] for k in window})

        # low-diversity spike with no emotion = poll / giveaway / copypasta
        penalty = 1.0
        flags = []
        if n_msgs >= 20 and norm_counts:
            top_key, top_n = norm_counts.most_common(1)[0]
            if top_n / n_msgs > 0.5 and not classify_text({"x": top_key, "e": []}):
                penalty = 0.6
                flags.append(f'repetitive chat ("{top_key[:30]}") - maybe a poll or copypasta')

        fams = {"chat": chat_n, "audio": audio_n, "comments": com_n, "heat": heat_n}
        conf, firing = fuse_families(fams, wts, p)
        final = 100 * conf * penalty
        comment_samples = sorted((t for cl in votes for t in cl["top"]), key=lambda t: -t["likes"])[:3]
        clips.append({
            "start": round(s0, 1), "end": round(s1, 1), "cause": round(c["cause"], 1),
            "start_fmt": _fmt(s0), "end_fmt": _fmt(s1),
            "score": round(final, 1),
            "signals": {"families_firing": firing,
                        "chat": round(chat_n, 3), "audio": round(audio_n, 3), "comments": round(com_n, 3),
                        "heatmap": round(heat_n, 3), "audio_z": round(audio_z, 2) if has_audio else None,
                        "streamer_sound": streamer_sound,
                        "chat_peak_z": round(chat_z, 2) if has_chat else None,
                        "comment_votes": sum(cl["n"] for cl in votes)},
            "sources": c["source"],
            "reaction_window": [round(r0, 1), round(r1, 1)],
            "dominant": dominant,
            "dominant_label": EMOTION_LABELS.get(dominant, "General") if dominant else "General",
            "emotions": {e: round(v, 3) for e, v in mix_pct.items()},
            "messages_in_window": n_msgs,
            "chatters_in_window": n_chatters,
            "top_chat": [{"text": first_seen[k], "count": n} for k, n in norm_counts.most_common(6)],
            "comments": comment_samples,
            "flags": flags,
        })

    clips.sort(key=lambda c: -c["score"])
    # the same moment can be found by several signals: keep only the best-scoring version
    unique: list[dict] = []
    for c in clips:
        dur = max(1.0, c["end"] - c["start"])
        if all(min(c["end"], u["end"]) - max(c["start"], u["start"]) < 0.5 * min(dur, u["end"] - u["start"])
               for u in unique):
            unique.append(c)
    clips = unique[: int(p["max_clips"])]
    for i, c in enumerate(clips, 1):
        c["rank"] = i

    # ---- timeline for the UI -----------------------------------------------
    b = int(p["timeline_bin"])
    nb = math.ceil(T / b)
    pad = nb * b - T

    def binned(x, how):
        xx = np.pad(x, (0, pad)).reshape(nb, b)
        return getattr(xx, how)(axis=1)

    timeline = {
        "bin": b,
        "score": np.round(np.maximum(binned(score, "max"), 0), 2).tolist(),
        "chatters": binned(active, "sum").astype(int).tolist(),
        "heat": np.round(binned(heat, "max"), 3).tolist() if has_heat else [],
        "audio": np.round(np.maximum(binned(aud, "max"), 0), 2).tolist() if has_audio else [],
        "emotions": {e: binned(emo[i], "sum").astype(int).tolist() for i, e in enumerate(EMOTIONS)},
    }

    return {
        "params": dict(p),
        "stats": {
            "duration": T, "duration_fmt": _fmt(T),
            "messages": len(messages), "messages_kept": len(kept), "chatters": len(authors),
            "noise": dict(noise), "comments": len(comments), "timestamp_comments": len(stamps),
            "comment_clusters": len(clusters), "chat_peaks": len(peaks),
            "has_chat": has_chat, "has_heatmap": has_heat, "has_audio": has_audio, "audio_peaks": len(apeaks),
            "chat_threshold_used": round(thr_used, 2), "audio_threshold_used": round(athr_used, 2),
            "lag": round(lag, 1), "lag_source": lag_source,
            "spam_share": round(spam_share, 3) if kept else 0.0,
            "understood_share": round(sum(1 for k in kept if k["emos"] or k["exc"]) / max(1, len(kept)), 3),
            "learned_terms": len(terms), "learned_hits": learned_hits,
            "known_terms_used": sum(1 for t in terms.values() if t.get("known")),
            "channel_vocab": len(vocab),
            "profile_streams": int((use_prof or {}).get("streams") or 0),
        },
        "channel_profile": _profile_view(use_prof, meanings, emo_stats, terms, audio_stats),
        "_profile_contrib": profiles.trim({
            "terms": {t: {"votes": i["votes"], "n": i["messages"], "exc": i["exc_n"], "peak": round(i["peak"], 1)}
                      for t, i in terms.items()},
            "emoji": {t: {"votes": dict(s_["votes"]), "n": s_["n"]} for t, s_ in emo_stats.items() if s_["n"] >= 3},
            "audio": audio_stats.get("contrib") or {},
        }),
        "learned_terms": summarize(terms),
        "emotion_labels": EMOTION_LABELS,
        "emotion_order": EMOTIONS,
        "clips": clips,
        "timeline": timeline,
    }
