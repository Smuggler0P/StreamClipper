"""Learn a stream's own reaction vocabulary.

A word (or emoji / channel emote) is a *burst term* when many different chatters
suddenly type it within a short window, far above its usual rate in this stream.
e.g. in a football watchalong "goal", "vini", "golazo"; in a horror stream "jumpscare";
in a Hinglish chat "mardiya". No word list needed, so it works in any language.

Each burst term gets an emotion from what it co-occurs with during its bursts
(known emojis / words) or "hype" if those messages are typed excitedly.
Topic chatter (people listing player names calmly) gets no emotion and is ignored.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from lexicon import EMOTIONS


def discover_bursts(kept: list[dict], T: int, win: int = 20, min_users: int = 4,
                    min_ratio: float = 5.0, min_total: int = 6, prior: dict | None = None) -> dict:
    """kept: messages with keys t, a, toks, emos, exc.
    prior: optional channel profile {term: {"votes": {emotion: n}, "n": messages, "exc": excited}}
      from this channel's earlier streams (profiles.py). Known channel words need a smaller burst to
      count (a small chat typing its usual "vini" is a reaction), and their emotion is decided by the
      votes of all streams together, so one odd stream can't flip it.
    Returns {term: {"emotion", "mask"(bool array), "peak", "bursts", "excited", "votes", "known"}}."""
    prior = prior or {}
    occ: dict[str, set] = defaultdict(set)
    for k in kept:
        sec = int(k["t"])
        for tok in k["toks"]:
            occ[tok].add((sec, k["a"]))

    terms: dict[str, dict] = {}
    kernel = np.ones(win)
    for tok, s in occ.items():
        known = tok in prior and prior[tok].get("emotion") is not None
        mu, mr = (max(3, min_users - 1), min_ratio * 0.6) if known else (min_users, min_ratio)
        if len(s) < (min_total // 2 if known else min_total):
            continue
        # cheap pre-check on the sorted occurrence times: best count in any `win`-second window.
        # Only words that could pass get the full timeline (most of thousands of words don't).
        secs = np.sort(np.fromiter((sec for sec, _ in s), dtype=np.int64, count=len(s)))
        best = int((np.searchsorted(secs, secs + win, side="left") - np.arange(len(secs))).max())
        expected0 = max(len(s) / T * win, 0.3)
        if best < mu or best < mr * expected0:
            continue
        arr = np.bincount(secs, minlength=T)[:T].astype(float)
        cnt = np.convolve(arr, kernel, mode="same")
        expected = max(len(s) / T * win, 0.3)
        mask = (cnt >= mu) & (cnt >= mr * expected)
        if not mask.any():
            continue
        # a term that is "bursting" a large share of the stream is just common
        if mask.mean() > 0.04:
            continue
        starts = np.flatnonzero(mask[1:] & ~mask[:-1]).size + int(mask[0])
        terms[tok] = {"mask": mask, "peak": float(cnt.max()), "bursts": int(starts),
                      "ratio": float(cnt.max() / expected), "known": tok in prior}

    if not terms:
        return {}

    # emotion from co-occurrence inside the burst windows
    emo_votes: dict[str, Counter] = {t: Counter() for t in terms}
    n_msgs: Counter = Counter()
    n_exc: Counter = Counter()
    for k in kept:
        sec = int(k["t"])
        for tok in k["toks"]:
            info = terms.get(tok)
            if info is None or not info["mask"][sec]:
                continue
            n_msgs[tok] += 1
            n_exc[tok] += 1 if k["exc"] else 0
            for e in k["emos"]:
                if e != "clip":
                    emo_votes[tok][e] += 1

    # "excited" must mean more excited than this chat usually is (some chats type in caps always)
    base_exc = sum(1 for k in kept if k["exc"]) / max(1, len(kept))
    exc_needed = max(0.3, min(0.8, base_exc * 1.4))

    out = {}
    for tok, info in terms.items():
        here_votes = emo_votes[tok]
        votes = Counter(here_votes)
        n_all, exc_all = n_msgs[tok], n_exc[tok]
        pr = prior.get(tok)
        if pr:
            votes.update(pr.get("votes") or {})
            n_all += int(pr.get("n") or 0)
            exc_all += int(pr.get("exc") or 0)
        n = max(1, n_all)
        exc_share = exc_all / n
        emotion = None
        if votes and votes.most_common(1)[0][1] / n >= 0.25:
            emotion = votes.most_common(1)[0][0]
        elif exc_share >= exc_needed:
            emotion = "hype"
        info.update({"emotion": emotion, "excited": round(n_exc[tok] / max(1, n_msgs[tok]), 2),
                     "messages": n_msgs[tok], "votes": dict(here_votes), "exc_n": n_exc[tok]})
        out[tok] = info
    return out


def summarize(terms: dict, limit: int = 40) -> list[dict]:
    rows = [{"term": t, "emotion": i["emotion"], "peak_chatters": int(i["peak"]), "bursts": i["bursts"],
             "excited": i["excited"], "messages": i["messages"], "known": bool(i.get("known"))}
            for t, i in terms.items()]
    rows.sort(key=lambda r: (r["emotion"] is None, -r["peak_chatters"]))
    return rows[:limit]


__all__ = ["discover_bursts", "summarize", "EMOTIONS"]
