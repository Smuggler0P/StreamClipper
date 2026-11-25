"""End-to-end analysis on a synthetic stream with known events, plus fusion/ranking helpers."""
import random

import numpy as np

from analyze import DEFAULTS, _rate_ramp, analyze, fuse_families


def synthetic_stream(seed=1, duration=3 * 3600):
    random.seed(seed)
    filler = ["nice", "ok", "gg go next", "what rank is he", "this game is fun", "true", "who is winning"]
    msgs = []
    for t in range(duration):
        for _ in range(random.randint(0, 3)):
            msgs.append({"t": t + random.random(), "a": f"u{random.randint(0, 800)}", "n": "x",
                         "x": random.choice(filler), "e": [], "k": "text", "r": ""})
    events = {1800: ("LMAOOO", ["😂"]), 4000: ("NO WAY", ["😱"]), 7000: ("CLIP IT", ["🔥"]), 9000: ("1", [])}
    for ev, (txt, em) in events.items():
        for t in range(ev + 12, ev + 30):                    # chat reacts 12 s after the event
            for _ in range(random.randint(15, 30)):
                msgs.append({"t": t + random.random(), "a": f"r{random.randint(0, 3000)}", "n": "x",
                             "x": txt, "e": em, "k": "text", "r": ""})
    msgs.sort(key=lambda m: m["t"])
    comments = [{"text": "30:00 lmaooo", "likes": 120}, {"text": "1:06:40 no way he did that", "likes": 40},
                {"text": "1:56:40 insane", "likes": 5}, {"text": "30:01 dead", "likes": 3}]
    return {"duration": duration, "heatmap": []}, msgs, comments


def test_finds_planted_events_and_ignores_poll():
    info, msgs, comments = synthetic_stream()
    r = analyze(info, msgs, comments)
    top = r["clips"][:3]
    hits = {ev: any(c["start"] - 5 <= ev <= c["end"] for c in top) for ev in (1800, 4000, 7000)}
    assert all(hits.values()), hits
    assert not any(c["start"] <= 9000 <= c["end"] for c in r["clips"][:3])   # "type 1" poll is not a top clip
    labels = {round(c["start"] / 100): c["dominant"] for c in top}
    assert "funny" in labels.values() and "shock" in labels.values()
    assert 6 <= r["stats"]["lag"] <= 20                      # lag measured from comments (true: 12 s)


def test_per_hour_mode():
    info, msgs, comments = synthetic_stream()
    r = analyze(info, msgs, comments, {"per_hour": 1})
    assert len(r["clips"]) <= 3                              # 3 h stream -> at most 3 clips


def test_fusion_single_source_is_capped():
    p = DEFAULTS
    w = {"chat": .35, "audio": .35, "comments": .15, "heat": .15}
    one, f1 = fuse_families({"chat": 1.0, "audio": 0, "comments": 0, "heat": 0}, w, p)
    two, f2 = fuse_families({"chat": 0.6, "audio": 0.6, "comments": 0, "heat": 0}, w, p)
    assert f1 == 1 and f2 == 2
    assert one < p["single_source_cap"] < two                # two agreeing sources beat one loud source
    weak, _ = fuse_families({"chat": 0.3, "audio": 0, "comments": 0, "heat": 0}, w, p)
    assert weak < one                                        # cap keeps the order


def test_rate_ramp_scores_best_peaks_only():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1, 7200)
    for t in (1000, 3000, 5000):
        v[t] = 12                                            # three clear peaks in 2 hours
    r = _rate_ramp(v)
    assert all(r[t] == 1.0 for t in (1000, 3000, 5000))
    assert (r > 0.5).mean() < 0.01                           # noise mostly scores 0
