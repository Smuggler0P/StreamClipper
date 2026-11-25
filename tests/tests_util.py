import random


def tiny_stream(duration=3600, seed=3):
    """1 h of quiet chat with two clear reaction bursts."""
    random.seed(seed)
    msgs = []
    for t in range(duration):
        if random.random() < 0.8:
            msgs.append({"t": t + random.random(), "a": f"u{random.randint(0, 200)}", "n": "x",
                         "x": random.choice(["ok", "nice", "hmm", "true"]), "e": [], "k": "text", "r": ""})
    for ev, txt in ((900, "LMAOOO"), (2700, "NO WAY")):
        for t in range(ev, ev + 15):
            for _ in range(12):
                msgs.append({"t": t + random.random(), "a": f"r{random.randint(0, 999)}", "n": "x",
                             "x": txt, "e": [], "k": "text", "r": ""})
    msgs.sort(key=lambda m: m["t"])
    return {"duration": duration, "heatmap": []}, msgs, [{"text": "15:00 lol", "likes": 30}]
