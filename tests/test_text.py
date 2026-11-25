"""Lexicon, excitement markers, tokens, noise filters, comment timestamps, spam weights."""
from analyze import NAV_RE, comment_timestamps, message_weights, DEFAULTS
from lexicon import classify, excitement, is_noise, tokens


def test_classify_basic():
    assert "funny" in classify({"x": "LMAOOOO", "e": []})
    assert "shock" in classify({"x": "NO WAY", "e": []})
    assert "clip" in classify({"x": "clip it", "e": []})
    assert "hype" in classify({"x": "GOALLL", "e": []})
    assert classify({"x": "what game is this", "e": []}) == set()      # long question, not a reaction
    assert "shock" in classify({"x": "WHAT", "e": []})                  # short exclamation is
    assert "funny" in classify({"x": "", "e": ["💀"]})
    assert "funny" in classify({"x": "", "e": [":face-blue-laughing:"]})


def test_excitement_and_tokens():
    assert excitement({"x": "VINIIIII", "e": []})
    assert excitement({"x": "what???", "e": []})
    assert not excitement({"x": "nice play", "e": []})
    assert tokens({"x": "GOalllll VINIIII"}) == {"goal", "vini"}        # stretched words fold together
    assert "bhai" not in tokens({"x": "bhai goal"})                    # Hinglish filler is a stopword


def test_noise_filters():
    assert is_noise({"x": "!discord", "e": [], "n": "x"}) == "command"
    assert is_noise({"x": "hi", "e": [], "n": "x"}) == "greeting"
    assert is_noise({"x": "I was here", "e": [], "n": "x"}) == "greeting"
    assert is_noise({"x": "1", "e": [], "n": "x"}) == "poll"
    assert is_noise({"x": "lol", "e": [], "n": "Nightbot"}) == "bot"
    assert is_noise({"x": "lol", "e": [], "n": "x", "r": "owner"}) == "owner"
    assert is_noise({"x": "LMAO", "e": [], "n": "x"}) is None


def test_comment_timestamps_filters():
    comments = [
        {"text": "38:10 he is losing it", "likes": 50},
        {"text": "stream starts at 1:51", "likes": 500},          # navigation, not a moment
        {"text": "see you at 3:30 pm", "likes": 40},               # clock time
        {"text": "12:00 lol", "likes": 0},                         # below min likes
        {"text": "99:99 nonsense", "likes": 9},
    ]
    stamps = comment_timestamps(comments, duration=4 * 3600, min_likes=2)
    assert [s["t"] for s in stamps] == [38 * 60 + 10]
    assert NAV_RE.search("skip to ")


def _msg(t, a, x):
    return {"t": t, "a": a, "x": x, "e": []}


def test_spam_weights():
    p = DEFAULTS
    flood = [_msg(i * 0.5, "spammer", "LOL") for i in range(10)]
    w = message_weights(flood, p)
    assert w[0] > 0 and w[1:].sum() == 0                               # same author, same text -> 0
    chant = [_msg(i * 0.01, f"u{i}", "W") for i in range(800)]
    assert 40 < message_weights(chant, p).sum() < 70                   # 800 copies ~ 55 messages
    varied = [_msg(i * 0.5, f"u{i}", f"reaction {i}") for i in range(20)]
    assert message_weights(varied, p).sum() == 20                      # organic variety keeps full weight
