"""Parallel chat downloader (against a fake replay API), storage, transcript cache, burst words."""
import json

import numpy as np

import chat_fast
import ingest
import store
from burst import discover_bursts
from speech import Transcripts

TOTAL_MS = 600_000
MSGS = [(i * 100, f"m{i}") for i in range(TOTAL_MS // 100)]     # one message per 100 ms


def fake_request(url, body=None, retries=5):
    """Like YouTube: the first token + playerOffsetMs seeks, later tokens carry the position."""
    tok = body["continuation"]
    if tok == "c":
        off = int(body["currentPlayerState"]["playerOffsetMs"])
        start = next((i for i, m in enumerate(MSGS) if m[0] >= off), len(MSGS))
    else:
        start = int(tok[1:])
    chunk = MSGS[start:start + 40]
    actions = [{"replayChatItemAction": {"videoOffsetTimeMsec": str(t), "actions": [{"addChatItemAction": {"item": {
        "liveChatTextMessageRenderer": {"id": mid, "message": {"runs": [{"text": "hi " + mid}]},
                                        "authorExternalChannelId": "a", "authorName": {"simpleText": "a"}}}}}]}}
               for t, mid in chunk]
    lc = {"actions": actions}
    if start + 40 < len(MSGS):
        lc["continuations"] = [{"liveChatReplayContinuationData": {"continuation": f"n{start + 40}"}}]
    return json.dumps({"continuationContents": {"liveChatContinuation": lc}}).encode()


def test_parallel_chat_download_is_complete_and_deduplicated(monkeypatch):
    monkeypatch.setattr(chat_fast, "setup", lambda vid: ("key", {}, "c"))
    monkeypatch.setattr(chat_fast, "_request", fake_request)
    objs = chat_fast.download("x" * 11, TOTAL_MS // 1000, lambda *_: None, workers=4, segments=8)
    msgs = ingest.parse_chat_objects(objs)
    assert [m["x"] for m in msgs] == ["hi " + mid for _, mid in MSGS]   # every message once, in order


def test_store_roundtrip_and_migration(tmp_path):
    store.save(tmp_path, "messages", [{"t": 1, "x": "hi"}])
    assert (tmp_path / "messages.json.gz").exists()
    assert store.load(tmp_path, "messages") == [{"t": 1, "x": "hi"}]
    (tmp_path / "comments.json").write_text(json.dumps([{"text": "a"}]), encoding="utf-8")   # old format
    assert store.load(tmp_path, "comments") == [{"text": "a"}]
    assert (tmp_path / "comments.json.gz").exists() and not (tmp_path / "comments.json").exists()
    (tmp_path / "chat.jsonl").write_text("raw", encoding="utf-8")
    store.compact(tmp_path)
    assert not (tmp_path / "chat.jsonl").exists()            # raw dump dropped once messages exist


def test_transcript_coverage(tmp_path):
    tr = Transcripts(tmp_path)
    tr.add(100, 160, [{"start": 101, "end": 104, "text": "GOAL"}])
    assert tr.missing(110, 150) == []
    assert tr.missing(90, 170) == [(90, 100), (160, 170)]
    tr.save()
    assert Transcripts(tmp_path).window(100, 110)[0]["text"] == "GOAL"


def test_burst_words_learned_with_emotion():
    kept = []
    for t in range(3600):
        kept.append({"t": t, "a": f"u{t % 50}", "toks": {"chat"}, "emos": set(), "exc": False})
    for i in range(40):                                       # 40 people type "golazo" excitedly at once
        kept.append({"t": 2000 + i * 0.2, "a": f"r{i}", "toks": {"golazo"}, "emos": {"hype"}, "exc": True})
    kept.sort(key=lambda k: k["t"])
    terms = discover_bursts(kept, 3600)
    assert "golazo" in terms and terms["golazo"]["emotion"] == "hype"
    assert "chat" not in terms                                # constant chatter is not a burst
