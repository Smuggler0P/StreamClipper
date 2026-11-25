"""Channel profiles: storage, no self-confirmation, emoji meanings, prior-aware burst words."""
import pytest

import profiles
from analyze import analyze
from burst import discover_bursts
from lexicon import classify, emoji_tokens
from tests_util import tiny_stream


@pytest.fixture(autouse=True)
def tmp_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "CHANNELS_DIR", tmp_path / "channels")


INFO = {"id": "vidAAAAAAAA", "channel_id": "UCtestchannel01", "channel": "Test", "duration": 3600}


def test_save_replaces_same_stream_and_prior_excludes_itself():
    c = {"terms": {"vini": {"votes": {"hype": 20}, "n": 30, "exc": 10, "peak": 8}}, "emoji": {}, "audio": {}}
    profiles.save_contribution(INFO, c)
    profiles.save_contribution(INFO, c)            # re-run: replaced, not counted twice
    prof = profiles.load("UCtestchannel01")
    assert list(prof["streams"]) == ["vidAAAAAAAA"]
    assert profiles.prior("UCtestchannel01", exclude="vidAAAAAAAA") is None
    pr = profiles.prior("UCtestchannel01", exclude="vidBBBBBBBB")
    assert pr["streams"] == 1 and pr["terms"]["vini"]["emotion"] == "hype"


def test_rejects_unsafe_channel_id():
    assert profiles.save_contribution({**INFO, "channel_id": "../../etc"}, {"terms": {"a": {}}}) is None
    assert profiles.load("../x") is None


def test_emoji_meaning_thresholds():
    # unknown emote: a little evidence is enough
    m = profiles.emoji_meanings({":_chanpog:": {"votes": {"hype": 12, "funny": 2}, "n": 40}})
    assert m[":_chanpog:"]["emotion"] == "hype"
    # overriding a known emoji (😭 funny -> sad) needs a lot
    assert "😭" not in profiles.emoji_meanings({"😭": {"votes": {"sad": 20}, "n": 50}})
    assert profiles.emoji_meanings({"😭": {"votes": {"sad": 60, "funny": 5}, "n": 200}})["😭"]["emotion"] == "sad"
    # flags are greetings, never a reaction
    assert profiles.emoji_meanings({"🇧🇩": {"votes": {"love": 50}, "n": 60}}) == {}


def test_learned_emoji_override_and_normalization():
    assert emoji_tokens({"x": "gg 🙏🏾", "e": []}) == ["🙏"]
    assert "funny" in classify({"x": "", "e": ["😭"]})
    assert classify({"x": "", "e": ["😭"]}, {"😭": "sad"}) == {"sad"}


def test_known_word_bursts_with_smaller_crowd():
    T = 600
    kept = [{"t": 300 + i, "a": f"u{i}", "toks": frozenset({"mardiya"}), "emos": frozenset(), "exc": True}
            for i in range(3)]
    kept += [{"t": float(t), "a": "x", "toks": frozenset({"other"}), "emos": frozenset(), "exc": False}
             for t in range(0, T, 7)]
    assert "mardiya" not in discover_bursts(kept, T)
    prior = {"mardiya": {"votes": {"hype": 30}, "n": 40, "exc": 30, "emotion": "hype"}}
    got = discover_bursts(kept, T, prior=prior)
    assert got["mardiya"]["emotion"] == "hype" and got["mardiya"]["known"]


def test_analyze_emits_contribution_and_uses_profile():
    info, msgs, _ = tiny_stream()
    info = {**info, "channel_id": "UCtestchannel01", "id": "vidAAAAAAAA"}
    r = analyze(info, msgs, [])
    contrib = r.pop("_profile_contrib")
    assert contrib["terms"] or contrib["emoji"]
    profiles.save_contribution(info, contrib)
    pr = profiles.prior("UCtestchannel01", exclude="vidBBBBBBBB")
    r2 = analyze({**info, "id": "vidBBBBBBBB"}, msgs, [], profile=pr)
    assert r2["stats"]["profile_streams"] == 1
    assert r2["channel_profile"]["previous_streams"] == 1
    off = analyze({**info, "id": "vidBBBBBBBB"}, msgs, [], {"use_profile": False}, profile=pr)
    assert off["stats"]["profile_streams"] == 0
