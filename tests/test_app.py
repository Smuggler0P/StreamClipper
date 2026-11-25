"""API: local-only security, validation, feedback storage, re-score from cache."""
import pytest
from fastapi.testclient import TestClient

import app as appmod
import store
from tests_util import tiny_stream


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "DATA_DIR", tmp_path)
    return TestClient(appmod.app, base_url="http://127.0.0.1")


def test_rejects_foreign_host(client):
    r = client.get("/api/history", headers={"Host": "evil.example.com"})
    assert r.status_code == 403


def test_rejects_non_json_post(client):
    r = client.post("/api/analyze", content="url=x", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 415


def test_bad_url(client):
    assert client.post("/api/analyze", json={"url": "https://example.com/video"}).status_code == 400


def test_feedback_and_rescore(client, tmp_path):
    vid = "abcdefghijk"
    vdir = tmp_path / vid
    vdir.mkdir()
    info, msgs, comments = tiny_stream()
    store.save(vdir, "info", {**info, "id": vid, "title": "t"})
    store.save(vdir, "messages", msgs)
    store.save(vdir, "comments", comments)

    r = client.post("/api/rescore", json={"id": vid, "weights": {"chat": 1, "audio": 0, "comments": 0, "heat": 0},
                                          "per_hour": 2})
    assert r.status_code == 200, r.text
    clips = r.json()["clips"]
    assert clips and len(clips) <= 2
    assert client.get(f"/api/result/{vid}").status_code == 200

    c = clips[0]
    assert client.post("/api/feedback", json={"id": vid, "start": c["start"], "end": c["end"], "vote": 1}).json()["votes"] == 1
    assert client.get(f"/api/feedback/{vid}").json()[0]["vote"] == 1
    client.post("/api/feedback", json={"id": vid, "start": c["start"], "end": c["end"], "vote": 0})
    assert client.get(f"/api/feedback/{vid}").json() == []
    assert client.post("/api/feedback", json={"id": "../../etc", "start": 0, "end": 1, "vote": 1}).status_code == 400
