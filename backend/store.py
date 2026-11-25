"""Compact on-disk storage for each stream (data/<video_id>/).

* Big files are gzipped JSON (`*.json.gz`), typically 5-10x smaller.
* The raw YouTube chat dump (100+ MB for busy streams) is never kept: it is parsed
  into a compact message list and deleted.
* Old uncompressed files from earlier versions are converted on first use.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

COMPRESSED = ("messages", "comments", "result", "transcripts")   # feedback stays plain JSON (tiny, readable)


def _gz(vdir: Path, name: str) -> Path:
    return vdir / f"{name}.json.gz"


def _plain(vdir: Path, name: str) -> Path:
    return vdir / f"{name}.json"


def exists(vdir: Path, name: str) -> bool:
    return _gz(vdir, name).exists() or _plain(vdir, name).exists()


def load(vdir: Path, name: str, default=None):
    gz = _gz(vdir, name)
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    plain = _plain(vdir, name)
    if plain.exists():
        data = json.loads(plain.read_text(encoding="utf-8"))
        if name in COMPRESSED:      # migrate old file
            save(vdir, name, data)
        return data
    return default


def save(vdir: Path, name: str, data) -> None:
    if name in COMPRESSED:
        tmp = _gz(vdir, name).with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        tmp.replace(_gz(vdir, name))
        _plain(vdir, name).unlink(missing_ok=True)
    else:
        _plain(vdir, name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def delete(vdir: Path, name: str) -> None:
    _gz(vdir, name).unlink(missing_ok=True)
    _plain(vdir, name).unlink(missing_ok=True)


def compact(vdir: Path) -> dict:
    """Convert old files and drop the raw chat dump once messages are parsed. Returns sizes."""
    for name in COMPRESSED:
        if _plain(vdir, name).exists():
            load(vdir, name)
    if exists(vdir, "messages"):
        for raw in ("chat.jsonl", "raw.live_chat.json", "raw.live_chat.json.part"):
            (vdir / raw).unlink(missing_ok=True)
    return {p.name: p.stat().st_size for p in vdir.iterdir() if p.is_file()}
