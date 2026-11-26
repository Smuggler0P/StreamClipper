# StreamClipper

**Find the best moments in any finished YouTube livestream—automatically.**

Paste a YouTube livestream link, and StreamClipper scans chat activity, streamer audio energy, viewer comments, and YouTube's "Most replayed" heatmap to return ranked highlight timestamps labeled by emotion. Pair it with **[ShortsMaker](https://github.com/Smuggler0P/ShortsMaker)** to turn those timestamps directly into vertical YouTube Shorts and Instagram Reels.

> **Branch:** `Himanshu`

---

## Quick Start (Windows)

### 1. Prerequisites
- **Python 3.12** — download from [python.org](https://www.python.org/downloads/) (check **Add `python.exe` to PATH** during installation).
- **Git** (if cloning from GitHub).

### 2. Get the Code
```bash
git clone -b Himanshu https://github.com/Smuggler0P/StreamClipper.git
cd StreamClipper
```

> **Tip:** If you also use **ShortsMaker**, place both folders side by side (for example, `D:\Tools\StreamClipper` and `D:\Tools\ShortsMaker`) so ShortsMaker can automatically detect your analyzed streams.

### 3. One-Time Setup
Double-click **`setup.bat`**.

This creates a local `.venv` inside the project folder, installs the pinned dependencies from `requirements.txt` (including `ffmpeg`, `deno`, and `yt-dlp`—nothing is installed system-wide), and downloads the required models (~200 MB).

### 4. Launch the App
Double-click **`run.bat`** and open:

```text
http://localhost:18400
```

> **Note:** Use `localhost` rather than `127.0.0.1`—YouTube's embedded player can block playback on bare IP addresses.

You can also start the server manually from a terminal:

```bash
.venv\Scripts\python -m uvicorn app:app --app-dir backend --port 18400
```

All analyzed stream data is saved locally in `data/` (ignored by Git).

---

## How It Works

StreamClipper **streams audio directly into memory** (`yt-dlp` → `ffmpeg` → `numpy`), analyzes it on the fly, and discards the raw media. Only lightweight feature files (~170 KB of loudness/sound tags and top-clip transcripts) are stored in `data/<video_id>/`.

| Stage | Module | What It Does |
|---|---|---|
| **Ingest** | `backend/ingest.py` | Fetches video metadata, "Most replayed" heatmap, chat replay, and top comments. |
| **Fast Chat** | `backend/chat_fast.py` | Splits chat into 64 time segments and downloads 16 in parallel with keep-alive + gzip, deduplicating by message ID (falls back to `yt-dlp` if needed). |
| **Lexicon** | `backend/lexicon.py` | Scores English emotion words, sports terms, emojis, and language-agnostic excitement markers (CAPS, stretched words, `!!!`), while filtering noise. |
| **Burst Words** | `backend/burst.py` | Learns stream-specific reaction words (e.g., `"goal"`, `"vini"`, `"mardiya"`) when many chatters type them together, inferring emotion from surrounding words and emojis. |
| **Audio Pass** | `backend/audio.py` | Streams original-language audio (`-S lang,abr:48`) through 8 worker processes to compute per-second loudness, pitch, brightness, and float YAMNet sound tags (shouting, laughter, cheering, speech, music). |
| **Analysis & Fusion** | `backend/analyze.py` | Computes chat hype and audio excitement relative to the stream's own baseline, applies spam weighting, measures per-stream chat delay (anchoring chat spikes up to 45 s back to the streamer's reaction with 15 s of setup), and fuses signals into a `0–100` score. |
| **Speech** | `backend/speech.py` | Runs `faster-whisper` (`base`, CPU) on top clip windows in parallel to extract spoken reactions, transcripts, and sentence-aligned clip edges. |
| **API & UI** | `backend/app.py`, `frontend/index.html` | Serves the local-only web UI (`?view=<id>`), interactive zoomable timeline charts, clip cards, weight sliders, and 👍/👎 feedback (`data/<id>/feedback.json`). |

### Scoring Breakdown
- **Chat Score:** `0.35·z(reacting) + 0.20·z(active) + 0.25·max z(one emotion) + 0.20·z(excited typing) + clip-request bonus`, measured as unique chatters per second against a rolling 10-minute baseline.
- **Audio Score:** `0.55·(held loudness + pitch + brightness) + 0.45·max(shouting, 0.8·laughter)`, ranked against the streamer's own peaks (silent/muted stretches are ignored).
- **Final Score (0–100):** Weighted combination of **Chat (35%)**, **Audio (35%)**, **Comments (15%)**, and **Heatmap (15%)**, with an agreement bonus when chat and audio fire together and up to `+6` for spoken reactions. Missing sources are dropped and remaining weights rescaled.

---

## Channel Profiles

Each analysis saves learned channel traits in `data/channels/<channel_id>.json` (a few KB of plain JSON—delete the file anytime to reset a channel). A stream never uses its own entry; only *other* streams from the same channel inform future runs:

- **Confirmed Reaction Words:** Words the channel's chat previously rallied around require a smaller burst threshold in future streams.
- **Audience Emoji Meanings:** Learns what custom emotes or emojis mean to that specific community based on adjacent words (ignoring country-flag greetings).
- **Streamer Voice Baseline:** Tracks the streamer's typical loudness, pitch, brightness, and peak energy so calmer streams are scored fairly.

You can inspect learned traits in the **Channel profile** card in the UI (★ marks known channel words) or disable them under **Advanced settings**.
- API endpoints: `GET /api/channels` and `GET /api/channels/<channel_id>`.

---

## Performance & Storage

- **Parallel execution:** Chat download, comments, audio analysis, and progressive Whisper transcription run concurrently—early results appear as soon as audio finishes.
- **No raw chat bloat:** Chat is stored as gzipped JSON without raw dumps (e.g., 395k messages compress to ~11.6 MB instead of ~1 GB).
- **Instant re-scoring:** Adjust weight sliders and click **Re-score** in the UI (`/api/rescore`) to re-rank clips from cache without re-downloading.

---

## Models & Configuration

Models are downloaded once into `models/` during `setup.bat`:
- `yamnet.tflite` / `yamnet_float.tflite` — sound event detection
- `whisper/` — `faster-whisper` `base` model (~140 MB)

**Where to tune:**
- **UI (Advanced settings):** Chat delay, sensitivity, clip count, setup padding, and toggles for audio/speech.
- **Emotion & filter words:** `backend/lexicon.py`
- **Weights & thresholds:** `DEFAULTS` in `backend/analyze.py`
- **Download & audio concurrency:** `WORKERS` / `SEGMENTS` in `backend/chat_fast.py` and `AUDIO_WORKERS` in `backend/audio.py`

---

## Running Tests

```bash
.venv\Scripts\python -m pytest tests
```

Covers text/lexicon scoring, spam weighting, comment filtering, synthetic-stream analysis, signal fusion, parallel chat downloading, storage, transcript caching, and API endpoints.
