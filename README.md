# StreamClipper

Paste a finished YouTube live stream link and get ranked highlight timestamps.
These are the moments where chat reacted much more than it normally does, labelled by emotion.
Its companion **ShortsMaker** turns those timestamps into vertical Shorts/Reels.

## Setup (once, Windows)
1. Install **Python 3.12** from https://www.python.org/downloads/ (tick *Add python.exe to PATH*).
2. Put this folder somewhere, e.g. `D:\Tools\StreamClipper`. If you also use ShortsMaker, put both
   folders side by side (`D:\Tools\StreamClipper` and `D:\Tools\ShortsMaker`) so it finds the results.
3. Double-click **`setup.bat`**. It creates `.venv` inside this folder, installs the exact package
   versions from `requirements.txt` (ffmpeg, deno and yt-dlp come as Python packages, nothing is
   installed system-wide) and downloads the models (~200 MB). Takes a few minutes.

## Run
Double-click `run.bat`, which opens http://localhost:18400 (use `localhost`, not `127.0.0.1`:
YouTube's embedded player can refuse pages on a bare IP address).
Or run: `.venv\Scripts\python -m uvicorn app:app --app-dir backend --port 18400`

Your analysed streams are saved in `data/` (not part of the repository).

## How it works
Nothing but tiny feature files is ever saved. Audio is **streamed** from YouTube into memory
(yt-dlp → ffmpeg → numpy), analyzed, and thrown away. Only numbers stay in `data/<id>/`:
loudness and sound tags (~170 KB) and transcripts of the top clips (text).

| Step | File | What it does |
|---|---|---|
| Ingest | `backend/ingest.py` | metadata, "Most replayed" heatmap, chat replay, top comments |
| Lexicon | `backend/lexicon.py` | English emotion words and emojis, sports words, noise filters, excitement markers (stretched words, CAPS, !!!) that work in any language |
| Burst words | `backend/burst.py` | learns *this stream's* reaction words (e.g. "goal", "vini", "mardiya") from words many chatters suddenly type together; emotion comes from the words and emojis around them |
| Audio | `backend/audio.py` | one streaming pass: loudness, pitch and brightness per second, plus YAMNet sound tags (shouting, laughter, cheering, speech, music) |
| Analysis | `backend/analyze.py` | chat hype score, audio excitement score, anchoring each chat spike on the streamer's reaction, measured chat delay, fusion |
| Speech | `backend/speech.py` | Whisper (base, CPU) on the top 20 clips, translated to English: spoken reactions, sentence-aligned clip edges, transcript |
| API / UI | `backend/app.py`, `frontend/index.html` | jobs, saved results (`?view=<id>`), timeline charts, clip cards |

**Chat score:** `0.35·z(reacting) + 0.20·z(active) + 0.25·max z(one emotion) + 0.20·z(excited typing) + clip-request bonus`.
Everything is counted as unique chatters per second and compared with the stream's own rolling 10-minute normal.

**Audio score:** `0.55·(held loudness + pitch + brightness) + 0.45·max(shouting, 0.8·laughter)`.
Each part is compared with the streamer's own normal, and muted or silent stretches are ignored.

**Anchoring:** for every chat spike, look back up to 45 s for the streamer's strongest reaction. The clip starts there, minus 15 s of setup.
The time gap between the two is the chat delay, which is *measured* per stream (27 s on the RM vs Celta stream). Strong audio peaks with no chat spike become clips too.

**Final score (0–100):** chat 35%, audio 35%, comments 15%, heatmap 15%.
- Agreement bonus when chat and audio both fire.
- Up to +6 for spoken reactions.
- Missing sources are dropped and the remaining weights rescaled.

## Speed and storage
- **Fast chat download** (`backend/chat_fast.py`):
  - The replay is split into 64 time segments and fetched 16 at a time.
  - Each worker keeps its connection open (keep-alive) and asks for gzip-compressed responses.
  - Duplicate messages at segment edges are removed by message id.
  - If anything goes wrong, it falls back to yt-dlp's normal downloader.
  - Validated against yt-dlp: 12,493 vs 12,495 messages on RM vs Celta, in 9 s instead of ~2 min.
- **In parallel:** chat download, comments and the audio pass run at the same time.
- **Audio:** 30 s blocks are analyzed in 8 worker *processes* (no GIL) while later blocks are still streaming, so analysis keeps up with the download.
  YAMNet only returns the 33 classes we use. Output is identical to the single-threaded version.
- **Analysis:** each distinct chat message is classified once (395k messages → 128k distinct), and burst-word candidates are pre-checked cheaply.
  395k messages are analyzed in ~25–30 s.
- **Speech:** Whisper runs 4 windows at a time. While chat is still downloading, the strongest audio moments are pre-transcribed, and transcripts are cached by time range.
- **Early results** from audio and comments appear as soon as audio is done, and update when chat finishes.
- **Duplicates:** the same moment found by several signals shows up once.
- **Storage:** gzipped JSON, and the raw chat is never written to disk.
  IShowSpeed's 395k messages take 11.6 MB, where the raw dump was ~1 GB.

Measured on this laptop (Core Ultra 7, 16 GB, no GPU):

| Part | Before | Now |
|---|---|---|
| Chat, RM vs Celta (12k msgs) | ~2 min | **9 s** |
| Chat, IShowSpeed 6h (395k msgs) | ~45 min (yt-dlp) | 8.3 min with v1 parallel; v2 (keep-alive + gzip) is 2.5× faster again on RM |
| Audio pass, 3h20m | 109 s | **56 s** (= download speed) |
| Analysis, 395k msgs | 70+ s | **~25–30 s** |
| RM vs Celta full fresh run | ~7–8 min | **3m43s** before the latest chat/audio upgrades |

## Ideas adopted from the cliplsg project
| Idea | Where |
|---|---|
| Original-language audio track (`-S lang,abr:48`). Videos can carry ~19 AI-dubbed tracks. | `audio.py` |
| Float YAMNet via LiteRT (16 MB, checksum-pinned). MediaPipe's model is int8 and hides faint laughter. Runs in 8 processes, keeping up with the download. | `audio.py` |
| Spam weighting: same author + same text in 30 s counts 0; an author's n-th message in 10 s counts 1/n; the j-th copy of a chant in 15 s counts 1/sqrt(j). 21% of the RM chat was spam. | `analyze.message_weights` |
| Chat downloader setup through yt-dlp's own page parsing and API headers (visitor id), plus clickTracking and a 5 s look-back. It falls back to our parser and then to yt-dlp. | `chat_fast.py` |
| Comment filters: navigation ("stream starts at 1:51") and clock times ("3:30 pm") are ignored, plus a minimum-likes setting. | `analyze.comment_timestamps` |
| Rank-based audio: each audio signal scores by how it ranks among the stream's own peaks (best ~3 per hour = full). | `analyze._rate_ramp` |
| Fusion: weighted mean of the two strongest sources, +0.1 per extra firing source. A clip backed by only one source is soft-capped below 0.5. | `analyze.fuse_families` |
| UI: weight sliders + Re-score from cache (no download), Top N / Best N per hour, drag-to-zoom on all charts, playhead, loop clip. | `frontend/index.html`, `/api/rescore` |
| 👍/👎 per clip, saved to `data/<id>/feedback.json` (labels for calibrating weights later). | `/api/feedback` |
| Local-only server: foreign Host headers and non-JSON POSTs are rejected. | `app.local_only` |
| Tests: `.venv\Scripts\python -m pytest tests`. Covers text, spam, comments, synthetic-stream analysis, fusion, the parallel chat download against a fake API, storage, the transcript cache and the API. | `tests/` |

We also fixed: the transcript check used the old cache format, so re-runs always re-streamed the whole audio. Speech now transcribes each window as soon as its audio has streamed in (`audio.ProgressivePCM`).

## Channel profiles (step 4)

Every analysis saves what it learned about the channel in `data/channels/<channel_id>.json`
(plain JSON, a few KB; delete a file to reset that channel). Each stream stores its own entry,
so re-running a stream replaces it instead of counting it twice, and a stream never uses its
own entry. Only the channel's *other* streams feed its analysis.

* **Reaction words**: burst words with the emotions they appeared with. Words this channel's
  chat confirmed in earlier streams count as reactions everywhere in a new stream, and need a
  smaller burst (useful for small chats). Their emotion is decided by all streams' votes together.
* **Emoji meanings**: what each emoji or channel emote means to this audience, judged by the
  *words* typed next to it (once per chatter per minute). An unknown emote needs 12 chatters
  with 60% agreement. Overriding a built-in meaning (😭 = laughing vs sad) needs 40 chatters with
  70% agreement. Country flags are ignored, since they're greetings.
* **Streamer's voice**: usual loudness, pitch and brightness, plus how strong their best moments
  usually are. On a calm stream, a moment needs about 90% of that usual level to get full audio
  credit. Loud streams are unaffected.

The UI shows a *Channel profile* card, and ★ marks words already known from the channel.
Switch the profile off under Advanced settings to compare. API: `GET /api/channels`,
`GET /api/channels/<channel_id>`.

## Models (in `models/`, downloaded once)
- `yamnet.tflite` (4 MB, sound events, via MediaPipe)
- `whisper/` faster-whisper *base* (~140 MB). *small* was 30× slower on this CPU.

## Tuning
- Words: `backend/lexicon.py`
- Weights and thresholds: `DEFAULTS` in `backend/analyze.py`
- Download parallelism: `WORKERS` / `SEGMENTS` in `backend/chat_fast.py`, `AUDIO_WORKERS` in `backend/audio.py`
- From the UI (Advanced settings): delay, sensitivity, clip count, setup time, audio on/off, speech on/off
