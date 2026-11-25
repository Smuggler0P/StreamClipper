"""Make the project's own tools (ffmpeg, deno) visible to yt-dlp and subprocesses.

Everything lives inside the project's .venv - nothing is installed system-wide.
Import this module first (app.py does) so os.environ["PATH"] includes .venv/Scripts.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

VENV_SCRIPTS = Path(sys.executable).parent
EXE = ".exe" if os.name == "nt" else ""
FFMPEG = VENV_SCRIPTS / f"ffmpeg{EXE}"


def ensure_ffmpeg() -> str:
    """Install the imageio-ffmpeg binary as .venv/Scripts/ffmpeg(.exe) so yt-dlp finds it by name."""
    if not FFMPEG.exists():
        import imageio_ffmpeg
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), FFMPEG)
    return str(FFMPEG)


def setup() -> None:
    ensure_ffmpeg()
    path = os.environ.get("PATH", "")
    if str(VENV_SCRIPTS) not in path.split(os.pathsep):
        os.environ["PATH"] = str(VENV_SCRIPTS) + os.pathsep + path


setup()
