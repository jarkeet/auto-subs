"""Environment helpers: macOS proxy auto-detection, binary lookup, fontconfig env."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FONTS_CONF = Path(__file__).resolve().parent / "fonts.conf"


def load_dotenv_file(env_path: Path | None = None) -> Path | None:
    """Load simple KEY=VALUE pairs from `.env` into os.environ without overriding existing vars."""
    path = env_path if env_path is not None else (REPO_ROOT / ".env")
    if not path.is_file():
        return None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ.setdefault(key, val)
    return path


def _parse_scutil_proxy(output: str) -> str | None:
    """Extract an HTTP(S) proxy URL from `scutil --proxy` output."""
    kv: dict[str, str] = {}
    for line in output.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$", line)
        if m:
            kv[m.group(1)] = m.group(2)

    if kv.get("HTTPSEnable") == "1" and kv.get("HTTPSProxy") and kv.get("HTTPSPort"):
        return f"http://{kv['HTTPSProxy']}:{kv['HTTPSPort']}"
    if kv.get("HTTPEnable") == "1" and kv.get("HTTPProxy") and kv.get("HTTPPort"):
        return f"http://{kv['HTTPProxy']}:{kv['HTTPPort']}"
    return None


def configure_system_proxy() -> str | None:
    """Populate HTTP(S)_PROXY env vars from macOS system settings when unset."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if os.environ.get(var):
            return os.environ[var]

    if sys.platform != "darwin":
        return None

    try:
        proc = subprocess.run(
            ["scutil", "--proxy"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    proxy_url = _parse_scutil_proxy(proc.stdout)
    if proxy_url:
        os.environ.setdefault("http_proxy", proxy_url)
        os.environ.setdefault("https_proxy", proxy_url)
        os.environ.setdefault("HTTP_PROXY", proxy_url)
        os.environ.setdefault("HTTPS_PROXY", proxy_url)
    return proxy_url


def find_binary(name: str) -> Path:
    """Locate ffmpeg/ffprobe in `<repo_root>/bin` first, then on `PATH`."""
    local = REPO_ROOT / "bin" / name
    if local.is_file() and os.access(local, os.X_OK):
        return local

    found = shutil.which(name)
    if found:
        return Path(found)

    raise FileNotFoundError(
        f"Required binary '{name}' not found in {local} or on PATH. "
        f"Please install {name} or place it in {REPO_ROOT / 'bin'}."
    )


def ffmpeg_env() -> dict[str, str]:
    """Return process environment with FONTCONFIG_FILE configured for macOS CJK fonts."""
    env = os.environ.copy()
    if FONTS_CONF.is_file():
        env.setdefault("FONTCONFIG_FILE", str(FONTS_CONF))
    return env
