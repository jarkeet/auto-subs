"""Groq cloud Whisper ASR with silence-aware chunking, word alignment, resume, and progress."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from .env import ffmpeg_env, find_binary
from .media import extract_audio_mp3
from .transcribe import RawSegment, Word

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MAX_UPLOAD_BYTES = 24 * 1024 * 1024  # Keep safe margin below Groq's 25 MB limit

_LANGUAGE_MAP = {
    "english": "en",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "portuguese": "pt",
    "russian": "ru",
    "italian": "it",
    "dutch": "nl",
    "arabic": "ar",
    "hindi": "hi",
}

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")
_RETRY_MSG_RE = re.compile(
    r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*([0-9.]+)s",
    re.IGNORECASE,
)


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def normalize_whisper_language(lang: str | None) -> str:
    """Normalize Whisper full language names (e.g. `English`) to ISO codes (`en`)."""
    raw = (lang or "").strip().lower()
    if not raw:
        return "en"
    if raw in _LANGUAGE_MAP:
        return _LANGUAGE_MAP[raw]
    if len(raw) in (2, 3) and raw.isalpha():
        return raw
    return raw


def resolve_groq_model(model_size: str) -> str:
    """Map CLI model names to Groq Whisper API model IDs."""
    m = (model_size or "").strip().lower()
    if m in ("whisper-large-v3", "large-v3"):
        return "whisper-large-v3"
    return "whisper-large-v3-turbo"


def detect_silences(
    audio_path: Path,
    noise_db: float = -32.0,
    min_duration: float = 0.35,
) -> list[tuple[float, float]]:
    """Detect silence intervals `(start, end)` in an audio file via FFmpeg silencedetect."""
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-i",
        str(audio_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=ffmpeg_env(), check=False)
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        ms = _SILENCE_START_RE.search(line)
        if ms:
            cur_start = float(ms.group(1))
            continue
        me = _SILENCE_END_RE.search(line)
        if me and cur_start is not None:
            end = float(me.group(1))
            if end > cur_start:
                silences.append((cur_start, end))
            cur_start = None
    return silences


def choose_split_points(
    total_duration: float,
    chunk_seconds: float,
    silences: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Split `[0, total_duration]` into non-overlapping chunks snapping to silence midpoints."""
    total = max(0.0, float(total_duration))
    chunk = max(10.0, float(chunk_seconds))
    if total <= chunk:
        return [(0.0, total)]

    lookback = min(45.0, chunk * 0.25)
    lookahead = min(15.0, chunk * 0.10)

    ranges: list[tuple[float, float]] = []
    cur = 0.0
    while cur < total:
        remaining = total - cur
        if remaining <= chunk * 1.15:
            ranges.append((round(cur, 3), round(total, 3)))
            break

        target = cur + chunk
        win_lo = max(cur + 5.0, target - lookback)
        win_hi = min(total - 5.0, target + lookahead)

        best_mid: float | None = None
        best_dist = float("inf")
        for s_start, s_end in silences:
            mid = (s_start + s_end) / 2.0
            if win_lo <= mid <= win_hi:
                dist = abs(mid - target)
                if dist < best_dist:
                    best_dist = dist
                    best_mid = mid

        split_at = best_mid if best_mid is not None else min(target, total)
        if split_at <= cur + 1.0:
            split_at = min(target, total)
        ranges.append((round(cur, 3), round(split_at, 3)))
        cur = split_at

    return ranges


def _alnum_key(token: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", token).lower()


def parse_groq_verbose_json(
    payload: dict[str, Any],
    time_offset: float = 0.0,
) -> tuple[str, list[RawSegment]]:
    """Parse Groq `verbose_json` response and align top-level word timings onto segments."""
    lang = normalize_whisper_language(payload.get("language"))
    top_words = payload.get("words") or []
    raw_segs = payload.get("segments") or []

    if not raw_segs and payload.get("text"):
        dur = float(payload.get("duration") or 0.0)
        raw_segs = [{"start": 0.0, "end": dur, "text": str(payload["text"])}]

    word_idx = 0
    total_words = len(top_words)
    parsed: list[RawSegment] = []

    for si, seg in enumerate(raw_segs):
        seg_start = max(0.0, float(seg.get("start", 0.0)))
        seg_end = max(seg_start, float(seg.get("end", seg_start)))
        seg_text = re.sub(r"\s+", " ", str(seg.get("text", ""))).strip()
        if not seg_text:
            continue

        # Collect word entries falling within this segment's window without stealing from next segment
        next_seg_start = (
            float(raw_segs[si + 1].get("start", seg_end))
            if si + 1 < len(raw_segs)
            else float("inf")
        )
        cutoff = min(seg_end + 0.35, next_seg_start) if next_seg_start >= seg_end else (seg_end + 0.35)
        seg_words_raw: list[dict[str, Any]] = []
        while word_idx < total_words:
            w = top_words[word_idx]
            w_start = float(w.get("start", seg_start))
            if w_start >= cutoff:
                break
            seg_words_raw.append(w)
            word_idx += 1

        tokens = seg_text.split()
        aligned_words: list[Word] = []

        if seg_words_raw and tokens:
            wi = 0
            n_sw = len(seg_words_raw)
            for ti, tok in enumerate(tokens):
                prefix = "" if ti == 0 else " "
                t_key = _alnum_key(tok)
                matched = None
                if t_key:
                    for look in range(wi, min(wi + 4, n_sw)):
                        w_key = _alnum_key(str(seg_words_raw[look].get("word", "")))
                        if w_key == t_key or (
                            len(t_key) >= 2 and (t_key.startswith(w_key) or w_key.startswith(t_key))
                        ):
                            matched = seg_words_raw[look]
                            wi = look + 1
                            break
                if matched is None and wi < n_sw:
                    matched = seg_words_raw[wi]
                    wi += 1

                if matched is not None:
                    ws = max(0.0, float(matched.get("start", seg_start))) + time_offset
                    we = max(ws, float(matched.get("end", ws - time_offset)) + time_offset)
                    aligned_words.append(Word(start=ws, end=we, word=f"{prefix}{tok}"))
                else:
                    # Estimate remaining token evenly within segment tail
                    prev_end = aligned_words[-1].end if aligned_words else (seg_start + time_offset)
                    seg_abs_end = seg_end + time_offset
                    rem_count = max(1, len(tokens) - ti)
                    step = max(0.05, (seg_abs_end - prev_end) / rem_count)
                    aligned_words.append(
                        Word(start=prev_end, end=prev_end + step, word=f"{prefix}{tok}")
                    )

        parsed.append(
            RawSegment(
                start=seg_start + time_offset,
                end=seg_end + time_offset,
                text=seg_text,
                words=aligned_words,
            )
        )

    return lang, parsed


def parse_retry_after_seconds(resp: requests.Response) -> float | None:
    """Extract wait duration in seconds from HTTP Retry-After header or Groq error text."""
    ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
    if ra:
        try:
            return max(0.0, float(ra.strip()))
        except ValueError:
            pass

    body = ""
    try:
        data = resp.json()
        body = str(data.get("error", {}).get("message", "")) or str(data)
    except Exception:
        body = resp.text or ""

    m = _RETRY_MSG_RE.search(body)
    if m:
        hours = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0.0)
        return hours * 3600.0 + mins * 60.0 + secs
    return None


def _slice_audio_chunk(
    audio_path: Path,
    out_path: Path,
    start: float,
    end: float,
    bitrate: str = "48k",
) -> Path:
    ffmpeg = find_binary("ffmpeg")
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(out_path),
    ]
    subprocess.run(cmd, env=ffmpeg_env(), check=True)
    return out_path


def _save_checkpoint(
    path: Path,
    model: str,
    chunks: list[tuple[float, float]],
    language: str,
    completed: dict[str, list[RawSegment]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "language": language,
        "chunks": [[round(s, 2), round(e, 2)] for s, e in chunks],
        "completed": {
            idx: [asdict(seg) for seg in segs] for idx, segs in completed.items()
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_checkpoint(
    path: Path,
    model: str,
    chunks: list[tuple[float, float]],
) -> tuple[str, dict[str, list[RawSegment]]]:
    if not path.is_file():
        return "", {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "", {}

    expected_chunks = [[round(s, 2), round(e, 2)] for s, e in chunks]
    if data.get("model") != model or data.get("chunks") != expected_chunks:
        return "", {}

    completed: dict[str, list[RawSegment]] = {}
    for k, seg_list in (data.get("completed") or {}).items():
        segs: list[RawSegment] = []
        for s in seg_list:
            words = [
                Word(
                    start=float(w["start"]),
                    end=float(w["end"]),
                    word=str(w["word"]),
                    probability=float(w.get("probability", 1.0)),
                )
                for w in (s.get("words") or [])
            ]
            segs.append(
                RawSegment(
                    start=float(s["start"]),
                    end=float(s["end"]),
                    text=str(s["text"]),
                    words=words,
                )
            )
        completed[str(k)] = segs
    return str(data.get("language", "")), completed


def _upload_groq_chunk(
    session: requests.Session,
    api_key: str,
    chunk_path: Path,
    model: str,
    language: str | None,
    max_auto_wait_sec: float,
    max_retries: int = 3,
    timeout: int = 180,
    api_url: str = GROQ_TRANSCRIPTION_URL,
    stop_event=None,
) -> tuple[dict[str, Any], str]:
    """Upload one MP3 chunk to an OpenAI-compatible Whisper API with retry & 429 handling."""
    from .media import TaskCancelledError

    data: list[tuple[str, str]] = [
        ("model", model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
    ]
    if language:
        data.append(("language", language))

    last_err: Exception | None = None
    for attempt in range(max_retries):
        if stop_event is not None and stop_event.is_set():
            raise TaskCancelledError("任务已被用户停止")
        try:
            with chunk_path.open("rb") as fh:
                resp = session.post(
                    api_url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"file": (chunk_path.name, fh, "audio/mpeg")},
                    data=data,
                    timeout=timeout,
                )

            remaining_req = resp.headers.get("x-ratelimit-remaining-requests", "")
            if resp.status_code == 200:
                return resp.json(), remaining_req

            if resp.status_code == 429:
                wait_sec = parse_retry_after_seconds(resp)
                if wait_sec is not None and wait_sec > max_auto_wait_sec:
                    raise RuntimeError(
                        f"QUOTA_WAIT:{wait_sec:.0f}:"
                        f"云端 ASR 额度暂达上限，需等待约 {_fmt_mmss(wait_sec)}。"
                    )
                sleep_for = wait_sec if wait_sec is not None else min(30.0, 5.0 * (2**attempt))
                sleep_for = max(1.0, sleep_for + 1.0)
                if attempt + 1 < max_retries:
                    tqdm.write(f"[云端 ASR] 触发限流 (429)，自动等待 {sleep_for:.0f}s 后重试...")
                    if stop_event is not None:
                        if stop_event.wait(sleep_for):
                            raise TaskCancelledError("任务已被用户停止")
                    else:
                        time.sleep(sleep_for)
                    continue
                raise RuntimeError(
                    f"QUOTA_WAIT:{sleep_for:.0f}:云端 ASR 触发限流 (429)，重试已耗尽。"
                )

            if resp.status_code >= 500 and attempt + 1 < max_retries:
                sleep_for = 2.0 * (2**attempt)
                tqdm.write(f"[云端 ASR] 服务端错误 ({resp.status_code})，等待 {sleep_for:.0f}s 后重试...")
                time.sleep(sleep_for)
                continue

            raise RuntimeError(
                f"云端 ASR API 请求失败 (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        except (RuntimeError, TaskCancelledError):
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (2**attempt))
                continue
            raise RuntimeError(f"云端 ASR 网络请求失败: {last_err}") from last_err

    raise RuntimeError(f"云端 ASR API 请求失败: {last_err}")


def test_cloud_asr(
    api_key: str,
    api_url: str = GROQ_TRANSCRIPTION_URL,
    model: str = "whisper-large-v3-turbo",
    timeout: int = 20,
) -> tuple[bool, str]:
    """Send a 0.5s silent WAV to verify OpenAI-compatible cloud ASR credentials and endpoint."""
    import io
    import wave

    key = (api_key or "").strip()
    if not key:
        return False, "请先填写 API Key"
    endpoint = (api_url or GROQ_TRANSCRIPTION_URL).strip()
    if not endpoint.endswith("/audio/transcriptions"):
        base = endpoint.rstrip("/")
        if not re.search(r"/v\d+$", base):
            base = base + "/v1"
        endpoint = base + "/audio/transcriptions"

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    wav_bytes = buf.getvalue()

    t0 = time.monotonic()
    try:
        resp = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {key}"},
            files={"file": ("probe.wav", wav_bytes, "audio/wav")},
            data=[("model", model)],
            timeout=timeout,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code == 200:
            return True, f"连接成功 ({elapsed_ms} ms，模型: {model})"
        return False, f"HTTP {resp.status_code}: {resp.text[:240]}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:240]}"


def transcribe_audio_groq(
    video_path: Path,
    total_duration: float,
    model_size: str = "large-v3-turbo",
    language: str | None = None,
    chunk_seconds: int = 600,
    bitrate: str = "48k",
    checkpoint_path: Path | None = None,
    max_auto_wait_sec: float = 90.0,
    api_key: str | None = None,
    api_url: str = GROQ_TRANSCRIPTION_URL,
    custom_model: str | None = None,
    progress_cb=None,
    stop_event=None,
) -> tuple[str, list[RawSegment]]:
    """Transcribe video audio via Groq or any OpenAI-compatible Whisper API."""
    from .media import TaskCancelledError

    resolved_key = (api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError(
            "未检测到云端 ASR API Key。请在网页侧栏填写或于 .env 文件中设置 GROQ_API_KEY=..."
        )

    endpoint = (api_url or GROQ_TRANSCRIPTION_URL).strip()
    if not endpoint.endswith("/audio/transcriptions"):
        base = endpoint.rstrip("/")
        if not re.search(r"/v\d+$", base):
            base = base + "/v1"
        endpoint = base + "/audio/transcriptions"

    groq_model = (custom_model or "").strip() or resolve_groq_model(model_size)
    session = requests.Session()

    with tempfile.TemporaryDirectory(prefix="auto_sub_groq_") as tmp_dir:
        tmp = Path(tmp_dir)
        full_mp3 = tmp / "full_audio.mp3"
        extract_audio_mp3(video_path, full_mp3, bitrate=bitrate)

        if total_duration > chunk_seconds:
            silences = detect_silences(full_mp3)
        else:
            silences = []
        chunks = choose_split_points(total_duration, chunk_seconds, silences)

        detected_lang = ""
        completed: dict[str, list[RawSegment]] = {}
        if checkpoint_path is not None:
            detected_lang, completed = _load_checkpoint(checkpoint_path, groq_model, chunks)
            if completed:
                tqdm.write(
                    f"[2/5] 命中云端 ASR 断点缓存: 已完成 {len(completed)}/{len(chunks)} 片，继续上传剩余片段"
                )

        if len(chunks) > 1:
            tqdm.write(
                f"[2/5] 长音频已按静音点自动切分为 {len(chunks)} 片 "
                f"(模型={groq_model}, 每片约 {chunk_seconds // 60} 分钟)"
            )

        with tqdm(
            total=round(total_duration, 1),
            unit="s",
            desc="[2/5] 云端转录",
            dynamic_ncols=True,
        ) as pbar:
            done_sec = 0.0
            for idx, (start, end) in enumerate(chunks):
                if stop_event is not None and stop_event.is_set():
                    raise TaskCancelledError("任务已被用户停止")
                key = str(idx)
                seg_dur = max(0.0, end - start)
                if key in completed:
                    done_sec += seg_dur
                    pbar.update(round(seg_dur, 1))
                    status = f"片 {idx + 1}/{len(chunks)} 缓存 | {_fmt_mmss(done_sec)}/{_fmt_mmss(total_duration)}"
                    pbar.set_postfix_str(status)
                    if progress_cb is not None:
                        progress_cb(done_sec, total_duration, status)
                    continue

                if len(chunks) == 1 and full_mp3.stat().st_size <= MAX_UPLOAD_BYTES:
                    chunk_file = full_mp3
                else:
                    chunk_file = tmp / f"chunk_{idx:03d}.mp3"
                    _slice_audio_chunk(full_mp3, chunk_file, start, end, bitrate=bitrate)

                size_mb = chunk_file.stat().st_size / (1024 * 1024)
                if chunk_file.stat().st_size > MAX_UPLOAD_BYTES:
                    raise RuntimeError(
                        f"音频切片过大 ({size_mb:.1f} MB > 24 MB)，请调小切片时长。"
                    )

                t_chunk = time.time()
                try:
                    payload, rem_req = _upload_groq_chunk(
                        session=session,
                        api_key=resolved_key,
                        chunk_path=chunk_file,
                        model=groq_model,
                        language=language,
                        max_auto_wait_sec=max_auto_wait_sec,
                        api_url=endpoint,
                        stop_event=stop_event,
                    )
                except RuntimeError as exc:
                    if checkpoint_path is not None and completed:
                        _save_checkpoint(checkpoint_path, groq_model, chunks, detected_lang, completed)
                    msg = str(exc)
                    if msg.startswith("QUOTA_WAIT:"):
                        detail = msg.split(":", 2)[2]
                        raise RuntimeError(
                            f"{detail} 已自动保存 {len(completed)}/{len(chunks)} 片断点进度至 "
                            f"{checkpoint_path}；稍后重试即可自动断点续传。"
                        ) from exc
                    raise

                elapsed = max(0.01, time.time() - t_chunk)
                chunk_lang, chunk_segs = parse_groq_verbose_json(payload, time_offset=start)
                if not detected_lang:
                    detected_lang = chunk_lang
                completed[key] = chunk_segs
                if checkpoint_path is not None:
                    _save_checkpoint(checkpoint_path, groq_model, chunks, detected_lang, completed)

                done_sec += seg_dur
                speed = seg_dur / elapsed
                extra = f" | 剩余请求={rem_req}" if rem_req else ""
                status = f"片 {idx + 1}/{len(chunks)} {speed:.1f}x | {size_mb:.1f}MB{extra}"
                pbar.update(round(seg_dur, 1))
                pbar.set_postfix_str(status)
                if progress_cb is not None:
                    progress_cb(done_sec, total_duration, status)

        # Merge chunks cleanly in chronological order
        all_segments: list[RawSegment] = []
        for idx in range(len(chunks)):
            all_segments.extend(completed.get(str(idx), []))

        if checkpoint_path is not None and checkpoint_path.is_file():
            checkpoint_path.unlink(missing_ok=True)

    return detected_lang or (language or "en"), all_segments
