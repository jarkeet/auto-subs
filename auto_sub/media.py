"""FFmpeg/FFprobe media inspection, audio extraction, and subtitle burning."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tqdm import tqdm

from .env import ffmpeg_env, find_binary

MP4_COMPATIBLE_AUDIO_CODECS = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}

ProgressCallback = Callable[[float, float | None, str], None]


class TaskCancelledError(RuntimeError):
    """Raised when a running media task is cancelled by the user."""


def detect_best_h264_encoder() -> str:
    """Probe available H.264 encoders and pick the fastest hardware encoder when present."""
    try:
        ffmpeg = find_binary("ffmpeg")
        proc = subprocess.run(
            [str(ffmpeg), "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = proc.stdout or ""
    except (OSError, subprocess.SubprocessError, FileNotFoundError):
        return "libx264"

    if sys.platform == "darwin" and "h264_videotoolbox" in out:
        return "h264_videotoolbox"
    if "h264_nvenc" in out:
        return "h264_nvenc"
    return "libx264"


def _resolve_h264_codec_args(encoder: str, crf: int, preset: str) -> tuple[str, list[str]]:
    chosen = detect_best_h264_encoder() if encoder == "auto" else encoder
    if chosen == "h264_videotoolbox":
        # Map CRF (18..28) roughly to VideoToolbox quality (75..45)
        vt_q = max(35, min(85, int(round(100 - crf * 1.75))))
        return chosen, ["-c:v", "h264_videotoolbox", "-q:v", str(vt_q)]
    if chosen == "h264_nvenc":
        return chosen, ["-c:v", "h264_nvenc", "-cq", str(crf)]
    return "libx264", ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float
    video_codec: str
    audio_codec: str


@dataclass
class CoverConfig:
    style: str = "none"  # "none" | "frosted" | "solid"
    top: float = 0.70
    bottom: float = 1.0
    blur: int = 45
    opacity: float = 0.72


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_video(video_path: Path) -> VideoInfo:
    """Inspect video metadata using ffprobe."""
    ffprobe = find_binary("ffprobe")
    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    video_stream = None
    audio_stream = None
    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_stream is None:
            video_stream = stream
        elif codec_type == "audio" and audio_stream is None:
            audio_stream = stream

    if video_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    duration = float(
        video_stream.get("duration") or data.get("format", {}).get("duration") or 0.0
    )
    fps = _parse_fps(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
    )
    return VideoInfo(
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        duration=duration,
        fps=fps,
        video_codec=str(video_stream.get("codec_name", "")),
        audio_codec=str(audio_stream.get("codec_name", "")) if audio_stream else "",
    )


def extract_audio(video_path: Path, wav_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV audio suitable for local Whisper."""
    ffmpeg = find_binary("ffmpeg")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return wav_path


def extract_audio_mp3(video_path: Path, mp3_path: Path, bitrate: str = "48k") -> Path:
    """Extract compact 16kHz mono MP3 audio suitable for cloud Whisper APIs."""
    ffmpeg = find_binary("ffmpeg")
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True)
    return mp3_path


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a file path for use inside an FFmpeg filtergraph option value."""
    s = str(path.resolve())
    for ch in ("\\", ":", "'", "[", "]", ",", ";"):
        s = s.replace(ch, f"\\{ch}")
    return s


def build_burn_filter(
    video_info: VideoInfo,
    escaped_ass_path: str,
    cover: CoverConfig | None = None,
) -> tuple[str, str]:
    """Build FFmpeg filter flag and expression for subtitle burning and optional masking."""
    if cover is None or cover.style == "none":
        return ("-vf", f"ass={escaped_ass_path}")

    top = max(0.0, min(0.98, cover.top))
    bottom = max(top + 0.02, min(1.0, cover.bottom))
    y0 = max(0, min(video_info.height - 4, int(round(video_info.height * top)) & ~1))
    y1 = max(y0 + 4, min(video_info.height, int(round(video_info.height * bottom))))
    band_h = y1 - y0

    if cover.style == "solid":
        return (
            "-vf",
            (
                f"drawbox=x=0:y={y0}:w={video_info.width}:h={band_h}:color=black@1.00:t=fill,"
                f"ass={escaped_ass_path}"
            ),
        )

    if cover.style == "frosted":
        opacity = max(0.0, min(1.0, cover.opacity))
        luma_r = max(1, min(cover.blur, max(1, band_h // 2 - 1), max(1, video_info.width // 2 - 1)))
        chroma_r = max(
            1,
            min(
                max(1, cover.blur // 2),
                max(1, band_h // 4 - 1),
                max(1, video_info.width // 4 - 1),
            ),
        )
        fc = (
            f"[0:v]split=2[base][strip];"
            f"[strip]crop={video_info.width}:{band_h}:0:{y0},"
            f"boxblur={luma_r}:2:{chroma_r}:2[blurred];"
            f"[base][blurred]overlay=0:{y0},"
            f"drawbox=x=0:y={y0}:w={video_info.width}:h={band_h}:color=black@{opacity:.2f}:t=fill,"
            f"drawbox=x=0:y={y0}:w={video_info.width}:h=2:color=white@0.15:t=fill,"
            f"ass={escaped_ass_path}[vout]"
        )
        return ("-filter_complex", fc)

    raise ValueError(f"Unsupported cover style: {cover.style}")


def burn_subtitles(
    video_path: Path,
    ass_path: Path,
    output_path: Path,
    crf: int = 20,
    preset: str = "medium",
    video_info: VideoInfo | None = None,
    cover: CoverConfig | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    encoder: str = "auto",
    progress_cb: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> Path:
    """Hard-burn an ASS subtitle file into the video (or trimmed clip) with atomic output."""
    ffmpeg = find_binary("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if video_info is None:
        video_info = probe_video(video_path)

    trimming = (start_sec is not None and start_sec > 0) or (end_sec is not None)
    eff_start = max(0.0, start_sec or 0.0)
    seek_args = ["-ss", f"{eff_start:.3f}"] if (start_sec is not None and start_sec > 0) else []
    dur_args: list[str] = []
    expected_dur = video_info.duration
    if end_sec is not None:
        clip_dur = max(0.1, end_sec - eff_start)
        dur_args = ["-t", f"{clip_dur:.3f}"]
        expected_dur = clip_dur
    elif eff_start > 0 and video_info.duration > eff_start:
        expected_dur = video_info.duration - eff_start

    if not video_info.audio_codec:
        audio_args = ["-an"]
    elif trimming or video_info.audio_codec not in MP4_COMPATIBLE_AUDIO_CODECS:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]
    else:
        audio_args = ["-c:a", "copy"]

    chosen_enc, codec_args = _resolve_h264_codec_args(encoder, crf=crf, preset=preset)
    attempts: list[tuple[str, list[str]]] = [(chosen_enc, codec_args)]
    if chosen_enc != "libx264":
        attempts.append(("libx264", ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]))

    tmp_output = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    total_sec = round(expected_dur, 1) if expected_dur > 0 else None

    # Copy ASS to a clean ASCII temporary filename so spaces/CJK/colons in user paths
    # can never break FFmpeg's filtergraph parser.
    with tempfile.TemporaryDirectory(prefix="auto_sub_") as tmp_dir:
        tmp_ass = Path(tmp_dir) / "subtitles.ass"
        shutil.copy2(ass_path, tmp_ass)
        escaped = escape_ffmpeg_filter_path(tmp_ass)
        filter_flag, filter_expr = build_burn_filter(video_info, escaped, cover=cover)
        map_args = (
            ["-map", "[vout]", *(["-map", "0:a?"] if video_info.audio_codec else [])]
            if filter_flag == "-filter_complex"
            else []
        )

        last_err: Exception | None = None
        for idx, (enc_name, enc_args) in enumerate(attempts):
            if stop_event is not None and stop_event.is_set():
                raise TaskCancelledError("任务已被用户停止")
            cmd = [
                str(ffmpeg),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-progress",
                "pipe:1",
                "-nostats",
                *seek_args,
                "-i",
                str(video_path),
                *dur_args,
                filter_flag,
                filter_expr,
                *map_args,
                *enc_args,
                "-pix_fmt",
                "yuv420p",
                *audio_args,
                "-movflags",
                "+faststart",
                str(tmp_output),
            ]
            try:
                _run_ffmpeg_with_progress(
                    cmd,
                    total_sec=total_sec,
                    desc=f"[5/5] 视频压制 ({enc_name})",
                    err_label=f"FFmpeg 字幕压制失败 ({enc_name})",
                    progress_cb=progress_cb,
                    stop_event=stop_event,
                )
                os.replace(tmp_output, output_path)
                return output_path
            except TaskCancelledError:
                tmp_output.unlink(missing_ok=True)
                raise
            except RuntimeError as exc:
                tmp_output.unlink(missing_ok=True)
                last_err = exc
                if idx + 1 < len(attempts):
                    tqdm.write(f"[烧录] 编码器 {enc_name} 失败，自动回退 libx264 重试...")
                    continue
                raise

        if last_err is not None:
            raise last_err

    return output_path


def build_soft_sub_cmd(
    ffmpeg: Path,
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    lang: str = "zho",
    title: str = "中英双语",
    video_info: VideoInfo | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> list[str]:
    """Build FFmpeg command for muxing soft subtitles with exact frame sync when trimmed."""
    trimming = (start_sec is not None and start_sec > 0) or (end_sec is not None)
    eff_start = max(0.0, start_sec or 0.0)
    seek_args = ["-ss", f"{eff_start:.3f}"] if (start_sec is not None and start_sec > 0) else []
    dur_args: list[str] = []
    if end_sec is not None:
        clip_dur = max(0.1, end_sec - eff_start)
        dur_args = ["-t", f"{clip_dur:.3f}"]

    ts_args = ["-avoid_negative_ts", "make_zero"] if (start_sec is not None and start_sec > 0) else []
    height_args = (
        ["-height", str(video_info.height)]
        if (video_info is not None and video_info.height > 0)
        else []
    )
    has_audio = video_info is None or bool(video_info.audio_codec)
    audio_map = ["-map", "0:a?"] if has_audio else []

    if trimming:
        # Frame-accurate re-encode so soft-sub MP4 matches exact trim start/duration
        # and stays 0.000s synced with external .srt files uploaded to X/YouTube.
        codec_args = [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            *(["-c:a", "aac", "-b:a", "192k"] if has_audio else []),
            "-c:s",
            "mov_text",
        ]
        progress_args = ["-progress", "pipe:1", "-nostats"]
    else:
        codec_args = ["-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text"]
        progress_args = []

    return [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *progress_args,
        *seek_args,
        "-i",
        str(video_path),
        "-i",
        str(subtitle_path),
        *dur_args,
        "-map",
        "0:v",
        *audio_map,
        "-map",
        "1:0",
        *codec_args,
        *height_args,
        *ts_args,
        "-disposition:s:0",
        "default",
        "-metadata:s:s:0",
        f"language={lang}",
        "-metadata:s:s:0",
        f"title={title}",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def _run_ffmpeg_with_progress(
    cmd: list[str],
    total_sec: float | None,
    desc: str,
    err_label: str,
    progress_cb: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        env=ffmpeg_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    last_sec = 0.0
    cur_speed = ""
    try:
        with tqdm(
            total=total_sec,
            unit="s",
            desc=desc,
            dynamic_ncols=True,
        ) as pbar:
            assert proc.stdout is not None
            for line in proc.stdout:
                if stop_event is not None and stop_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise TaskCancelledError("任务已被用户停止")

                line = line.strip()
                if line.startswith("out_time_us="):
                    val = line.split("=", 1)[1]
                    if val.isdigit():
                        sec = int(val) / 1_000_000.0
                        if total_sec is not None:
                            sec = min(sec, total_sec)
                        delta = sec - last_sec
                        if delta > 0:
                            pbar.update(round(delta, 2))
                            last_sec = sec
                        if progress_cb is not None:
                            progress_cb(sec, total_sec, cur_speed)
                elif line.startswith("speed="):
                    raw_speed = line.split("=", 1)[1].strip()
                    if raw_speed and raw_speed != "N/A":
                        cur_speed = raw_speed
                        pbar.set_postfix_str(f"速度 {cur_speed}")
                        if progress_cb is not None:
                            progress_cb(last_sec, total_sec, cur_speed)
            if total_sec is not None and last_sec < total_sec:
                pbar.update(round(total_sec - last_sec, 2))
                if progress_cb is not None:
                    progress_cb(total_sec, total_sec, cur_speed)
    except TaskCancelledError:
        raise
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise

    stderr_text = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{err_label} (exit={rc}): {stderr_text.strip()[:500]}")


def embed_soft_subtitles(
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    lang: str = "zho",
    title: str = "中英双语",
    video_info: VideoInfo | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    progress_cb: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> Path:
    """Mux an ASS/SRT subtitle file into an MP4 (or frame-accurately trimmed clip)."""
    ffmpeg = find_binary("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if video_info is None:
        video_info = probe_video(video_path)

    trimming = (start_sec is not None and start_sec > 0) or (end_sec is not None)
    eff_start = max(0.0, start_sec or 0.0)
    expected_dur = video_info.duration
    if end_sec is not None:
        expected_dur = max(0.1, end_sec - eff_start)
    elif eff_start > 0 and video_info.duration > eff_start:
        expected_dur = video_info.duration - eff_start

    tmp_output = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    cmd = build_soft_sub_cmd(
        ffmpeg=ffmpeg,
        video_path=video_path,
        subtitle_path=subtitle_path,
        output_path=tmp_output,
        lang=lang,
        title=title,
        video_info=video_info,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    try:
        if trimming:
            total_sec = round(expected_dur, 1) if expected_dur > 0 else None
            _run_ffmpeg_with_progress(
                cmd,
                total_sec,
                desc="[5/5] 软字幕裁剪",
                err_label="FFmpeg 软字幕裁剪失败",
                progress_cb=progress_cb,
                stop_event=stop_event,
            )
        else:
            if stop_event is not None and stop_event.is_set():
                raise TaskCancelledError("任务已被用户停止")
            subprocess.run(cmd, env=ffmpeg_env(), check=True)
            if progress_cb is not None:
                progress_cb(expected_dur or 1.0, expected_dur or 1.0, "stream copy")
        os.replace(tmp_output, output_path)
    except BaseException:
        tmp_output.unlink(missing_ok=True)
        raise
    return output_path
