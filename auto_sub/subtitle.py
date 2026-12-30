"""SRT, VTT, and styled ASS subtitle readers/writers."""

from __future__ import annotations

import re
from pathlib import Path

from .media import VideoInfo
from .transcribe import SubtitleCue, _is_cjk_heavy

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def parse_srt_time(ts: str) -> float:
    """Parse an SRT/VTT timestamp (`HH:MM:SS,mmm` or `HH:MM:SS.mmm`) to seconds."""
    m = re.match(r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*$", ts)
    if not m:
        raise ValueError(f"无法解析时间轴: {ts!r}")
    h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4).ljust(3, "0")[:3]
    return h * 3600.0 + mi * 60.0 + s + int(ms) / 1000.0


def _decode_subtitle_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_srt(
    source: Path | bytes | str,
    split_bilingual: bool = False,
) -> list[SubtitleCue]:
    """Read and validate an SRT file/string/bytes into SubtitleCue objects."""
    if isinstance(source, Path):
        text = _decode_subtitle_bytes(source.read_bytes())
    elif isinstance(source, (bytes, bytearray)):
        text = _decode_subtitle_bytes(bytes(source))
    else:
        text = source.lstrip("\ufeff")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("SRT 字幕文件为空")

    blocks = re.split(r"\n{2,}", normalized)
    cues: list[SubtitleCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        time_idx = -1
        for i, ln in enumerate(lines):
            if _SRT_TIME_RE.match(ln):
                time_idx = i
                break
        if time_idx == -1:
            continue
        time_line = lines[time_idx]
        m = _SRT_TIME_RE.match(time_line)
        assert m is not None
        ms1 = m.group(4).ljust(3, "0")[:3]
        ms2 = m.group(8).ljust(3, "0")[:3]
        start = int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + int(m.group(3)) + int(ms1) / 1000.0
        end = int(m.group(5)) * 3600.0 + int(m.group(6)) * 60.0 + int(m.group(7)) + int(ms2) / 1000.0
        if end < start:
            end = start
        body_lines = lines[time_idx + 1 :]
        if not body_lines:
            continue
        if split_bilingual and len(body_lines) >= 2:
            src_text = body_lines[0]
            tgt_text = " ".join(body_lines[1:])
        else:
            src_text = " ".join(body_lines)
            tgt_text = ""
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start=start,
                end=end,
                source_text=src_text,
                translated_text=tgt_text,
            )
        )

    if not cues:
        raise ValueError("未在文件中解析出有效的 SRT 字幕条目（请检查时间戳格式 HH:MM:SS,mmm --> HH:MM:SS,mmm）")
    return cues


def format_vtt_time(seconds: float) -> str:
    """Format seconds as WebVTT timestamp `HH:MM:SS.mmm`."""
    return format_srt_time(seconds).replace(",", ".")


def srt_to_vtt(srt_path: Path, vtt_path: Path) -> Path:
    """Convert an SRT file to WebVTT for browser preview."""
    cues = read_srt(srt_path, split_bilingual=True)
    vtt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT", ""]
    for cue in cues:
        lines.append(f"{format_vtt_time(cue.start)} --> {format_vtt_time(cue.end)}")
        lines.append(cue.source_text)
        if cue.translated_text:
            lines.append(cue.translated_text)
        lines.append("")
    vtt_path.write_text("\n".join(lines), encoding="utf-8")
    return vtt_path


def _parse_ass_time(ts: str) -> float:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})\.(\d{1,3})\s*$", ts)
    if not m:
        raise ValueError(f"无法解析 ASS 时间轴: {ts!r}")
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    frac = m.group(4)
    if len(frac) == 2:
        sec_frac = int(frac) / 100.0
    elif len(frac) == 1:
        sec_frac = int(frac) / 10.0
    else:
        sec_frac = int(frac[:3]) / 1000.0
    return h * 3600.0 + mi * 60.0 + s + sec_frac


def ass_to_vtt(ass_path: Path, vtt_path: Path) -> Path:
    """Convert an ASS subtitle file to WebVTT for browser preview."""
    text = _decode_subtitle_bytes(ass_path.read_bytes())
    vtt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT", ""]
    cue_count = 0
    for raw_line in text.splitlines():
        if not raw_line.startswith("Dialogue:"):
            continue
        payload = raw_line[len("Dialogue:") :].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        try:
            start = _parse_ass_time(parts[1])
            end = _parse_ass_time(parts[2])
        except ValueError:
            continue
        body = parts[9]
        body = body.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
        body = re.sub(r"\{[^}]*\}", "", body).strip()
        if not body:
            continue
        lines.append(f"{format_vtt_time(start)} --> {format_vtt_time(end)}")
        lines.append(body)
        lines.append("")
        cue_count += 1
    if cue_count == 0:
        raise ValueError("未在 ASS 文件中解析出有效字幕条目")
    vtt_path.write_text("\n".join(lines), encoding="utf-8")
    return vtt_path


def subtitle_to_vtt(sub_path: Path, vtt_path: Path) -> Path:
    """Convert an SRT or ASS file to WebVTT for browser preview."""
    suffix = sub_path.suffix.lower()
    if suffix == ".srt":
        return srt_to_vtt(sub_path, vtt_path)
    if suffix == ".ass":
        return ass_to_vtt(sub_path, vtt_path)
    raise ValueError(f"不支持预览的字幕格式: {suffix}（仅支持 .srt / .ass）")


def format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp `HH:MM:SS,mmm`."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_srt_time_range(start: float, end: float) -> str:
    """Format a cue range as `HH:MM:SS,mmm --> HH:MM:SS,mmm`."""
    return f"{format_srt_time(start)} --> {format_srt_time(end)}"


def parse_srt_time_range(value: str) -> tuple[float, float]:
    """Parse `HH:MM:SS,mmm --> HH:MM:SS,mmm` into `(start_sec, end_sec)`."""
    raw = str(value or "").strip()
    if "-->" not in raw:
        raise ValueError(f"时间轴缺少 '-->': {raw!r}（正确格式：00:00:12,560 --> 00:00:15,840）")
    left, right = raw.split("-->", 1)
    start = parse_srt_time(left.strip())
    end = parse_srt_time(right.strip())
    if end < start:
        raise ValueError(f"结束时间不能早于开始时间: {raw!r}")
    return start, end


def format_bilingual_cell(cue: SubtitleCue, order: str = "zh-en", src_is_zh: bool = False) -> str:
    """Format a cue as two stacked lines matching the configured subtitle order."""
    zh, en = _cue_pair(cue, src_is_zh=src_is_zh)
    top, bottom = (en, zh) if order == "en-zh" else (zh, en)
    if top and bottom:
        return f"{top}\n{bottom}"
    return top or bottom


def parse_bilingual_cell(value: str, order: str = "zh-en", src_is_zh: bool = False) -> tuple[str, str]:
    """Parse a two-line stacked subtitle cell back into `(source_text, translated_text)`."""
    raw = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
    if not lines:
        return "", ""
    if len(lines) == 1:
        top, bottom = lines[0], ""
    else:
        top, bottom = lines[0], " ".join(lines[1:])

    if order == "en-zh":
        en, zh = top, bottom
    else:
        zh, en = top, bottom

    if src_is_zh:
        return zh, en
    return en, zh


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp `H:MM:SS.cc`."""
    total_cs = max(0, int(round(seconds * 100)))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def escape_ass_text(text: str) -> str:
    """Escape characters that carry special meaning in ASS dialogue text."""
    # Replace backslashes and braces so user text cannot inject override tags
    s = text.replace("\\", "＼")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("\r\n", "\\N").replace("\n", "\\N").replace("\r", "\\N")
    return s.strip()


def _cue_pair(cue: SubtitleCue, src_is_zh: bool) -> tuple[str, str]:
    """Return `(zh_text, en_text)` regardless of which language was the source."""
    if src_is_zh:
        return cue.source_text.strip(), cue.translated_text.strip()
    return cue.translated_text.strip(), cue.source_text.strip()


def write_srt(
    cues: list[SubtitleCue],
    path: Path,
    mode: str = "bilingual",
    order: str = "zh-en",
    src_is_zh: bool = False,
) -> Path:
    """Write UTF-8 SRT file in `bilingual`, `zh`, or `en` mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []

    for i, cue in enumerate(cues, start=1):
        zh, en = _cue_pair(cue, src_is_zh=src_is_zh)
        if mode == "zh":
            body = zh
        elif mode == "en":
            body = en
        elif mode == "bilingual":
            body = f"{en}\n{zh}" if order == "en-zh" else f"{zh}\n{en}"
        else:
            raise ValueError(f"Unsupported SRT mode: {mode}")

        blocks.append(
            f"{i}\n{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}\n{body}\n"
        )

    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def write_bilingual_ass(
    cues: list[SubtitleCue],
    path: Path,
    video_info: VideoInfo,
    order: str = "zh-en",
    src_is_zh: bool = False,
    font_zh: str = "PingFang SC",
    font_en: str = "Helvetica Neue",
    font_size_zh: int = 64,
    font_size_en: int = 45,
    margin_v: int = 156,
    margin_h: int = 80,
) -> Path:
    """Write styled bilingual ASS file using a single Dialogue line per cue."""
    path.parent.mkdir(parents=True, exist_ok=True)

    play_res_y = 1080
    aspect = (video_info.width / video_info.height) if video_info.height > 0 else (16 / 9)
    play_res_x = max(640, int(round(play_res_y * aspect)))

    base_style = "En" if order == "en-zh" else "Zh"

    header = f"""[Script Info]
Title: Bilingual Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {play_res_x}
PlayResY: {play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Zh,{font_zh},{font_size_zh},&H00FFFFFF,&H000000FF,&H00121212,&H96000000,-1,0,0,0,100,100,0,0,1,3.2,1.6,2,{margin_h},{margin_h},{margin_v},1
Style: En,{font_en},{font_size_en},&H00DCEEFF,&H000000FF,&H00121212,&H96000000,0,0,0,0,100,100,0,0,1,2.6,1.3,2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]
    for cue in cues:
        zh_raw, en_raw = _cue_pair(cue, src_is_zh=src_is_zh)
        zh = escape_ass_text(zh_raw)
        en = escape_ass_text(en_raw)
        start_s = format_ass_time(cue.start)
        end_s = format_ass_time(cue.end)

        if order == "en-zh":
            text = f"{en}\\N{{\\rZh}}{zh}"
        else:
            text = f"{zh}\\N{{\\rEn}}{en}"

        lines.append(f"Dialogue: 0,{start_s},{end_s},{base_style},,0,0,0,,{text}\n")

    path.write_text("".join(lines), encoding="utf-8")
    return path


def write_single_ass(
    cues: list[SubtitleCue],
    path: Path,
    video_info: VideoInfo,
    font_name: str = "PingFang SC",
    font_size: int = 60,
    margin_v: int = 156,
    margin_h: int = 80,
) -> Path:
    """Write a styled single-track ASS file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    play_res_y = 1080
    aspect = (video_info.width / video_info.height) if video_info.height > 0 else (16 / 9)
    play_res_x = max(640, int(round(play_res_y * aspect)))

    header = f"""[Script Info]
Title: Single Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {play_res_x}
PlayResY: {play_res_y}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00121212,&H96000000,-1,0,0,0,100,100,0,0,1,3.2,1.6,2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for cue in cues:
        raw = cue.source_text.strip() or cue.translated_text.strip()
        if not raw:
            continue
        text = escape_ass_text(raw)
        lines.append(
            f"Dialogue: 0,{format_ass_time(cue.start)},{format_ass_time(cue.end)},Main,,0,0,0,,{text}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def prepare_burn_ass(
    subtitle_path: Path,
    target_ass_path: Path,
    video_info: VideoInfo,
    order: str = "zh-en",
    font_zh: str = "PingFang SC",
    font_en: str = "Helvetica Neue",
    font_size_zh: int = 64,
    font_size_en: int = 45,
    margin_v: int = 156,
    margin_h: int = 80,
) -> Path:
    """Return an ASS path ready for FFmpeg burning; pass .ass through, style .srt."""
    if subtitle_path.suffix.lower() == ".ass":
        return subtitle_path
    if subtitle_path.suffix.lower() != ".srt":
        raise ValueError(f"不支持的字幕格式: {subtitle_path.suffix}（仅支持 .srt / .ass）")

    cues = read_srt(subtitle_path, split_bilingual=True)
    bilingual_count = sum(1 for c in cues if c.source_text.strip() and c.translated_text.strip())
    is_bilingual = bilingual_count * 2 >= len(cues)

    if is_bilingual:
        sample_first = " ".join(c.source_text for c in cues[:20])
        first_is_cjk = _is_cjk_heavy(sample_first)
        detected_order = "zh-en" if first_is_cjk else "en-zh"
        return write_bilingual_ass(
            cues,
            target_ass_path,
            video_info=video_info,
            order=detected_order,
            src_is_zh=first_is_cjk,
            font_zh=font_zh,
            font_en=font_en,
            font_size_zh=font_size_zh,
            font_size_en=font_size_en,
            margin_v=margin_v,
            margin_h=margin_h,
        )

    sample = " ".join(c.source_text for c in cues[:20])
    if _is_cjk_heavy(sample):
        return write_single_ass(
            cues,
            target_ass_path,
            video_info=video_info,
            font_name=font_zh,
            font_size=font_size_zh,
            margin_v=margin_v,
            margin_h=margin_h,
        )
    return write_single_ass(
        cues,
        target_ass_path,
        video_info=video_info,
        font_name=font_en,
        font_size=max(font_size_en, 50),
        margin_v=margin_v,
        margin_h=margin_h,
    )
