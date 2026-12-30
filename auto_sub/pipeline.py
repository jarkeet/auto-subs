"""Decoupled service layer: Stage 1 (Transcribe), Stage 2 (Translate), Stage 3 (Burn)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .groq_asr import GROQ_TRANSCRIPTION_URL, resolve_groq_model, transcribe_audio_groq
from .media import (
    CoverConfig,
    TaskCancelledError,
    VideoInfo,
    burn_subtitles,
    embed_soft_subtitles,
    extract_audio,
    probe_video,
)
from .subtitle import prepare_burn_ass, write_bilingual_ass, write_srt
from .transcribe import (
    SubtitleCue,
    format_timestamp_tag,
    parse_timestamp,
    sanitize_cues,
    segment_cues,
    slice_cues,
    smooth_short_cues,
    split_long_cues,
    transcribe_audio,
)
from .translate import translate_cues


@dataclass
class ClipRange:
    start_sec: float | None = None
    end_sec: float | None = None

    def resolve(self, total_duration: float) -> tuple[bool, float, float]:
        clipping = self.start_sec is not None or self.end_sec is not None
        eff_start = self.start_sec or 0.0
        eff_end = min(self.end_sec, total_duration) if self.end_sec is not None else total_duration
        if clipping and not (0.0 <= eff_start < eff_end):
            raise ValueError(f"无效的裁剪时间区间: start={eff_start:.2f}s, end={eff_end:.2f}s")
        return clipping, eff_start, eff_end


def parse_clip_range(start_text: str | None, end_text: str | None) -> ClipRange | None:
    s = (start_text or "").strip()
    e = (end_text or "").strip()
    if not s and not e:
        return None
    return ClipRange(
        start_sec=parse_timestamp(s) if s else None,
        end_sec=parse_timestamp(e) if e else None,
    )


@dataclass
class ASRConfig:
    runtime: str = "local"  # "local" | "cloud"
    local_model: str = "small"
    beam_size: int = 5
    cpu_threads: int = 4
    src_lang: str | None = None  # None = auto
    max_chars: int = 52
    keep_fillers: bool = False
    # Cloud ASR settings (Groq / OpenAI Whisper compatible)
    cloud_provider: str = "groq"
    cloud_api_url: str = GROQ_TRANSCRIPTION_URL
    cloud_api_key: str = ""
    cloud_model: str = "whisper-large-v3-turbo"
    cloud_chunk_sec: int = 600
    no_cache: bool = False


@dataclass
class TranslateConfig:
    backend: str = "google"  # "google" | "llm" | "groq"
    tgt_lang: str = "auto"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-flash"
    disable_thinking: bool = True
    support_json_mode: bool = False
    fallback_to_google: bool = True
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    proxy_url: str = ""
    order: str = "zh-en"
    font_zh: str = "PingFang SC"
    font_en: str = "Helvetica Neue"
    font_size_zh: int = 64
    font_size_en: int = 45
    margin_v: int = 156
    margin_h: int = 80
    max_chars: int = 52
    keep_fillers: bool = False
    no_cache: bool = False


@dataclass
class BurnConfig:
    mode: str = "hard"  # "hard" | "soft" | "both"
    encoder: str = "auto"  # "auto" | "h264_videotoolbox" | "libx264"
    crf: int = 20
    preset: str = "medium"
    order: str = "zh-en"
    font_zh: str = "PingFang SC"
    font_en: str = "Helvetica Neue"
    font_size_zh: int = 64
    font_size_en: int = 45
    margin_v: int = 156
    margin_h: int = 80
    cover: CoverConfig = field(default_factory=CoverConfig)


@dataclass
class RunContext:
    stage_cb: Callable[[str, str, float, str], None] | None = None
    progress_cb: Callable[[float, float | None, str], None] | None = None
    log_cb: Callable[[str], None] | None = None
    stop_event: threading.Event | None = None

    def set_stage(self, stage: str, label: str, total: float = 0.0, unit: str = "") -> None:
        if self.stage_cb is not None:
            self.stage_cb(stage, label, total, unit)

    def log(self, message: str) -> None:
        if self.log_cb is not None:
            self.log_cb(message)

    def check_cancel(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise TaskCancelledError("任务已被用户停止")


@dataclass
class TranscribeResult:
    video_info: VideoInfo
    out_stem: str
    run_output_dir: Path
    cache_dir: Path
    src_lang: str
    cues: list[SubtitleCue]
    src_srt_path: Path
    duration_sec: float
    from_cache: bool = False


@dataclass
class TranslateResult:
    src_lang: str
    tgt_lang: str
    cues: list[SubtitleCue]
    bilingual_srt: Path
    zh_srt: Path
    en_srt: Path
    bilingual_ass: Path
    duration_sec: float
    from_cache: bool = False


@dataclass
class BurnResult:
    hard_video: Path | None
    soft_video: Path | None
    used_ass: Path
    duration_sec: float
    source_subtitle: Path | None = None


def save_cues_json(path: Path, lang: str, cues: list[SubtitleCue], extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "language": lang,
        **(extra or {}),
        "cues": [c.to_dict() for c in cues],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cues_json(path: Path) -> tuple[dict, list[SubtitleCue]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cues = [SubtitleCue.from_dict(item) for item in data["cues"]]
    return data, cues


def resolve_run_output_dir(
    base_output_dir: Path,
    stem: str,
    flat: bool = False,
    archive_date: str | None = None,
) -> Path:
    safe_stem = stem.strip().strip(".") or "video"
    if flat:
        return base_output_dir
    date_str = (archive_date or datetime.now().strftime("%Y-%m-%d")).strip()
    return base_output_dir / date_str / safe_stem


def compute_out_stem(video_path: Path, info: VideoInfo, clip: ClipRange | None) -> tuple[str, bool, float, float]:
    stem = video_path.stem
    if clip is None:
        return stem, False, 0.0, info.duration
    clipping, eff_start, eff_end = clip.resolve(info.duration)
    out_stem = f"{stem}_{format_timestamp_tag(eff_start)}-{format_timestamp_tag(eff_end)}" if clipping else stem
    return out_stem, clipping, eff_start, eff_end


def run_transcribe(
    video_path: Path,
    cfg: ASRConfig,
    base_output_dir: Path,
    clip: ClipRange | None = None,
    archive_date: str | None = None,
    flat_output: bool = False,
    ctx: RunContext | None = None,
) -> TranscribeResult:
    """Stage 1: Extract audio, transcribe (local/cloud), segment, and write src.srt."""
    ctx = ctx or RunContext()
    t0 = time.monotonic()

    info = probe_video(video_path)
    out_stem, clipping, eff_start, eff_end = compute_out_stem(video_path, info, clip)
    safe_stem = video_path.stem.strip().strip(".") or "video"
    cache_dir = base_output_dir / ".cache" / safe_stem
    run_output_dir = resolve_run_output_dir(base_output_dir, out_stem, flat=flat_output, archive_date=archive_date)
    run_output_dir.mkdir(parents=True, exist_ok=True)

    transcript_cache = cache_dir / f"{video_path.stem}.transcript.json"
    groq_checkpoint = cache_dir / f"{video_path.stem}.groq_chunks.json"
    from_cache = False

    src_lang_arg = cfg.src_lang if (cfg.src_lang and cfg.src_lang != "auto") else None
    if not cfg.no_cache and transcript_cache.is_file():
        meta, cues = load_cues_json(transcript_cache)
        src_lang = str(meta.get("language", "en"))
        from_cache = True
        ctx.set_stage("asr", "命中转录缓存", 1.0, "step")
        ctx.log(f"命中转录缓存: {len(cues)} 条原始字幕 (源语言={src_lang})")
    else:
        if cfg.no_cache and groq_checkpoint.is_file():
            groq_checkpoint.unlink(missing_ok=True)

        if cfg.runtime == "cloud":
            model_name = (cfg.cloud_model or "").strip() or resolve_groq_model("large-v3-turbo")
            ctx.set_stage("asr", f"云端 ASR 转录 ({model_name})", info.duration, "s")
            ctx.log(f"使用云端 ASR: {cfg.cloud_api_url} (模型={model_name})")
            src_lang, raw_segments = transcribe_audio_groq(
                video_path=video_path,
                total_duration=info.duration,
                model_size=model_name,
                language=src_lang_arg,
                chunk_seconds=cfg.cloud_chunk_sec,
                checkpoint_path=groq_checkpoint,
                api_key=cfg.cloud_api_key or None,
                api_url=cfg.cloud_api_url or GROQ_TRANSCRIPTION_URL,
                custom_model=model_name,
                progress_cb=ctx.progress_cb,
                stop_event=ctx.stop_event,
            )
            used_model = model_name
        else:
            ctx.set_stage("asr", f"本地 Whisper 转录 ({cfg.local_model})", info.duration, "s")
            with tempfile.TemporaryDirectory(prefix="auto_sub_wav_") as tmp_dir:
                wav_path = Path(tmp_dir) / "audio.wav"
                ctx.log("正在提取 16kHz 单声道音频...")
                extract_audio(video_path, wav_path)
                ctx.check_cancel()
                ctx.log(f"正在运行 faster-whisper ({cfg.local_model}, int8, beam={cfg.beam_size})...")
                src_lang, raw_segments = transcribe_audio(
                    wav_path,
                    model_size=cfg.local_model,
                    language=src_lang_arg,
                    compute_type="int8",
                    cpu_threads=cfg.cpu_threads,
                    beam_size=cfg.beam_size,
                    total_duration=info.duration,
                    progress_cb=ctx.progress_cb,
                    stop_event=ctx.stop_event,
                )
            used_model = cfg.local_model

        cues = segment_cues(raw_segments, max_chars=cfg.max_chars)
        save_cues_json(
            transcript_cache,
            src_lang,
            cues,
            extra={
                "asr": cfg.runtime,
                "model": used_model,
                "raw_segment_count": len(raw_segments),
            },
        )
        ctx.log(f"转录完成: 源语言={src_lang}, 原始片段={len(raw_segments)}, 切分后={len(cues)} 条")

    if not cues:
        raise RuntimeError("未在视频中识别出有效语音字幕")

    drop_fillers = not cfg.keep_fillers
    if clipping:
        cues = slice_cues(cues, start_sec=eff_start, end_sec=eff_end, max_chars=cfg.max_chars, drop_fillers=drop_fillers)
    cues = split_long_cues(cues, max_chars=cfg.max_chars)
    cues = sanitize_cues(cues, max_chars=cfg.max_chars, drop_fillers=drop_fillers)
    if not cues:
        raise RuntimeError("指定裁剪区间内没有有效字幕")

    src_is_zh = src_lang.lower().startswith("zh")
    src_srt_path = run_output_dir / f"{out_stem}.src.srt"
    write_srt(cues, src_srt_path, mode="zh" if src_is_zh else "en", order="zh-en", src_is_zh=src_is_zh)
    ctx.log(f"已写入原文字幕: {src_srt_path.name} ({len(cues)} 条)")

    return TranscribeResult(
        video_info=info,
        out_stem=out_stem,
        run_output_dir=run_output_dir,
        cache_dir=cache_dir,
        src_lang=src_lang,
        cues=cues,
        src_srt_path=src_srt_path,
        duration_sec=round(time.monotonic() - t0, 2),
        from_cache=from_cache,
    )


def run_translate(
    cues: list[SubtitleCue],
    src_lang: str,
    cfg: TranslateConfig,
    video_info: VideoInfo,
    out_stem: str,
    run_output_dir: Path,
    cache_dir: Path,
    ctx: RunContext | None = None,
) -> TranslateResult:
    """Stage 2: Translate cues via Google / LLM / Groq and write SRT + bilingual ASS."""
    ctx = ctx or RunContext()
    t0 = time.monotonic()
    run_output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    translated_cache = cache_dir / f"{out_stem}.translated.{cfg.backend}.json"
    src_is_zh = src_lang.lower().startswith("zh")
    from_cache = False
    bilingual_cues: list[SubtitleCue] = []
    tgt_lang = "zh-CN"

    model = cfg.llm_model if cfg.backend == "llm" else (cfg.groq_model if cfg.backend == "groq" else None)
    if not cfg.no_cache and translated_cache.is_file():
        meta_tr, cached_tr = load_cues_json(translated_cache)
        model_ok = (cfg.backend not in ("llm", "groq")) or (meta_tr.get("model") == (model or None))
        if meta_tr.get("translator") == cfg.backend and model_ok and len(cached_tr) == len(cues):
            tgt_lang = str(meta_tr.get("tgt_lang", "zh-CN"))
            bilingual_cues = cached_tr
            from_cache = True
            ctx.set_stage("translate", "命中翻译缓存", 1.0, "step")
            ctx.log(f"命中翻译缓存 ({cfg.backend}{f' / {model}' if model else ''}): {len(bilingual_cues)} 条 ({src_lang} -> {tgt_lang})")

    if not bilingual_cues:
        ctx.set_stage("translate", f"字幕翻译 ({cfg.backend}{f' · {model}' if model else ''})", len(cues), "条")
        api_key = cfg.llm_api_key if cfg.backend == "llm" else (cfg.groq_api_key if cfg.backend == "groq" else None)
        base_url = cfg.llm_base_url if cfg.backend == "llm" else None
        ctx.log(f"开始翻译: backend={cfg.backend}, model={model or '-'}, {src_lang} -> {cfg.tgt_lang}, 条数={len(cues)}")
        tgt_lang, bilingual_cues = translate_cues(
            cues,
            src_lang=src_lang,
            tgt_lang=cfg.tgt_lang,
            backend=cfg.backend,
            llm_model=model or None,
            api_key=api_key or None,
            base_url=base_url,
            disable_thinking=cfg.disable_thinking,
            support_json_mode=cfg.support_json_mode,
            fallback_to_google=cfg.fallback_to_google,
            proxy_url=cfg.proxy_url or None,
            progress_cb=ctx.progress_cb,
            stop_event=ctx.stop_event,
        )
        save_cues_json(
            translated_cache,
            src_lang,
            bilingual_cues,
            extra={
                "tgt_lang": tgt_lang,
                "translator": cfg.backend,
                "model": model or None,
                "max_chars": cfg.max_chars,
            },
        )
        ctx.log(f"翻译完成: {src_lang} -> {tgt_lang}, 共 {len(bilingual_cues)} 条")

    bilingual_cues = smooth_short_cues(
        bilingual_cues,
        max_chars=cfg.max_chars,
        drop_fillers=not cfg.keep_fillers,
    )

    bilingual_srt = run_output_dir / f"{out_stem}.bilingual.srt"
    zh_srt = run_output_dir / f"{out_stem}.zh.srt"
    en_srt = run_output_dir / f"{out_stem}.en.srt"
    bilingual_ass = run_output_dir / f"{out_stem}.bilingual.ass"

    write_srt(bilingual_cues, bilingual_srt, mode="bilingual", order=cfg.order, src_is_zh=src_is_zh)
    write_srt(bilingual_cues, zh_srt, mode="zh", order=cfg.order, src_is_zh=src_is_zh)
    write_srt(bilingual_cues, en_srt, mode="en", order=cfg.order, src_is_zh=src_is_zh)
    write_bilingual_ass(
        bilingual_cues,
        bilingual_ass,
        video_info=video_info,
        order=cfg.order,
        src_is_zh=src_is_zh,
        font_zh=cfg.font_zh,
        font_en=cfg.font_en,
        font_size_zh=cfg.font_size_zh,
        font_size_en=cfg.font_size_en,
        margin_v=cfg.margin_v,
        margin_h=cfg.margin_h,
    )
    ctx.log(f"已导出字幕: {bilingual_ass.name}, {bilingual_srt.name}, {zh_srt.name}, {en_srt.name}")

    return TranslateResult(
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        cues=bilingual_cues,
        bilingual_srt=bilingual_srt,
        zh_srt=zh_srt,
        en_srt=en_srt,
        bilingual_ass=bilingual_ass,
        duration_sec=round(time.monotonic() - t0, 2),
        from_cache=from_cache,
    )


def run_burn(
    video_path: Path,
    subtitle_path: Path,
    cfg: BurnConfig,
    output_dir: Path,
    out_stem: str | None = None,
    clip: ClipRange | None = None,
    ctx: RunContext | None = None,
) -> BurnResult:
    """Stage 3: Burn any SRT or ASS subtitle file into a video (independent of ASR/translation)."""
    ctx = ctx or RunContext()
    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)

    info = probe_video(video_path)
    computed_stem, clipping, eff_start, eff_end = compute_out_stem(video_path, info, clip)
    final_stem = out_stem or computed_stem
    expected_dur = (eff_end - eff_start) if clipping else info.duration

    prepared_ass_target = output_dir / f"{final_stem}.burn.ass"
    used_ass = prepare_burn_ass(
        subtitle_path=subtitle_path,
        target_ass_path=prepared_ass_target,
        video_info=info,
        order=cfg.order,
        font_zh=cfg.font_zh,
        font_en=cfg.font_en,
        font_size_zh=cfg.font_size_zh,
        font_size_en=cfg.font_size_en,
        margin_v=cfg.margin_v,
        margin_h=cfg.margin_h,
    )
    trim_kwargs = {"start_sec": eff_start, "end_sec": eff_end} if clipping else {}

    hard_out: Path | None = None
    soft_out: Path | None = None

    if cfg.mode in ("hard", "both"):
        hard_out = output_dir / f"{final_stem}_burned.mp4"
        ctx.set_stage("burn_hard", f"硬字幕烧录 ({cfg.encoder})", expected_dur, "s")
        ctx.log(f"正在烧录字幕 {subtitle_path.name} -> {hard_out.name}")
        burn_subtitles(
            video_path=video_path,
            ass_path=used_ass,
            output_path=hard_out,
            crf=cfg.crf,
            preset=cfg.preset,
            video_info=info,
            cover=cfg.cover,
            encoder=cfg.encoder,
            progress_cb=ctx.progress_cb,
            stop_event=ctx.stop_event,
            **trim_kwargs,
        )
        ctx.log(f"硬字幕视频完成: {hard_out}")

    if cfg.mode in ("soft", "both"):
        soft_out = output_dir / f"{final_stem}_soft.mp4"
        ctx.set_stage("burn_soft", "软字幕封装", expected_dur, "s")
        ctx.log(f"正在封装软字幕 {subtitle_path.name} -> {soft_out.name}")
        embed_soft_subtitles(
            video_path=video_path,
            subtitle_path=used_ass,
            output_path=soft_out,
            lang="zho",
            title="字幕",
            video_info=info,
            progress_cb=ctx.progress_cb,
            stop_event=ctx.stop_event,
            **trim_kwargs,
        )
        ctx.log(f"软字幕视频完成: {soft_out}")

    return BurnResult(
        hard_video=hard_out,
        soft_video=soft_out,
        used_ass=used_ass,
        duration_sec=round(time.monotonic() - t0, 2),
        source_subtitle=subtitle_path,
    )
