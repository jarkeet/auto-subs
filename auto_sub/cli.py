"""Command-line interface for automated bilingual video subtitling."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from .env import configure_system_proxy, load_dotenv_file
from .groq_asr import resolve_groq_model, transcribe_audio_groq
from .media import CoverConfig, burn_subtitles, embed_soft_subtitles, extract_audio, probe_video
from .subtitle import write_bilingual_ass, write_srt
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


def _save_cues_json(path: Path, lang: str, cues: list[SubtitleCue], extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "language": lang,
        **(extra or {}),
        "cues": [c.to_dict() for c in cues],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_cues_json(path: Path) -> tuple[dict, list[SubtitleCue]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cues = [SubtitleCue.from_dict(item) for item in data["cues"]]
    return data, cues


def resolve_run_output_dir(
    base_output_dir: Path,
    stem: str,
    flat: bool = False,
    archive_date: str | None = None,
) -> Path:
    """Resolve output directory, defaulting to `<base>/<YYYY-MM-DD>/<stem>`."""
    safe_stem = stem.strip().strip(".") or "video"
    if flat:
        return base_output_dir
    date_str = (archive_date or datetime.now().strftime("%Y-%m-%d")).strip()
    return base_output_dir / date_str / safe_stem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auto-sub",
        description="全自动视频中英双字幕生成工具 (faster-whisper + 翻译 + FFmpeg/libass)",
    )
    parser.add_argument("video", type=Path, help="输入 MP4 视频文件路径")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="输出目录 (默认: ./output)",
    )
    parser.add_argument(
        "--asr",
        default="auto",
        choices=["auto", "groq", "local"],
        help="语音识别引擎: auto (检测到 GROQ_API_KEY 自动走云端，否则本地) / groq (Groq 云端极速) / local (本地 faster-whisper)",
    )
    parser.add_argument(
        "--groq-chunk-sec",
        type=int,
        default=600,
        help="Groq 长音频自动切片时长(秒)，默认 600s (10 分钟，约 3.6MB/片)",
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"],
        help="Whisper 模型大小 (本地默认: small；Groq 自动映射到 whisper-large-v3-turbo/v3)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="本地 faster-whisper beam size，设为 1 可提速约 2 倍 (默认: 5)",
    )
    parser.add_argument(
        "--src-lang",
        default=None,
        help="源语言代码，例如 en 或 zh (默认: 自动检测)",
    )
    parser.add_argument(
        "--tgt-lang",
        default="auto",
        help="目标语言代码，例如 zh-CN 或 en (默认: auto 自动中英互译)",
    )
    parser.add_argument(
        "--translator",
        default="google",
        choices=["google", "groq", "llm"],
        help="翻译引擎: google (默认，免费免限流) / groq (Groq LLM 精简意译，需注意计费/限流) / llm (自定义 OpenAI 兼容接口)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="可选：覆盖 LLM 翻译模型名 (groq 默认: qwen/qwen3.8-27b; llm 默认: gpt-4o-mini)",
    )
    parser.add_argument(
        "--order",
        default="zh-en",
        choices=["zh-en", "en-zh"],
        help="双字幕上下顺序 (默认: zh-en 中文在上、英文在下)",
    )
    parser.add_argument(
        "--mode",
        default="hard",
        choices=["hard", "soft", "both"],
        help="字幕压制方式: hard 硬字幕烧录 / soft 软字幕封装 / both 两者都输出 (默认: hard)",
    )
    parser.add_argument(
        "--font-zh",
        default="PingFang SC",
        help="中文字体名称 (默认: PingFang SC)",
    )
    parser.add_argument(
        "--font-en",
        default="Helvetica Neue",
        help="英文字体名称 (默认: Helvetica Neue)",
    )
    parser.add_argument(
        "--font-size-zh",
        type=int,
        default=64,
        help="中文字号，基于 1080p 画布 (默认: 64)",
    )
    parser.add_argument(
        "--font-size-en",
        type=int,
        default=45,
        help="英文字号，基于 1080p 画布 (默认: 45)",
    )
    parser.add_argument(
        "--margin-v",
        type=int,
        default=156,
        help="字幕距底部边距，基于 1080p 画布 (默认: 156)",
    )
    parser.add_argument(
        "--margin-h",
        type=int,
        default=80,
        help="字幕左右边距，基于 1080p 画布 (默认: 80)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=52,
        help="单条英文字幕最大字符数，越小越不易折行 (默认: 52)",
    )
    parser.add_argument(
        "--keep-fillers",
        action="store_true",
        help="保留极短口语附和词 (如 Yeah./Right.)，默认过滤 <0.55s 纯附和词",
    )
    parser.add_argument(
        "--cover-sub",
        default="none",
        choices=["none", "frosted", "solid"],
        help="遮盖原视频硬字幕区域: none 不遮盖 / frosted 磨砂暗色遮罩 / solid 纯黑影院栏 (默认: none)",
    )
    parser.add_argument(
        "--cover-top",
        type=float,
        default=0.70,
        help="遮罩起始高度比例 0.0~1.0 (默认: 0.70)",
    )
    parser.add_argument(
        "--cover-bottom",
        type=float,
        default=1.0,
        help="遮罩结束高度比例 0.0~1.0 (默认: 1.0)",
    )
    parser.add_argument(
        "--cover-opacity",
        type=float,
        default=0.72,
        help="磨砂暗色遮罩黑层不透明度 0.0~1.0 (默认: 0.72)",
    )
    parser.add_argument(
        "--cover-blur",
        type=int,
        default=45,
        help="磨砂遮罩模糊半径 (默认: 45)",
    )
    parser.add_argument(
        "--archive-date",
        default=None,
        help="归档日期目录名，格式 YYYY-MM-DD (默认: 当天日期)",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="裁剪起始时间，如 00:11:56 或 716 (可选)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="裁剪结束时间，如 00:21:31 或 1291 (可选)",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="关闭按日期/文件名自动归档，直接输出到 --output-dir 根目录",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=20,
        help="H.264 视频质量 CRF，越小越清晰 (默认: 20)",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        help="x264 编码预设 (默认: medium)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="Whisper CPU 线程数 (默认: 4)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="忽略缓存，强制重新转录与翻译",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    video_path: Path = args.video.expanduser().resolve()
    if not video_path.is_file():
        print(f"[ERROR] 找不到输入视频: {video_path}", file=sys.stderr)
        return 1

    base_output_dir: Path = args.output_dir.expanduser().resolve()
    stem = video_path.stem
    safe_stem = stem.strip().strip(".") or "video"
    cache_dir = base_output_dir / ".cache" / safe_stem

    dotenv_path = load_dotenv_file()
    proxy = configure_system_proxy()
    if dotenv_path:
        print(f"[1/5] 已加载环境变量配置: {dotenv_path}")
    if proxy:
        print(f"[1/5] 已自动启用系统代理: {proxy}")
    else:
        print("[1/5] 未检测到系统代理，使用直连网络")

    has_groq_key = bool(os.environ.get("GROQ_API_KEY", "").strip())
    asr_engine = (
        "groq"
        if (args.asr == "groq" or (args.asr == "auto" and has_groq_key))
        else "local"
    )
    translator_backend = args.translator
    if asr_engine == "groq":
        groq_model = resolve_groq_model(args.model)
        print(f"[1/5] 语音识别引擎: groq ({groq_model}, 已检测到 GROQ_API_KEY)")
    else:
        print(f"[1/5] 语音识别引擎: local (faster-whisper {args.model}, beam={args.beam_size})")
    print(f"[1/5] 字幕翻译引擎: {translator_backend}" + (f" ({args.llm_model})" if args.llm_model else ""))

    t0 = time.time()
    info = probe_video(video_path)
    print(
        f"[1/5] 视频信息: {info.width}x{info.height}, {info.duration:.2f}s, "
        f"{info.fps:.2f}fps, video={info.video_codec}, audio={info.audio_codec}"
    )

    clip_start = parse_timestamp(args.start) if args.start else None
    clip_end = parse_timestamp(args.end) if args.end else None
    clipping = clip_start is not None or clip_end is not None
    eff_start = clip_start or 0.0
    eff_end = min(clip_end, info.duration) if clip_end is not None else info.duration
    if clipping and not (0.0 <= eff_start < eff_end):
        print(
            f"[ERROR] 无效的裁剪时间区间: start={eff_start:.2f}s, end={eff_end:.2f}s",
            file=sys.stderr,
        )
        return 1

    out_stem = (
        f"{stem}_{format_timestamp_tag(eff_start)}-{format_timestamp_tag(eff_end)}"
        if clipping
        else stem
    )
    run_output_dir = resolve_run_output_dir(
        base_output_dir,
        out_stem,
        flat=args.flat_output,
        archive_date=args.archive_date,
    )
    run_output_dir.mkdir(parents=True, exist_ok=True)
    if clipping:
        print(
            f"[1/5] 裁剪区间: {format_timestamp_tag(eff_start)} ~ {format_timestamp_tag(eff_end)} "
            f"({eff_end - eff_start:.2f}s)"
        )
    print(f"[1/5] 输出目录: {run_output_dir}")

    transcript_cache = cache_dir / f"{stem}.transcript.json"
    translated_cache = cache_dir / f"{out_stem}.translated.{translator_backend}.json"
    groq_checkpoint = cache_dir / f"{stem}.groq_chunks.json"

    # Step 2: Audio extraction + Transcription
    if not args.no_cache and transcript_cache.is_file():
        meta, cues = _load_cues_json(transcript_cache)
        src_lang = str(meta.get("language", "en"))
        print(f"[2/5] 命中转录缓存 ({len(cues)} 条原始字幕, 源语言={src_lang}): {transcript_cache}")
    else:
        if args.no_cache and groq_checkpoint.is_file():
            groq_checkpoint.unlink(missing_ok=True)

        t_asr = time.time()
        if asr_engine == "groq":
            src_lang, raw_segments = transcribe_audio_groq(
                video_path=video_path,
                total_duration=info.duration,
                model_size=args.model,
                language=args.src_lang,
                chunk_seconds=args.groq_chunk_sec,
                checkpoint_path=groq_checkpoint,
            )
            used_model = resolve_groq_model(args.model)
        else:
            with tempfile.TemporaryDirectory(prefix="auto_sub_wav_") as tmp_dir:
                wav_path = Path(tmp_dir) / "audio.wav"
                print("[2/5] 正在提取 16kHz 单声道音频...")
                extract_audio(video_path, wav_path)

                print(f"[2/5] 正在使用本地 faster-whisper ({args.model}, int8, beam={args.beam_size}) 转录语音...")
                src_lang, raw_segments = transcribe_audio(
                    wav_path,
                    model_size=args.model,
                    language=args.src_lang,
                    compute_type="int8",
                    cpu_threads=args.cpu_threads,
                    beam_size=args.beam_size,
                    total_duration=info.duration,
                )
            used_model = args.model

        cues = segment_cues(raw_segments, max_chars=args.max_chars)
        _save_cues_json(
            transcript_cache,
            src_lang,
            cues,
            extra={
                "asr": asr_engine,
                "model": used_model,
                "raw_segment_count": len(raw_segments),
            },
        )
        print(
            f"[2/5] 转录完成 ({asr_engine}): 源语言={src_lang}, 原始片段={len(raw_segments)}, "
            f"优化后字幕={len(cues)} 条, 耗时 {time.time() - t_asr:.1f}s"
        )

    if not cues:
        print("[ERROR] 未在视频中识别出有效语音字幕。", file=sys.stderr)
        return 1

    # Clip-first + CPL split + broadcast silence-first smoothing BEFORE translation
    drop_fillers = not args.keep_fillers
    if clipping:
        cues = slice_cues(
            cues,
            start_sec=eff_start,
            end_sec=eff_end,
            max_chars=args.max_chars,
            drop_fillers=drop_fillers,
        )
    cues = split_long_cues(cues, max_chars=args.max_chars)
    cues = sanitize_cues(cues, max_chars=args.max_chars, drop_fillers=drop_fillers)
    if clipping:
        print(f"[2/5] 已按区间截取并重切分单行字幕: 共 {len(cues)} 条 (上限 {args.max_chars} 字符)")
    if not cues:
        print("[ERROR] 指定区间内没有有效字幕。", file=sys.stderr)
        return 1

    # Step 3: Translation (per-translator & clip-scoped cache)
    src_is_zh = src_lang.lower().startswith("zh")
    if not args.no_cache and translated_cache.is_file():
        meta_tr, cached_tr = _load_cues_json(translated_cache)
        if (
            meta_tr.get("translator") == translator_backend
            and len(cached_tr) == len(cues)
        ):
            tgt_lang = str(meta_tr.get("tgt_lang", "zh-CN"))
            bilingual_cues = cached_tr
            print(
                f"[3/5] 命中翻译缓存 ({len(bilingual_cues)} 条, {src_lang} -> {tgt_lang}): "
                f"{translated_cache}"
            )
        else:
            bilingual_cues = []
    else:
        bilingual_cues = []

    if not bilingual_cues:
        print(f"[3/5] 正在使用 {translator_backend} 翻译字幕 ({src_lang} -> {args.tgt_lang})...")
        t_tr = time.time()
        tgt_lang, bilingual_cues = translate_cues(
            cues,
            src_lang=src_lang,
            tgt_lang=args.tgt_lang,
            backend=translator_backend,
            llm_model=args.llm_model,
        )
        _save_cues_json(
            translated_cache,
            src_lang,
            bilingual_cues,
            extra={
                "tgt_lang": tgt_lang,
                "translator": translator_backend,
                "max_chars": args.max_chars,
            },
        )
        print(
            f"[3/5] 翻译完成: {src_lang} -> {tgt_lang}, 共 {len(bilingual_cues)} 条, "
            f"耗时 {time.time() - t_tr:.1f}s"
        )

    # Final smoothing pass preserving Chinese CPL <= 22 and clean 40ms inter-cue gap
    bilingual_cues = smooth_short_cues(
        bilingual_cues,
        max_chars=args.max_chars,
        drop_fillers=drop_fillers,
    )

    # Step 4: Write SRT and ASS files
    bilingual_srt = run_output_dir / f"{out_stem}.bilingual.srt"
    zh_srt = run_output_dir / f"{out_stem}.zh.srt"
    en_srt = run_output_dir / f"{out_stem}.en.srt"
    bilingual_ass = run_output_dir / f"{out_stem}.bilingual.ass"

    write_srt(bilingual_cues, bilingual_srt, mode="bilingual", order=args.order, src_is_zh=src_is_zh)
    write_srt(bilingual_cues, zh_srt, mode="zh", order=args.order, src_is_zh=src_is_zh)
    write_srt(bilingual_cues, en_srt, mode="en", order=args.order, src_is_zh=src_is_zh)
    write_bilingual_ass(
        bilingual_cues,
        bilingual_ass,
        video_info=info,
        order=args.order,
        src_is_zh=src_is_zh,
        font_zh=args.font_zh,
        font_en=args.font_en,
        font_size_zh=args.font_size_zh,
        font_size_en=args.font_size_en,
        margin_v=args.margin_v,
        margin_h=args.margin_h,
    )
    print(f"[4/5] 已生成字幕文件: {bilingual_ass.name}, {bilingual_srt.name}, {zh_srt.name}, {en_srt.name}")

    # Step 5: Render video
    t_render = time.time()
    trim_kwargs = (
        {"start_sec": eff_start, "end_sec": eff_end}
        if clipping
        else {}
    )
    if args.mode in ("hard", "both"):
        hard_out = run_output_dir / f"{out_stem}_bilingual.mp4"
        print(f"[5/5] 正在压制中英双语硬字幕视频 -> {hard_out} ...")
        burn_subtitles(
            video_path,
            bilingual_ass,
            hard_out,
            crf=args.crf,
            preset=args.preset,
            video_info=info,
            cover=CoverConfig(
                style=args.cover_sub,
                top=args.cover_top,
                bottom=args.cover_bottom,
                blur=args.cover_blur,
                opacity=args.cover_opacity,
            ),
            **trim_kwargs,
        )
        print(f"[5/5] 硬字幕视频生成完成: {hard_out} (耗时 {time.time() - t_render:.1f}s)")

    if args.mode in ("soft", "both"):
        soft_out = run_output_dir / f"{out_stem}_bilingual_soft.mp4"
        print(f"[5/5] 正在封装软字幕视频 -> {soft_out} ...")
        embed_soft_subtitles(
            video_path,
            bilingual_ass,
            soft_out,
            lang="zho",
            title="中英双语",
            video_info=info,
            **trim_kwargs,
        )
        print(f"[5/5] 软字幕视频生成完成: {soft_out}")

    print(f"[DONE] 全部完成，输出位置: {run_output_dir}，总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
