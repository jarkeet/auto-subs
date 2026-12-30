"""Card 2: Transcription + Translation runner with live ETA, logs, downloads, and quick editor."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import streamlit as st

from auto_sub.env import REPO_ROOT
from auto_sub.media import VideoInfo
from auto_sub.pipeline import (
    ASRConfig,
    ClipRange,
    RunContext,
    TranscribeResult,
    TranslateConfig,
    TranslateResult,
    compute_out_stem,
    resolve_run_output_dir,
    run_transcribe,
    run_translate,
)
from auto_sub.task_runner import TaskRunner
from auto_sub.web.subtitle_editor import render_srt_editor


def _fmt_sec(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def _build_asr_cfg(cfg: dict[str, Any], no_cache: bool) -> ASRConfig:
    a = cfg["asr"]
    return ASRConfig(
        runtime=a["runtime"],
        local_model=a["local_model"],
        beam_size=int(a["beam_size"]),
        cpu_threads=int(a["cpu_threads"]),
        src_lang=None if a["src_lang"] == "auto" else a["src_lang"],
        max_chars=int(a["max_chars"]),
        keep_fillers=bool(a["keep_fillers"]),
        cloud_provider=a["cloud_provider"],
        cloud_api_url=a["cloud_api_url"],
        cloud_api_key=a["cloud_api_key"],
        cloud_model=a["cloud_model"],
        cloud_chunk_sec=int(a["cloud_chunk_sec"]),
        no_cache=no_cache,
    )


def _build_tr_cfg(cfg: dict[str, Any], no_cache: bool) -> TranslateConfig:
    t = cfg["translate"]
    a = cfg["asr"]
    b = cfg["burn"]
    return TranslateConfig(
        backend=t["backend"],
        tgt_lang=t["tgt_lang"],
        llm_base_url=t["llm_base_url"],
        llm_api_key=t["llm_api_key"],
        llm_model=t["llm_model"],
        disable_thinking=bool(t["disable_thinking"]),
        support_json_mode=bool(t["support_json_mode"]),
        fallback_to_google=bool(t["fallback_to_google"]),
        groq_api_key=t["groq_api_key"] or a["cloud_api_key"],
        groq_model=t["groq_model"],
        proxy_url=t["proxy_url"],
        order=b["order"],
        font_zh=b["font_zh"],
        font_en=b["font_en"],
        font_size_zh=int(b["font_size_zh"]),
        font_size_en=int(b["font_size_en"]),
        margin_v=int(b["margin_v"]),
        margin_h=int(b["margin_h"]),
        max_chars=int(a["max_chars"]),
        keep_fillers=bool(a["keep_fillers"]),
        no_cache=no_cache,
    )


def _zip_subtitles(paths: list[Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            if p.is_file():
                zf.write(p, arcname=p.name)
    return buf.getvalue()


@st.fragment(run_every=1)
def _render_progress(runner: TaskRunner, key_prefix: str) -> None:
    state, snap, logs, timings, error_msg = runner.snapshot()
    if state == "idle":
        return

    if state in ("running", "stopping"):
        pct = int(round(snap.fraction * 100))
        parts = [f"⏳ **{snap.stage_label or '准备中...'}**"]
        if snap.total > 0:
            parts.append(f"`{snap.current:.1f}/{snap.total:.1f}{snap.unit}` ({pct}%)")
        if snap.speed_text:
            parts.append(f"速度: `{snap.speed_text}`")
        parts.append(f"已用: `{_fmt_sec(snap.elapsed_sec)}`")
        if snap.eta_sec is not None:
            parts.append(f"预计剩余: `{_fmt_sec(snap.eta_sec)}`")
        st.info(" · ".join(parts))
        st.progress(snap.fraction)
        if state == "running":
            if st.button("⏹ 停止任务", key=f"{key_prefix}_stop"):
                runner.stop()
                st.rerun()
        else:
            st.caption("正在安全停止...")
    elif state == "completed":
        timing_str = " · ".join(f"{k}: {_fmt_sec(v)}" for k, v in timings.items())
        st.success(f"✅ 执行完成，总耗时 `{_fmt_sec(snap.elapsed_sec)}`" + (f"（{timing_str}）" if timing_str else ""))
        res = runner.result
        if isinstance(res, dict):
            if res.get("transcribe"):
                st.session_state["last_transcribe"] = res["transcribe"]
            if res.get("translate"):
                st.session_state["last_translate"] = res["translate"]
        runner.reset()
        st.rerun(scope="app")
    elif state == "stopped":
        st.warning("⏹ 任务已停止（已完成的分片/缓存已保留）。")
        if st.button("确定", key=f"{key_prefix}_ack_stop"):
            runner.reset()
            st.rerun(scope="app")
    elif state == "error":
        st.error(f"❌ 任务出错: {error_msg}")
        if st.button("确定", key=f"{key_prefix}_ack_err"):
            runner.reset()
            st.rerun(scope="app")

    if logs:
        with st.expander("📋 实时运行日志", expanded=False):
            st.code("\n".join(logs[-80:]), language="text")


def _format_translator_label(tr_cfg: dict[str, Any]) -> str:
    backend = tr_cfg.get("backend", "google")
    if backend == "llm":
        preset = tr_cfg.get("llm_preset", "")
        model = tr_cfg.get("llm_model", "")
        if preset and preset != "自定义":
            return f"LLM {preset} ({model})"
        return f"LLM ({model})"
    if backend == "groq":
        return f"Groq LLM ({tr_cfg.get('groq_model', '')})"
    return "Google 翻译"


def render_subtitle_panel(
    video_path: Path,
    info: VideoInfo,
    clip: ClipRange | None,
    cfg: dict[str, Any],
    runner: TaskRunner,
) -> list[Path]:
    """Render Card 2 and return list of generated subtitle file paths for this video."""
    st.header("b. 语音转录与字幕翻译（可跳过）")
    base_output = REPO_ROOT / "output"
    out_stem, _, _, _ = compute_out_stem(video_path, info, clip)
    safe_stem = video_path.stem.strip().strip(".") or "video"
    transcript_cache = base_output / ".cache" / safe_stem / f"{video_path.stem}.transcript.json"

    generated: list[Path] = []
    with st.container(border=True):
        asr_label = (
            f"本地 faster-whisper ({cfg['asr']['local_model']})"
            if cfg["asr"]["runtime"] == "local"
            else f"云端 {cfg['asr']['cloud_provider']} ({cfg['asr']['cloud_model']})"
        )
        tr_label = _format_translator_label(cfg["translate"])
        st.caption(
            f"当前引擎：ASR = **{asr_label}** · 翻译 = **{tr_label}**"
            "（如果已有字幕文件，可直接跳到下方 **c. 独立烧录**）"
        )

        if runner.is_active or runner.is_done:
            _render_progress(runner, "sub_runner")
            return generated

        no_cache = st.checkbox("忽略缓存，强制重新转录/翻译", value=False, key="sub_no_cache")
        last_tr_res: TranscribeResult | None = st.session_state.get("last_transcribe")
        same_video_tr = last_tr_res is not None and last_tr_res.out_stem == out_stem
        has_transcript_cache = same_video_tr or transcript_cache.is_file()
        if not same_video_tr and transcript_cache.is_file():
            st.caption(f"💾 已检测到磁盘转录缓存（`{transcript_cache.name}`），可直接点 **「仅重跑翻译」** 切换模型重新翻译。")

        c1, c2, c3 = st.columns(3)
        with c1:
            start_both = st.button("🚀 一键转录 + 翻译", type="primary", width="stretch", key="btn_run_both")
        with c2:
            start_asr = st.button("🎙️ 仅转录（原文 SRT）", width="stretch", key="btn_run_asr")
        with c3:
            start_tr_only = st.button(
                "🌐 仅重跑翻译",
                disabled=not has_transcript_cache,
                help="复用当前视频的内存或 output/.cache/ 转录缓存，直接用当前选中的翻译模型重翻",
                width="stretch",
                key="btn_run_tr_only",
            )

        if start_both or start_asr or start_tr_only:
            asr_cfg = _build_asr_cfg(cfg, no_cache=no_cache if (start_both or start_asr) else False)
            tr_cfg = _build_tr_cfg(cfg, no_cache=True if start_tr_only else no_cache)

            if start_both:
                def _job_both(r: TaskRunner) -> dict[str, Any]:
                    ctx = RunContext(stage_cb=r.set_stage, progress_cb=r.update_progress, log_cb=r.log, stop_event=r.stop_event)
                    res_asr = run_transcribe(video_path, asr_cfg, base_output, clip=clip, ctx=ctx)
                    res_tr = run_translate(
                        res_asr.cues, res_asr.src_lang, tr_cfg, res_asr.video_info,
                        res_asr.out_stem, res_asr.run_output_dir, res_asr.cache_dir, ctx=ctx,
                    )
                    return {"transcribe": res_asr, "translate": res_tr}

                runner.start(_job_both)
                st.rerun()

            elif start_asr:
                def _job_asr(r: TaskRunner) -> dict[str, Any]:
                    ctx = RunContext(stage_cb=r.set_stage, progress_cb=r.update_progress, log_cb=r.log, stop_event=r.stop_event)
                    res_asr = run_transcribe(video_path, asr_cfg, base_output, clip=clip, ctx=ctx)
                    return {"transcribe": res_asr}

                runner.start(_job_asr)
                st.rerun()

            elif start_tr_only and has_transcript_cache:
                def _job_tr(r: TaskRunner) -> dict[str, Any]:
                    ctx = RunContext(stage_cb=r.set_stage, progress_cb=r.update_progress, log_cb=r.log, stop_event=r.stop_event)
                    res_asr = (
                        last_tr_res
                        if (same_video_tr and last_tr_res is not None)
                        else run_transcribe(video_path, asr_cfg, base_output, clip=clip, ctx=ctx)
                    )
                    res_tr = run_translate(
                        res_asr.cues, res_asr.src_lang, tr_cfg, res_asr.video_info,
                        res_asr.out_stem, res_asr.run_output_dir, res_asr.cache_dir, ctx=ctx,
                    )
                    return {"transcribe": res_asr, "translate": res_tr}

                runner.start(_job_tr)
                st.rerun()

        # Discover generated subtitle artifacts from BOTH session_state and disk
        def _find_latest_run_dir() -> Path | None:
            if same_video_tr and last_tr_res is not None and last_tr_res.run_output_dir.is_dir():
                return last_tr_res.run_output_dir
            today_dir = resolve_run_output_dir(base_output, out_stem)
            if today_dir.is_dir():
                return today_dir
            if base_output.is_dir():
                matches = [
                    d / out_stem
                    for d in base_output.iterdir()
                    if d.is_dir() and d.name != ".cache" and (d / out_stem).is_dir()
                ]
                if matches:
                    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                    return matches[0]
            return None

        last_trans: TranslateResult | None = st.session_state.get("last_translate")
        run_dir = _find_latest_run_dir()
        if run_dir is not None:
            ordered_names = [
                f"{out_stem}.bilingual.ass",
                f"{out_stem}.bilingual.srt",
                f"{out_stem}.zh.srt",
                f"{out_stem}.en.srt",
                f"{out_stem}.src.srt",
            ]
            generated = [run_dir / name for name in ordered_names if (run_dir / name).is_file()]
            if generated:
                st.success(f"已检测到字幕目录：`{run_dir}`（共 {len(generated)} 个文件）")
                dl_cols = st.columns(min(len(generated) + 1, 5))
                for i, p in enumerate(generated[:4]):
                    with dl_cols[i]:
                        st.download_button(
                            f"⬇ {p.name.split('.', 1)[-1]}",
                            data=p.read_bytes(),
                            file_name=p.name,
                            key=f"dl_{p.name}",
                            width="stretch",
                        )
                with dl_cols[min(len(generated), 4)]:
                    st.download_button(
                        "📦 打包 ZIP",
                        data=_zip_subtitles(generated),
                        file_name=f"{out_stem}_subtitles.zip",
                        mime="application/zip",
                        key="dl_subs_zip",
                        width="stretch",
                    )

                bi_srt = run_dir / f"{out_stem}.bilingual.srt"
                src_srt = run_dir / f"{out_stem}.src.srt"
                editable_srt = bi_srt if bi_srt.is_file() else (src_srt if src_srt.is_file() else None)
                if editable_srt is not None:
                    with st.expander(f"✏️ 在线预览 / 微调字幕（{editable_srt.name}）", expanded=False):
                        def _on_saved(updated_cues) -> None:
                            if (
                                editable_srt == bi_srt
                                and last_trans is not None
                                and last_trans.bilingual_srt == bi_srt
                            ):
                                last_trans.cues = updated_cues

                        render_srt_editor(
                            editable_srt,
                            video_info=info,
                            burn_cfg=cfg["burn"],
                            editor_key=f"card_b_editor_{out_stem}",
                            sync_bilingual_siblings=(editable_srt == bi_srt),
                            on_saved=_on_saved,
                        )

    return generated
