"""Card 3: Independent subtitle selector (generated or uploaded .srt/.ass) and video burner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from auto_sub.env import REPO_ROOT
from auto_sub.media import CoverConfig, VideoInfo, detect_best_h264_encoder
from auto_sub.pipeline import BurnConfig, BurnResult, ClipRange, RunContext, compute_out_stem, resolve_run_output_dir, run_burn
from auto_sub.subtitle import read_srt, subtitle_to_vtt
from auto_sub.task_runner import TaskRunner
from auto_sub.web.subtitle_editor import render_srt_editor
from auto_sub.web_config import save_web_config


def _fmt_sec(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def _discover_recent_subtitles(current_generated: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    items: list[Path] = []
    for p in current_generated:
        rp = p.resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            items.append(rp)

    out_root = REPO_ROOT / "output"
    if out_root.is_dir():
        found = [
            p.resolve()
            for p in out_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".ass", ".srt") and ".cache" not in p.parts and not p.name.endswith(".burn.ass")
        ]
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in found[:30]:
            if p not in seen:
                seen.add(p)
                items.append(p)
    return items


def _build_burn_cfg(cfg: dict[str, Any]) -> BurnConfig:
    b = cfg["burn"]
    return BurnConfig(
        mode=b["mode"],
        encoder=b["encoder"],
        crf=int(b["crf"]),
        preset=b["preset"],
        order=b["order"],
        font_zh=b["font_zh"],
        font_en=b["font_en"],
        font_size_zh=int(b["font_size_zh"]),
        font_size_en=int(b["font_size_en"]),
        margin_v=int(b["margin_v"]),
        margin_h=int(b["margin_h"]),
        cover=CoverConfig(
            style=b["cover_style"],
            top=float(b["cover_top"]),
            bottom=float(b["cover_bottom"]),
            blur=int(b["cover_blur"]),
            opacity=float(b["cover_opacity"]),
        ),
    )


@st.fragment(run_every=1)
def _render_burn_progress(runner: TaskRunner) -> None:
    state, snap, logs, timings, error_msg = runner.snapshot()
    if state == "idle":
        return

    if state in ("running", "stopping"):
        pct = int(round(snap.fraction * 100))
        parts = [f"🔥 **{snap.stage_label or '正在准备烧录...'}**"]
        if snap.total > 0:
            parts.append(f"`{_fmt_sec(snap.current)} / {_fmt_sec(snap.total)}` ({pct}%)")
        if snap.speed_text:
            parts.append(f"速度: `{snap.speed_text}`")
        if snap.eta_sec is not None:
            parts.append(f"预计剩余: `{_fmt_sec(snap.eta_sec)}`")
        st.info(" · ".join(parts))
        st.progress(snap.fraction)
        if state == "running":
            if st.button("⏹ 停止烧录", key="burn_stop"):
                runner.stop()
                st.rerun()
        else:
            st.caption("正在终止 FFmpeg...")
    elif state == "completed":
        res: BurnResult | None = runner.result
        if res is not None:
            st.session_state["last_burn"] = res
            st.toast(f"输出完成（耗时 {_fmt_sec(snap.elapsed_sec)}）", icon="✅")
        runner.reset()
        st.rerun(scope="app")
    elif state == "stopped":
        st.warning("⏹ 烧录已取消（未写入半成品视频）。")
        if st.button("确定", key="burn_ack_stop"):
            runner.reset()
            st.rerun(scope="app")
    elif state == "error":
        st.error(f"❌ 烧录失败: {error_msg}")
        if st.button("确定", key="burn_ack_err"):
            runner.reset()
            st.rerun(scope="app")

    if logs:
        with st.expander("📋 烧录日志", expanded=False):
            st.code("\n".join(logs[-60:]), language="text")


def render_burn_panel(
    video_path: Path,
    info: VideoInfo,
    clip: ClipRange | None,
    cfg: dict[str, Any],
    generated_subs: list[Path],
    runner: TaskRunner,
) -> None:
    """Render independent Card 3: choose generated or uploaded subtitle and burn into video."""
    st.header("c. 选择字幕并烧录视频（独立可用）")
    base_output = REPO_ROOT / "output"
    out_stem, _, _, _ = compute_out_stem(video_path, info, clip)
    run_output_dir = resolve_run_output_dir(base_output, out_stem)

    with st.container(border=True):
        if runner.is_active or runner.is_done:
            _render_burn_progress(runner)
            return

        source_mode = st.radio(
            "选择字幕来源",
            ["使用已生成的字幕文件（含 output/ 历史字幕）", "上传外部字幕文件 (.srt / .ass)"],
            horizontal=True,
            key="burn_sub_source",
        )

        selected_sub: Path | None = None
        if source_mode.startswith("使用"):
            candidates = _discover_recent_subtitles(generated_subs)
            if not candidates:
                st.info("暂无已生成的字幕文件，请先完成步骤 b 或切换为「上传外部字幕文件」。")
            else:
                def _label(p: Path) -> str:
                    try:
                        return str(p.relative_to(REPO_ROOT))
                    except ValueError:
                        return str(p)

                selected_sub = st.selectbox(
                    "选择要烧录的字幕文件",
                    candidates,
                    index=0,
                    format_func=_label,
                    key="burn_existing_sub_select",
                )
        else:
            up_sub = st.file_uploader(
                "上传外部字幕文件（SRT 或 ASS）",
                type=["srt", "ass"],
                key="burn_external_sub_uploader",
            )
            if up_sub is not None:
                raw_bytes = up_sub.getvalue()
                suffix = Path(up_sub.name).suffix.lower()
                if suffix == ".srt":
                    try:
                        parsed = read_srt(raw_bytes, split_bilingual=True)
                    except ValueError as exc:
                        st.error(f"字幕校验失败: {exc}")
                        parsed = None
                else:
                    parsed = []

                if parsed is not None:
                    run_output_dir.mkdir(parents=True, exist_ok=True)
                    saved_path = run_output_dir / f"uploaded_{Path(up_sub.name).name.replace(' ', '_')}"
                    saved_path.write_bytes(raw_bytes)
                    selected_sub = saved_path
                    if suffix == ".srt":
                        st.success(f"已加载 `{up_sub.name}`（共 {len(parsed)} 条，结束于 `{parsed[-1].end:.1f}s`）")
                    else:
                        st.success(f"已加载 ASS 字幕 `{up_sub.name}`（将保留原有特效样式直接烧录）")

        if selected_sub is not None and selected_sub.is_file() and selected_sub.suffix.lower() == ".srt":
            with st.expander(f"✏️ 在线预览 / 微调当前选中字幕（{selected_sub.name}）", expanded=False):
                render_srt_editor(
                    selected_sub,
                    video_info=info,
                    burn_cfg=cfg["burn"],
                    editor_key=f"card_c_editor_{selected_sub.name}",
                    sync_bilingual_siblings=selected_sub.name.endswith(".bilingual.srt"),
                )

        if selected_sub is not None and selected_sub.is_file() and selected_sub.suffix.lower() in (".srt", ".ass"):
            with st.expander("👀 烧录前免压制预览（叠加字幕轨，0 秒预览）", expanded=False):
                try:
                    run_output_dir.mkdir(parents=True, exist_ok=True)
                    preview_vtt = run_output_dir / ".preview.vtt"
                    subtitle_to_vtt(selected_sub, preview_vtt)
                    eff_start = int(clip.start_sec or 0) if clip is not None else 0
                    col_pv, col_pi = st.columns([3, 2])
                    with col_pv:
                        st.video(
                            str(video_path),
                            subtitles={"预览字幕": str(preview_vtt)},
                            start_time=eff_start,
                        )
                    with col_pi:
                        st.markdown(f"**当前字幕**：`{selected_sub.name}`")
                        st.caption(
                            "点击播放器右下角 **CC** 可开关字幕轨。"
                            "此处为浏览器默认样式预览，用于核对文案与时间轴；"
                            "最终硬字幕会使用左侧配置的 ASS 字体、字号与遮罩效果。"
                        )
                except Exception as exc:
                    st.warning(f"字幕轨预览失败: {exc}")

        eff_enc = detect_best_h264_encoder() if cfg["burn"]["encoder"] == "auto" else cfg["burn"]["encoder"]
        mode_labels = {
            "hard": "硬字幕烧录 (hard · 画面永久压入字幕)",
            "soft": "软字幕封装 (soft · 秒级无损，需播放器开启字幕轨)",
            "both": "两者都输出 (both)",
        }
        mode_keys = list(mode_labels.keys())
        cur_mode = cfg["burn"]["mode"] if cfg["burn"]["mode"] in mode_keys else "hard"
        inline_mode = st.radio(
            "输出模式",
            mode_keys,
            index=mode_keys.index(cur_mode),
            format_func=lambda k: mode_labels[k],
            horizontal=True,
            key="burn_inline_mode",
        )
        if inline_mode != cur_mode:
            cfg["burn"]["mode"] = inline_mode
            save_web_config(cfg)
            st.session_state.pop("sb_burn_mode", None)
            st.rerun()

        st.caption(
            f"编码器：`{eff_enc}` · 遮罩：`{cfg['burn']['cover_style']}`"
        )

        btn_labels = {
            "hard": "🎬 开始烧录硬字幕视频",
            "soft": "📦 开始封装软字幕视频（秒级无损）",
            "both": "🎬 烧录硬字幕 + 封装软字幕",
        }
        if st.button(
            btn_labels[cur_mode],
            type="primary",
            disabled=selected_sub is None,
            key="btn_start_burn",
        ) and selected_sub is not None:
            burn_cfg = _build_burn_cfg(cfg)

            def _job_burn(r: TaskRunner) -> BurnResult:
                ctx = RunContext(stage_cb=r.set_stage, progress_cb=r.update_progress, log_cb=r.log, stop_event=r.stop_event)
                return run_burn(
                    video_path=video_path,
                    subtitle_path=selected_sub,
                    cfg=burn_cfg,
                    output_dir=run_output_dir,
                    out_stem=out_stem,
                    clip=clip,
                    ctx=ctx,
                )

            runner.start(_job_burn)
            st.rerun()

        last_burn: BurnResult | None = st.session_state.get("last_burn")
        if last_burn is not None:
            if last_burn.hard_video and last_burn.hard_video.is_file():
                hard_mb = last_burn.hard_video.stat().st_size / (1024 * 1024)
                st.divider()
                st.success(f"✅ 硬字幕视频已生成（画面已永久压入字幕 · `{hard_mb:.1f} MB` · 耗时 `{_fmt_sec(last_burn.duration_sec)}`）")
                st.subheader("✅ 带字幕成品视频")
                col_hv, col_hi = st.columns([3, 2])
                with col_hv:
                    st.video(str(last_burn.hard_video))
                with col_hi:
                    st.markdown(f"**文件**：`{last_burn.hard_video.name}`")
                    st.caption(f"路径：`{last_burn.hard_video}`")
                    st.caption(f"大小：`{hard_mb:.1f} MB` · 耗时：`{_fmt_sec(last_burn.duration_sec)}`")
                    st.download_button(
                        "⬇ 下载硬字幕 MP4",
                        data=last_burn.hard_video.read_bytes(),
                        file_name=last_burn.hard_video.name,
                        mime="video/mp4",
                        key="dl_hard_mp4",
                        width="stretch",
                    )
            if last_burn.soft_video and last_burn.soft_video.is_file():
                soft_mb = last_burn.soft_video.stat().st_size / (1024 * 1024)
                st.divider()
                st.success(
                    f"📦 软字幕视频已生成（无损封装 · `{soft_mb:.1f} MB` · 耗时 `{_fmt_sec(last_burn.duration_sec)}`）— "
                    "点击播放器右下角 **CC** 可开关预览字幕（本地播放器需开启内置字幕轨）。"
                )
                sub_for_soft = last_burn.source_subtitle or last_burn.used_ass
                soft_vtt: Path | None = None
                if sub_for_soft is not None and sub_for_soft.is_file():
                    try:
                        soft_vtt = run_output_dir / ".soft_preview.vtt"
                        subtitle_to_vtt(sub_for_soft, soft_vtt)
                    except Exception:
                        soft_vtt = None
                col_sv, col_si = st.columns([3, 2])
                with col_sv:
                    if soft_vtt is not None:
                        st.video(str(last_burn.soft_video), subtitles={"软字幕": str(soft_vtt)})
                    else:
                        st.video(str(last_burn.soft_video))
                with col_si:
                    st.markdown(f"**文件**：`{last_burn.soft_video.name}`")
                    st.caption(f"路径：`{last_burn.soft_video}`")
                    st.caption(f"大小：`{soft_mb:.1f} MB` · 耗时：`{_fmt_sec(last_burn.duration_sec)}`")
                    st.download_button(
                        "⬇ 下载软字幕 MP4",
                        data=last_burn.soft_video.read_bytes(),
                        file_name=last_burn.soft_video.name,
                        mime="video/mp4",
                        key="dl_soft_mp4",
                        width="stretch",
                    )
