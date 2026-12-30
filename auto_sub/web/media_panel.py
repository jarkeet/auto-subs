"""Card 1: Video upload / selection from existing input & downloads folders + clip range."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from auto_sub.env import REPO_ROOT
from auto_sub.media import VideoInfo, probe_video
from auto_sub.pipeline import ClipRange, parse_clip_range

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _list_existing_videos() -> list[Path]:
    found: list[Path] = []
    for folder in (REPO_ROOT / "input", REPO_ROOT / "downloads"):
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                    found.append(p)
    return found


def _safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", name).strip("_") or "video.mp4"


def render_media_panel() -> tuple[Path | None, VideoInfo | None, ClipRange | None]:
    """Render Card 1 and return (selected_video_path, video_info, clip_range)."""
    st.header("a. 选择或上传原视频")
    with st.container(border=True):
        tab_upload, tab_existing = st.tabs(["📤 上传本地视频", "📁 从 input / downloads 选用"])

        with tab_upload:
            uploaded = st.file_uploader(
                "拖拽或选择视频文件",
                type=["mp4", "mov", "mkv", "webm", "avi", "m4v"],
                key="media_uploader",
            )
            if uploaded is not None:
                uid = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("_last_uploaded_video_id") != uid:
                    input_dir = REPO_ROOT / "input"
                    input_dir.mkdir(parents=True, exist_ok=True)
                    dest = input_dir / _safe_filename(uploaded.name)
                    dest.write_bytes(uploaded.getvalue())
                    st.session_state["_last_uploaded_video_id"] = uid
                    st.session_state["selected_video_path"] = str(dest)
                    st.toast(f"已保存到 {dest.relative_to(REPO_ROOT)}", icon="✅")
                    st.rerun()

        with tab_existing:
            existing = _list_existing_videos()
            if not existing:
                st.info("`input/` 与 `downloads/` 目录暂无视频文件，请先在左侧标签页上传。")
            else:
                labels = [f"{p.parent.name}/{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)" for p in existing]
                cur_str = st.session_state.get("selected_video_path", "")
                default_idx = 0
                for i, p in enumerate(existing):
                    if str(p) == cur_str:
                        default_idx = i
                        break
                picked_idx = st.selectbox(
                    "选择已有视频（无需重复拷贝）",
                    range(len(existing)),
                    index=default_idx,
                    format_func=lambda i: labels[i],
                    key="existing_video_idx",
                )
                if st.button("使用此视频", key="btn_use_existing_video"):
                    st.session_state["selected_video_path"] = str(existing[picked_idx])
                    st.rerun()

        selected_str = st.session_state.get("selected_video_path", "")
        if not selected_str:
            return None, None, None

        video_path = Path(selected_str)
        if not video_path.is_file():
            st.warning(f"原视频不存在: {video_path}")
            st.session_state.pop("selected_video_path", None)
            return None, None, None

        try:
            info = probe_video(video_path)
        except Exception as exc:
            st.error(f"ffprobe 解析失败: {exc}")
            return None, None, None

        col_vid, col_meta = st.columns([3, 2])
        with col_vid:
            st.caption("原始无字幕视频预览")
            st.video(str(video_path))
        with col_meta:
            st.markdown(f"**文件**：`{video_path.name}`")
            st.markdown(f"**路径**：`{video_path}`")
            st.markdown(f"**分辨率**：`{info.width}×{info.height}` · `{info.fps:.2f} fps`")
            st.markdown(f"**时长**：`{_fmt_duration(info.duration)}`（`{info.duration:.1f}s`）")
            st.markdown(f"**编码**：视频 `{info.video_codec}` / 音频 `{info.audio_codec or '无'}`")
            size_mb = video_path.stat().st_size / (1024 * 1024)
            st.markdown(f"**大小**：`{size_mb:.1f} MB`")

        clip: ClipRange | None = None
        with st.expander("✂️ 可选：仅处理指定时间片段", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                clip_start = st.text_input("起始时间", placeholder="如 00:01:00 或 60", key="clip_start")
            with c2:
                clip_end = st.text_input("结束时间", placeholder="如 00:03:00 或 180", key="clip_end")
            try:
                clip = parse_clip_range(clip_start, clip_end)
                if clip is not None:
                    _, es, ee = clip.resolve(info.duration)
                    st.caption(f"将截取 `{_fmt_duration(es)}` ~ `{_fmt_duration(ee)}`（共 `{ee - es:.1f}s`）")
            except ValueError as exc:
                st.error(str(exc))
                clip = None

        return video_path, info, clip
