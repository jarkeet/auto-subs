"""Entry point for the auto-sub local Streamlit web workspace."""

from __future__ import annotations

import streamlit as st

from auto_sub.env import configure_system_proxy, load_dotenv_file
from auto_sub.task_runner import TaskRunner
from auto_sub.web.burn_panel import render_burn_panel
from auto_sub.web.media_panel import render_media_panel
from auto_sub.web.sidebar import render_sidebar
from auto_sub.web.subtitle_panel import render_subtitle_panel
from auto_sub.web_config import load_web_config

st.set_page_config(
    page_title="auto-sub 视频字幕工作台",
    page_icon="🎬",
    layout="wide",
)


def _get_runner(name: str) -> TaskRunner:
    if name not in st.session_state:
        st.session_state[name] = TaskRunner()
    return st.session_state[name]


def main() -> None:
    if "_env_initialized" not in st.session_state:
        load_dotenv_file()
        configure_system_proxy()
        st.session_state["_env_initialized"] = True

    cfg = load_web_config()
    cfg = render_sidebar(cfg)

    st.title("🎬 auto-sub 视频字幕工作台")
    st.caption(
        "上传原视频 → 选择本地/云端 ASR 与 LLM/Google 翻译 → 选择生成字幕或上传外部 SRT/ASS 独立烧录（支持 macOS 硬件加速）"
    )

    video_path, video_info, clip = render_media_panel()
    if video_path is None or video_info is None:
        return

    sub_runner = _get_runner("_sub_runner")
    burn_runner = _get_runner("_burn_runner")

    generated_subs = render_subtitle_panel(video_path, video_info, clip, cfg, sub_runner)
    render_burn_panel(video_path, video_info, clip, cfg, generated_subs, burn_runner)


if __name__ == "__main__":
    main()
