"""Left sidebar configuration panel mirroring VideoLingo's clean grouped drawer."""

from __future__ import annotations

from typing import Any

import streamlit as st

from auto_sub.groq_asr import test_cloud_asr
from auto_sub.media import detect_best_h264_encoder
from auto_sub.translate import list_llm_models, test_google_translate, test_llm_connection
from auto_sub.web_config import ASR_CLOUD_PRESETS, LLM_PRESETS, save_web_config

SRC_LANG_OPTIONS = {
    "auto": "自动检测 (Auto)",
    "en": "英语 (en)",
    "zh": "中文 (zh)",
    "ja": "日语 (ja)",
    "ko": "韩语 (ko)",
    "es": "西班牙语 (es)",
    "fr": "法语 (fr)",
    "de": "德语 (de)",
    "ru": "俄语 (ru)",
}

TGT_LANG_OPTIONS = {
    "auto": "自动中英互译 (Auto)",
    "zh-CN": "简体中文 (zh-CN)",
    "zh-TW": "繁体中文 (zh-TW)",
    "en": "英语 (en)",
    "ja": "日语 (ja)",
    "ko": "韩语 (ko)",
    "es": "西班牙语 (es)",
    "fr": "法语 (fr)",
    "de": "德语 (de)",
}

LOCAL_MODEL_LABELS = {
    "tiny": "tiny（~75 MB，最快）",
    "base": "base（~145 MB，较快）",
    "small": "small（~465 MB，推荐均衡）",
    "medium": "medium（~1.5 GB，较准）",
    "large-v3-turbo": "large-v3-turbo（~1.6 GB，高精度）",
    "large-v3": "large-v3（~3.1 GB，最准最慢）",
}


def render_sidebar(cfg: dict[str, Any]) -> dict[str, Any]:
    """Render sidebar settings and persist changes back to web_config.yaml."""
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            width: min(410px, 100vw) !important;
            min-width: min(410px, 100vw) !important;
            max-width: 410px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    before = repr(cfg)

    with st.sidebar:
        st.markdown("## ⚙️ 全局配置")
        asr_cfg = cfg["asr"]
        tr_cfg = cfg["translate"]
        burn_cfg = cfg["burn"]

        # ── 1. ASR Settings ──
        with st.expander("🎙️ 1. 语音识别 (ASR)", expanded=True):
            runtime_idx = 0 if asr_cfg["runtime"] == "local" else 1
            runtime_label = st.radio(
                "运行模式",
                ["本地模型 (faster-whisper)", "云端 API (Groq / OpenAI 兼容)"],
                index=runtime_idx,
                horizontal=True,
                key="sb_asr_runtime",
            )
            asr_cfg["runtime"] = "local" if runtime_label.startswith("本地") else "cloud"

            if asr_cfg["runtime"] == "local":
                models = list(LOCAL_MODEL_LABELS.keys())
                cur_m = asr_cfg["local_model"] if asr_cfg["local_model"] in models else "small"
                asr_cfg["local_model"] = st.selectbox(
                    "Whisper 模型",
                    models,
                    index=models.index(cur_m),
                    format_func=lambda m: LOCAL_MODEL_LABELS[m],
                    key="sb_local_model",
                )
                c1, c2 = st.columns(2)
                with c1:
                    asr_cfg["beam_size"] = st.selectbox(
                        "Beam Size",
                        [1, 3, 5],
                        index=[1, 3, 5].index(asr_cfg["beam_size"]) if asr_cfg["beam_size"] in [1, 3, 5] else 2,
                        help="1 最快（提速约 2 倍），5 最稳",
                        key="sb_beam_size",
                    )
                with c2:
                    asr_cfg["cpu_threads"] = int(
                        st.number_input("CPU 线程数", 1, 16, int(asr_cfg["cpu_threads"]), key="sb_cpu_threads")
                    )
            else:
                presets = list(ASR_CLOUD_PRESETS.keys())
                cur_p = asr_cfg["cloud_provider"] if asr_cfg["cloud_provider"] in presets else "Groq"
                selected_p = st.selectbox("服务商预设", presets, index=presets.index(cur_p), key="sb_cloud_preset")
                if selected_p != asr_cfg["cloud_provider"]:
                    asr_cfg["cloud_provider"] = selected_p
                    preset_vals = ASR_CLOUD_PRESETS[selected_p]
                    if preset_vals["api_url"]:
                        asr_cfg["cloud_api_url"] = preset_vals["api_url"]
                        st.session_state["sb_cloud_url"] = preset_vals["api_url"]
                    if preset_vals["model"]:
                        asr_cfg["cloud_model"] = preset_vals["model"]
                        st.session_state["sb_cloud_model"] = preset_vals["model"]

                asr_cfg["cloud_api_url"] = st.text_input(
                    "API URL",
                    value=asr_cfg["cloud_api_url"],
                    placeholder="https://api.groq.com/openai/v1/audio/transcriptions",
                    key="sb_cloud_url",
                ).strip()
                asr_cfg["cloud_api_key"] = st.text_input(
                    "API Key",
                    value=asr_cfg["cloud_api_key"],
                    type="password",
                    placeholder="gsk_... / sk-...",
                    key="sb_cloud_key",
                ).strip()
                c1, c2 = st.columns([2, 1])
                with c1:
                    asr_cfg["cloud_model"] = st.text_input(
                        "模型名",
                        value=asr_cfg["cloud_model"],
                        key="sb_cloud_model",
                    ).strip()
                with c2:
                    asr_cfg["cloud_chunk_sec"] = int(
                        st.number_input("切片(秒)", 120, 1200, int(asr_cfg["cloud_chunk_sec"]), step=60, key="sb_chunk_sec")
                    )

                if st.button("📡 测试 ASR 接口", key="btn_test_asr", width="stretch"):
                    with st.spinner("正在检测云端 ASR 接口..."):
                        ok, msg = test_cloud_asr(
                            api_key=asr_cfg["cloud_api_key"],
                            api_url=asr_cfg["cloud_api_url"],
                            model=asr_cfg["cloud_model"],
                        )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

            c1, c2 = st.columns(2)
            with c1:
                src_keys = list(SRC_LANG_OPTIONS.keys())
                cur_src = asr_cfg["src_lang"] if asr_cfg["src_lang"] in src_keys else "auto"
                asr_cfg["src_lang"] = st.selectbox(
                    "源语言",
                    src_keys,
                    index=src_keys.index(cur_src),
                    format_func=lambda k: SRC_LANG_OPTIONS[k],
                    key="sb_src_lang",
                )
            with c2:
                asr_cfg["max_chars"] = int(
                    st.number_input(
                        "单行上限字符",
                        24,
                        90,
                        int(asr_cfg["max_chars"]),
                        help="控制单条英文字幕最大长度，越小越不易折行",
                        key="sb_max_chars",
                    )
                )
            asr_cfg["keep_fillers"] = st.toggle(
                "保留极短口语附和词 (Yeah./Right.)",
                value=bool(asr_cfg["keep_fillers"]),
                key="sb_keep_fillers",
            )

        # ── 2. Translation Settings ──
        with st.expander("🌐 2. 翻译引擎", expanded=True):
            backends = ["google", "llm", "groq"]
            backend_labels = {
                "google": "Google 翻译（免费免 Key）",
                "llm": "LLM 大模型（OpenAI 兼容）",
                "groq": "Groq LLM（精炼意译）",
            }
            cur_b = tr_cfg["backend"] if tr_cfg["backend"] in backends else "google"
            tr_cfg["backend"] = st.radio(
                "选择翻译方式",
                backends,
                index=backends.index(cur_b),
                format_func=lambda k: backend_labels[k],
                key="sb_tr_backend",
            )

            tgt_keys = list(TGT_LANG_OPTIONS.keys())
            cur_tgt = tr_cfg["tgt_lang"] if tr_cfg["tgt_lang"] in tgt_keys else "auto"
            tr_cfg["tgt_lang"] = st.selectbox(
                "目标语言",
                tgt_keys,
                index=tgt_keys.index(cur_tgt),
                format_func=lambda k: TGT_LANG_OPTIONS[k],
                key="sb_tgt_lang",
            )

            if tr_cfg["backend"] == "google":
                tr_cfg["proxy_url"] = st.text_input(
                    "HTTP 代理（可选）",
                    value=tr_cfg["proxy_url"],
                    placeholder="http://127.0.0.1:7890（留空直连）",
                    key="sb_google_proxy",
                ).strip()
                if st.button("📡 测试 Google 翻译", key="btn_test_google", width="stretch"):
                    with st.spinner("正在测试 Google 翻译连通性..."):
                        ok, msg = test_google_translate(proxy_url=tr_cfg["proxy_url"] or None)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

            elif tr_cfg["backend"] == "llm":
                lp_keys = list(LLM_PRESETS.keys())
                cur_lp = tr_cfg["llm_preset"] if tr_cfg["llm_preset"] in lp_keys else "DeepSeek"
                sel_lp = st.selectbox("服务商快捷预设", lp_keys, index=lp_keys.index(cur_lp), key="sb_llm_preset")
                if sel_lp != tr_cfg["llm_preset"]:
                    tr_cfg["llm_preset"] = sel_lp
                    pv = LLM_PRESETS[sel_lp]
                    if pv["base_url"]:
                        tr_cfg["llm_base_url"] = pv["base_url"]
                        st.session_state["sb_llm_url"] = pv["base_url"]
                    if pv["model"]:
                        tr_cfg["llm_model"] = pv["model"]
                        st.session_state["sb_llm_model_sel"] = pv["model"]

                tr_cfg["llm_base_url"] = st.text_input(
                    "Base URL",
                    value=tr_cfg["llm_base_url"],
                    key="sb_llm_url",
                ).strip()
                tr_cfg["llm_api_key"] = st.text_input(
                    "API Key",
                    value=tr_cfg["llm_api_key"],
                    type="password",
                    placeholder="sk-...",
                    key="sb_llm_key",
                ).strip()

                if st.button("🔄 拉取模型列表", key="btn_fetch_models", width="stretch"):
                    if not tr_cfg["llm_api_key"]:
                        st.warning("请先在上方填写 API Key")
                    else:
                        try:
                            with st.spinner("正在获取模型列表..."):
                                fetched = list_llm_models(
                                    tr_cfg["llm_api_key"],
                                    tr_cfg["llm_base_url"],
                                    proxy_url=tr_cfg["proxy_url"] or None,
                                )
                            st.session_state["_llm_models_cache"] = fetched
                            st.toast(f"已获取 {len(fetched)} 个模型", icon="✅")
                        except Exception as exc:
                            st.error(f"拉取失败: {type(exc).__name__}: {str(exc)[:220]}")

                offered = st.session_state.get("_llm_models_cache") or []
                model_options = list(dict.fromkeys([m for m in [tr_cfg["llm_model"], *offered] if m]))
                chosen_model = st.selectbox(
                    "模型 ID（可搜索或直接输入）",
                    options=model_options or [tr_cfg["llm_model"]],
                    index=0,
                    accept_new_options=True,
                    key="sb_llm_model_sel",
                )
                if chosen_model and chosen_model.strip():
                    tr_cfg["llm_model"] = chosen_model.strip()

                tr_cfg["disable_thinking"] = st.toggle(
                    "关闭深度思考 (DeepSeek / 智谱提速)",
                    value=bool(tr_cfg["disable_thinking"]),
                    help="向 DeepSeek / 智谱发送 thinking: disabled，大幅减少延迟与 token",
                    key="sb_disable_thinking",
                )
                c1, c2 = st.columns(2)
                with c1:
                    tr_cfg["support_json_mode"] = st.toggle(
                        "强制 JSON 模式",
                        value=bool(tr_cfg["support_json_mode"]),
                        key="sb_json_mode",
                    )
                with c2:
                    tr_cfg["fallback_to_google"] = st.toggle(
                        "失败降级 Google",
                        value=bool(tr_cfg["fallback_to_google"]),
                        key="sb_fallback_google",
                    )
                if st.button("📡 测试 LLM 接口", key="btn_test_llm", width="stretch"):
                    with st.spinner("正在检测 LLM 连通性..."):
                        ok, msg = test_llm_connection(
                            api_key=tr_cfg["llm_api_key"],
                            base_url=tr_cfg["llm_base_url"],
                            model=tr_cfg["llm_model"],
                            disable_thinking=bool(tr_cfg["disable_thinking"]),
                            proxy_url=tr_cfg["proxy_url"] or None,
                        )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

            else:  # groq
                default_groq_key = tr_cfg["groq_api_key"] or asr_cfg["cloud_api_key"]
                tr_cfg["groq_api_key"] = st.text_input(
                    "Groq API Key",
                    value=default_groq_key,
                    type="password",
                    placeholder="留空则复用云端 ASR Key 或 .env",
                    key="sb_groq_tr_key",
                ).strip()
                tr_cfg["groq_model"] = st.text_input(
                    "Groq LLM 模型名",
                    value=tr_cfg["groq_model"],
                    key="sb_groq_tr_model",
                ).strip()

        # ── 3. Burn & Style Settings ──
        with st.expander("🎬 3. 烧录样式与编码", expanded=False):
            mode_opts = {"hard": "硬字幕烧录 (hard)", "soft": "软字幕封装 (soft)", "both": "两者都输出 (both)"}
            mode_keys = list(mode_opts.keys())
            cur_mode = burn_cfg["mode"] if burn_cfg["mode"] in mode_keys else "hard"
            new_mode = st.selectbox(
                "输出模式",
                mode_keys,
                index=mode_keys.index(cur_mode),
                format_func=lambda k: mode_opts[k],
                key="sb_burn_mode",
            )
            if new_mode != cur_mode:
                burn_cfg["mode"] = new_mode
                st.session_state.pop("burn_inline_mode", None)

            best_enc = detect_best_h264_encoder()
            enc_opts = {
                "auto": f"自动优选（当前: {best_enc}）",
                "h264_videotoolbox": "macOS 硬件加速 (h264_videotoolbox)",
                "libx264": "CPU 软编码 (libx264)",
            }
            enc_keys = list(enc_opts.keys())
            cur_enc = burn_cfg["encoder"] if burn_cfg["encoder"] in enc_keys else "auto"
            burn_cfg["encoder"] = st.selectbox(
                "视频编码器",
                enc_keys,
                index=enc_keys.index(cur_enc),
                format_func=lambda k: enc_opts[k],
                key="sb_encoder",
            )

            order_opts = {"zh-en": "中文在上 · 英文在下 (zh-en)", "en-zh": "英文在上 · 中文在下 (en-zh)"}
            order_keys = list(order_opts.keys())
            cur_ord = burn_cfg["order"] if burn_cfg["order"] in order_keys else "zh-en"
            burn_cfg["order"] = st.selectbox(
                "双语顺序",
                order_keys,
                index=order_keys.index(cur_ord),
                format_func=lambda k: order_opts[k],
                key="sb_order",
            )

            with st.popover("🎨 字体 / 字号 / 边距 / 画质", width="stretch"):
                c1, c2 = st.columns(2)
                with c1:
                    burn_cfg["font_zh"] = st.text_input("中文字体", value=burn_cfg["font_zh"], key="sb_font_zh")
                    burn_cfg["font_size_zh"] = int(st.number_input("中文字号", 20, 120, int(burn_cfg["font_size_zh"]), key="sb_sz_zh"))
                    burn_cfg["margin_v"] = int(st.number_input("底部边距", 10, 400, int(burn_cfg["margin_v"]), key="sb_margin_v"))
                    burn_cfg["crf"] = int(st.slider("画质 CRF (越小越清晰)", 15, 30, int(burn_cfg["crf"]), key="sb_crf"))
                with c2:
                    burn_cfg["font_en"] = st.text_input("英文字体", value=burn_cfg["font_en"], key="sb_font_en")
                    burn_cfg["font_size_en"] = int(st.number_input("英文字号", 16, 100, int(burn_cfg["font_size_en"]), key="sb_sz_en"))
                    burn_cfg["margin_h"] = int(st.number_input("左右边距", 10, 240, int(burn_cfg["margin_h"]), key="sb_margin_h"))
                    presets = ["ultrafast", "veryfast", "fast", "medium", "slow"]
                    cur_pr = burn_cfg["preset"] if burn_cfg["preset"] in presets else "medium"
                    burn_cfg["preset"] = st.selectbox("x264 preset", presets, index=presets.index(cur_pr), key="sb_preset")

            cover_opts = {"none": "不遮盖", "frosted": "磨砂暗色遮罩 (frosted)", "solid": "纯黑影院栏 (solid)"}
            cover_keys = list(cover_opts.keys())
            cur_cov = burn_cfg["cover_style"] if burn_cfg["cover_style"] in cover_keys else "none"
            burn_cfg["cover_style"] = st.selectbox(
                "原视频硬字幕遮罩",
                cover_keys,
                index=cover_keys.index(cur_cov),
                format_func=lambda k: cover_opts[k],
                key="sb_cover_style",
            )
            if burn_cfg["cover_style"] != "none":
                c1, c2 = st.columns(2)
                with c1:
                    burn_cfg["cover_top"] = float(st.slider("顶部比例", 0.4, 0.95, float(burn_cfg["cover_top"]), 0.01, key="sb_cov_top"))
                with c2:
                    burn_cfg["cover_bottom"] = float(st.slider("底部比例", 0.5, 1.0, float(burn_cfg["cover_bottom"]), 0.01, key="sb_cov_bot"))
                if burn_cfg["cover_style"] == "frosted":
                    c1, c2 = st.columns(2)
                    with c1:
                        burn_cfg["cover_opacity"] = float(st.slider("不透明度", 0.2, 1.0, float(burn_cfg["cover_opacity"]), 0.02, key="sb_cov_op"))
                    with c2:
                        burn_cfg["cover_blur"] = int(st.slider("模糊半径", 5, 80, int(burn_cfg["cover_blur"]), key="sb_cov_blur"))

    if repr(cfg) != before:
        save_web_config(cfg)
    return cfg
