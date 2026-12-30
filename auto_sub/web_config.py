"""Persistent YAML configuration for the Streamlit web UI (gitignored)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from .env import REPO_ROOT, configure_system_proxy, load_dotenv_file
from .groq_asr import GROQ_TRANSCRIPTION_URL

CONFIG_PATH = REPO_ROOT / "web_config.yaml"

ASR_CLOUD_PRESETS: dict[str, dict[str, str]] = {
    "Groq": {
        "api_url": GROQ_TRANSCRIPTION_URL,
        "model": "whisper-large-v3-turbo",
    },
    "OpenAI Whisper": {
        "api_url": "https://api.openai.com/v1/audio/transcriptions",
        "model": "whisper-1",
    },
    "自定义": {
        "api_url": "",
        "model": "",
    },
}

LLM_PRESETS: dict[str, dict[str, str]] = {
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
    },
    "阿里云百炼": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
    },
    "智谱 BigModel": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4.5-flash",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
    },
    "自定义": {
        "base_url": "",
        "model": "",
    },
}


def default_config() -> dict[str, Any]:
    load_dotenv_file()
    proxy = configure_system_proxy() or ""
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    llm_key = (os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    llm_base = (os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com/v1").strip()
    llm_model = (os.environ.get("LLM_MODEL") or "deepseek-flash").strip()

    return {
        "asr": {
            "runtime": "cloud" if groq_key else "local",
            "local_model": "small",
            "beam_size": 5,
            "cpu_threads": 4,
            "src_lang": "auto",
            "max_chars": 52,
            "keep_fillers": False,
            "cloud_provider": "Groq",
            "cloud_api_url": GROQ_TRANSCRIPTION_URL,
            "cloud_api_key": groq_key,
            "cloud_model": "whisper-large-v3-turbo",
            "cloud_chunk_sec": 600,
        },
        "translate": {
            "backend": "google",  # google | llm | groq
            "tgt_lang": "auto",
            "llm_preset": "DeepSeek",
            "llm_base_url": llm_base,
            "llm_api_key": llm_key,
            "llm_model": llm_model,
            "disable_thinking": True,
            "support_json_mode": False,
            "fallback_to_google": True,
            "groq_api_key": groq_key,
            "groq_model": os.environ.get("GROQ_LLM_MODEL", "qwen/qwen3.8-27b"),
            "proxy_url": proxy,
        },
        "burn": {
            "mode": "hard",
            "encoder": "auto",
            "order": "zh-en",
            "font_zh": "PingFang SC",
            "font_en": "Helvetica Neue",
            "font_size_zh": 64,
            "font_size_en": 45,
            "margin_v": 156,
            "margin_h": 80,
            "crf": 20,
            "preset": "medium",
            "cover_style": "none",
            "cover_top": 0.70,
            "cover_bottom": 1.0,
            "cover_opacity": 0.72,
            "cover_blur": 45,
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        elif v is not None:
            merged[k] = v
    return merged


def load_web_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    defaults = default_config()
    if not path.is_file():
        return defaults
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            return _deep_merge(defaults, loaded)
    except (OSError, yaml.YAMLError):
        pass
    return defaults


def save_web_config(cfg: dict[str, Any], path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
