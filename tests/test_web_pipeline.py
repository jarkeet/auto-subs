"""Tests for web pipeline helpers: SRT/VTT/ASS, hardware encoder, LLM payloads, and external burn."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from auto_sub.media import VideoInfo, detect_best_h264_encoder, probe_video
from auto_sub.pipeline import BurnConfig, ClipRange, run_burn
from auto_sub.subtitle import (
    ass_to_vtt,
    format_bilingual_cell,
    format_srt_time_range,
    parse_bilingual_cell,
    parse_srt_time_range,
    prepare_burn_ass,
    read_srt,
    srt_to_vtt,
    subtitle_to_vtt,
)
from auto_sub.transcribe import SubtitleCue
from auto_sub.translate import OpenAICompatibleTranslator, _extract_json_object, normalize_openai_base_url

SAMPLE_VIDEO = Path(__file__).resolve().parents[1] / "input" / "5Mv80JJU4ygECq22.mp4"


def test_read_srt_utf8_bom_and_gbk(tmp_path: Path):
    content = (
        "1\n"
        "00:00:00,500 --> 00:00:02,250\n"
        "你好世界\n"
        "Hello world\n\n"
        "2\n"
        "00:00:03,000 --> 00:00:05,100\n"
        "测试字幕\n"
        "Test subtitle\n"
    )
    bom_file = tmp_path / "bom.srt"
    bom_file.write_bytes(("\ufeff" + content).encode("utf-8"))
    cues_bom = read_srt(bom_file, split_bilingual=True)
    assert len(cues_bom) == 2
    assert cues_bom[0].start == pytest.approx(0.5)
    assert cues_bom[0].end == pytest.approx(2.25)
    assert cues_bom[0].source_text == "你好世界"
    assert cues_bom[0].translated_text == "Hello world"

    gbk_file = tmp_path / "gbk.srt"
    gbk_file.write_bytes(content.encode("gb18030"))
    cues_gbk = read_srt(gbk_file, split_bilingual=True)
    assert cues_gbk[1].source_text == "测试字幕"


def test_read_srt_invalid_raises():
    with pytest.raises(ValueError):
        read_srt(b"   \n\n  ")
    with pytest.raises(ValueError):
        read_srt("not a subtitle file")


def test_srt_to_vtt_and_prepare_burn_ass(tmp_path: Path):
    srt_bi = tmp_path / "bi.srt"
    srt_bi.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n你好\nHello\n\n",
        encoding="utf-8",
    )
    vtt = srt_to_vtt(srt_bi, tmp_path / "bi.vtt")
    vtt_text = vtt.read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:02.000" in vtt_text

    info = VideoInfo(width=1920, height=1080, duration=10.0, fps=30.0, video_codec="h264", audio_codec="aac")
    ass_bi = prepare_burn_ass(srt_bi, tmp_path / "out_bi.ass", video_info=info)
    assert ass_bi.is_file()
    assert "Style: Zh," in ass_bi.read_text(encoding="utf-8")

    srt_single = tmp_path / "single.srt"
    srt_single.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nOnly English line\n\n",
        encoding="utf-8",
    )
    ass_single = prepare_burn_ass(srt_single, tmp_path / "out_single.ass", video_info=info)
    assert "Style: Main," in ass_single.read_text(encoding="utf-8")

    passthrough = prepare_burn_ass(ass_single, tmp_path / "ignored.ass", video_info=info)
    assert passthrough == ass_single

    vtt_from_ass = subtitle_to_vtt(ass_bi, tmp_path / "from_bi.vtt")
    ass_vtt_text = vtt_from_ass.read_text(encoding="utf-8")
    assert ass_vtt_text.startswith("WEBVTT")
    assert "你好\nHello" in ass_vtt_text
    assert "{" not in ass_vtt_text

    vtt_from_srt = subtitle_to_vtt(srt_bi, tmp_path / "from_srt.vtt")
    assert vtt_from_srt.read_text(encoding="utf-8").startswith("WEBVTT")
    assert ass_to_vtt(ass_single, tmp_path / "single_from_ass.vtt").is_file()


def test_normalize_base_url_and_thinking_payload():
    assert normalize_openai_base_url("https://api.deepseek.com") == "https://api.deepseek.com/v1"
    assert normalize_openai_base_url("https://api.deepseek.com/v1/chat/completions") == "https://api.deepseek.com/v1"
    assert normalize_openai_base_url("https://open.bigmodel.cn/api/paas/v4/") == "https://open.bigmodel.cn/api/paas/v4"

    tr_ds = OpenAICompatibleTranslator(api_key="test", base_url="https://api.deepseek.com", model="deepseek-flash")
    assert tr_ds._build_payload(["hi"], "en", "zh-CN")["thinking"] == {"type": "disabled"}

    tr_zp = OpenAICompatibleTranslator(api_key="test", base_url="https://open.bigmodel.cn/api/paas/v4", model="glm-4.5-flash")
    assert tr_zp._build_payload(["hi"], "en", "zh-CN")["thinking"] == {"type": "disabled"}

    tr_oa = OpenAICompatibleTranslator(api_key="test", base_url="https://api.openai.com/v1", model="gpt-4o-mini")
    assert "thinking" not in tr_oa._build_payload(["hi"], "en", "zh-CN")
    assert "response_format" not in tr_oa._build_payload(["hi"], "en", "zh-CN")


def test_extract_json_object_strips_think_and_fences():
    raw = '<think>reasoning...</think>\n```json\n{"translations": ["你好", "世界"]}\n```'
    assert _extract_json_object(raw) == {"translations": ["你好", "世界"]}


def test_llm_retry_on_429_and_split_on_mismatch():
    tr = OpenAICompatibleTranslator(
        api_key="test",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-flash",
        batch_size=2,
        max_retries=3,
    )
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0.01"}, text="rate limit")
    resp_429.json.return_value = {"error": {"message": "rate limit"}}

    resp_bad_count = MagicMock(status_code=200)
    resp_bad_count.json.return_value = {
        "choices": [{"message": {"content": '{"translations": ["合并了一条"]}'}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }
    resp_one_a = MagicMock(status_code=200)
    resp_one_a.json.return_value = {
        "choices": [{"message": {"content": '{"translations": ["你好"]}'}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    resp_one_b = MagicMock(status_code=200)
    resp_one_b.json.return_value = {
        "choices": [{"message": {"content": '{"translations": ["世界"]}'}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }

    tr.session.post = MagicMock(side_effect=[resp_429, resp_bad_count, resp_one_a, resp_one_b])
    out = tr.translate_texts(["Hello", "World"], "en", "zh-CN")
    assert out == ["你好", "世界"]
    assert tr.total_tokens == 18


def test_detect_encoder_and_real_burn_3s(tmp_path: Path):
    enc = detect_best_h264_encoder()
    assert enc in ("h264_videotoolbox", "h264_nvenc", "libx264")
    if not SAMPLE_VIDEO.is_file():
        pytest.skip("Sample video not present")

    ext_srt = tmp_path / "external.srt"
    ext_srt.write_text(
        "1\n00:00:00,200 --> 00:00:02,500\n外部字幕测试\nExternal subtitle test\n\n",
        encoding="utf-8",
    )
    res = run_burn(
        video_path=SAMPLE_VIDEO,
        subtitle_path=ext_srt,
        cfg=BurnConfig(mode="hard", encoder="auto", crf=22, preset="veryfast"),
        output_dir=tmp_path,
        out_stem="smoke3s",
        clip=ClipRange(start_sec=0.0, end_sec=3.0),
    )
    assert res.hard_video is not None and res.hard_video.is_file()
    out_info = probe_video(res.hard_video)
    assert out_info.width > 0 and out_info.duration == pytest.approx(3.0, abs=0.5)


def test_srt_time_range_and_bilingual_cell_roundtrip():
    rng = format_srt_time_range(12.56, 15.84)
    assert rng == "00:00:12,560 --> 00:00:15,840"
    s, e = parse_srt_time_range(rng)
    assert s == pytest.approx(12.56)
    assert e == pytest.approx(15.84)

    with pytest.raises(ValueError):
        parse_srt_time_range("00:00:12,560")
    with pytest.raises(ValueError):
        parse_srt_time_range("00:00:15,000 --> 00:00:12,000")

    cue = SubtitleCue(index=1, start=12.56, end=15.84, source_text="Hello world", translated_text="你好世界")
    cell_zh_en = format_bilingual_cell(cue, order="zh-en", src_is_zh=False)
    assert cell_zh_en == "你好世界\nHello world"
    assert parse_bilingual_cell(cell_zh_en, order="zh-en", src_is_zh=False) == ("Hello world", "你好世界")

    cell_en_zh = format_bilingual_cell(cue, order="en-zh", src_is_zh=False)
    assert cell_en_zh == "Hello world\n你好世界"
    assert parse_bilingual_cell(cell_en_zh, order="en-zh", src_is_zh=False) == ("Hello world", "你好世界")

    cue_zh_src = SubtitleCue(index=2, start=1.0, end=2.0, source_text="中文原文", translated_text="English trans")
    cell_zh_src = format_bilingual_cell(cue_zh_src, order="zh-en", src_is_zh=True)
    assert cell_zh_src == "中文原文\nEnglish trans"
    assert parse_bilingual_cell(cell_zh_src, order="zh-en", src_is_zh=True) == ("中文原文", "English trans")

    # Single-line edit fallback should not crash
    assert parse_bilingual_cell("仅剩一行", order="zh-en", src_is_zh=False) == ("", "仅剩一行")
    assert parse_bilingual_cell("Only one line", order="en-zh", src_is_zh=False) == ("Only one line", "")
