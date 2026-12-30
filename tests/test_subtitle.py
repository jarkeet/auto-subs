"""Unit tests for subtitle formatting, cue segmentation, and translation helpers."""

from __future__ import annotations

from pathlib import Path
import re

from auto_sub.cli import build_parser, resolve_run_output_dir
from auto_sub.env import _parse_scutil_proxy, load_dotenv_file
from auto_sub.groq_asr import (
    choose_split_points,
    parse_groq_verbose_json,
    parse_retry_after_seconds,
)
from auto_sub.media import (
    CoverConfig,
    VideoInfo,
    build_burn_filter,
    build_soft_sub_cmd,
    escape_ffmpeg_filter_path,
)
from auto_sub.subtitle import (
    escape_ass_text,
    format_ass_time,
    format_srt_time,
    write_bilingual_ass,
    write_srt,
)
from auto_sub.transcribe import (
    RawSegment,
    SubtitleCue,
    Word,
    enforce_min_gap,
    format_timestamp_tag,
    parse_timestamp,
    sanitize_cues,
    segment_cues,
    slice_cues,
    smooth_short_cues,
    split_long_cues,
)
from auto_sub.translate import GroqSubtitleTranslator, clean_translation, resolve_target_lang


def test_time_formatting() -> None:
    assert format_srt_time(0.0) == "00:00:00,000"
    assert format_srt_time(61.234) == "00:01:01,234"
    assert format_srt_time(3661.9996) == "01:01:02,000"

    assert format_ass_time(0.0) == "0:00:00.00"
    assert format_ass_time(61.234) == "0:01:01.23"
    assert format_ass_time(3661.996) == "1:01:02.00"


def test_escape_ass_text() -> None:
    assert escape_ass_text("Hello {world}\\nline") == "Hello (world)＼nline"
    assert escape_ass_text("A\nB") == "A\\NB"


def test_segment_cues_monotonic_and_splits_on_sentence() -> None:
    words = [
        Word(0.0, 0.3, "Hello"),
        Word(0.3, 0.6, " world."),
        Word(0.7, 1.0, " Second"),
        Word(1.0, 1.4, " sentence"),
        Word(1.4, 1.8, " here."),
    ]
    cues = segment_cues([RawSegment(start=0.0, end=1.8, text="Hello world. Second sentence here.", words=words)])
    assert len(cues) == 2
    assert cues[0].source_text == "Hello world."
    assert cues[1].source_text == "Second sentence here."
    assert cues[0].end <= cues[1].start
    assert cues[0].index == 1 and cues[1].index == 2


def test_segment_cues_splits_long_unpunctuated_speech() -> None:
    words = []
    t = 0.0
    for i in range(30):
        words.append(Word(t, t + 0.35, f" word{i}"))
        t += 0.35
    cues = segment_cues([RawSegment(start=0.0, end=t, text="x", words=words)])
    assert len(cues) >= 2
    for i in range(len(cues) - 1):
        assert cues[i].end <= cues[i + 1].start
        assert cues[i].end - cues[i].start >= 0.25


def test_resolve_and_clean_translation() -> None:
    assert resolve_target_lang("en", "auto") == "zh-CN"
    assert resolve_target_lang("zh", "auto") == "en"
    assert resolve_target_lang("en", "zh-TW") == "zh-TW"
    assert clean_translation("你好 ， 世界 ！", "zh-CN") == "你好，世界！"


def test_write_srt_and_ass(tmp_path: Path) -> None:
    cues = [
        SubtitleCue(
            index=1,
            start=1.2,
            end=3.8,
            source_text="People want the product.",
            translated_text="人们想要的是产品。",
        )
    ]
    info = VideoInfo(width=1280, height=720, duration=10.0, fps=30.0, video_codec="h264", audio_codec="aac")

    srt_path = tmp_path / "test.bilingual.srt"
    write_srt(cues, srt_path, mode="bilingual", order="zh-en")
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:01,200 --> 00:00:03,800" in srt_text
    assert "人们想要的是产品。\nPeople want the product." in srt_text

    ass_path = tmp_path / "test.bilingual.ass"
    write_bilingual_ass(cues, ass_path, video_info=info, order="zh-en")
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1920" in ass_text
    assert "PlayResY: 1080" in ass_text
    assert "人们想要的是产品。\\N{\\rEn}People want the product." in ass_text
    assert ass_text.count("Dialogue:") == 1


def test_parse_scutil_proxy_and_filter_escape() -> None:
    sample = """
    <dictionary> {
      HTTPEnable : 1
      HTTPPort : 64917
      HTTPProxy : 127.0.0.1
      HTTPSEnable : 1
      HTTPSPort : 64917
      HTTPSProxy : 127.0.0.1
    }
    """
    assert _parse_scutil_proxy(sample) == "http://127.0.0.1:64917"
    escaped = escape_ffmpeg_filter_path(Path("/tmp/a b:c'd.ass"))
    assert "\\:" in escaped and "\\'" in escaped


def test_resolve_run_output_dir_archiving(tmp_path: Path) -> None:
    explicit = resolve_run_output_dir(tmp_path, "demo_video", archive_date="2026-12-27")
    assert explicit == tmp_path / "2026-12-27" / "demo_video"

    default_dir = resolve_run_output_dir(tmp_path, "demo_video")
    assert default_dir.parent.parent == tmp_path
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", default_dir.parent.name)
    assert default_dir.name == "demo_video"

    flat = resolve_run_output_dir(tmp_path, "demo_video", flat=True, archive_date="2026-12-27")
    assert flat == tmp_path

    sanitized = resolve_run_output_dir(tmp_path, " ..my.clip.. ", archive_date="2026-12-27")
    assert sanitized == tmp_path / "2026-12-27" / "my.clip"

    empty_stem = resolve_run_output_dir(tmp_path, " ... ", archive_date="2026-12-27")
    assert empty_stem == tmp_path / "2026-12-27" / "video"


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args(["sample.mp4"])
    assert args.font_size_zh == 64
    assert args.font_size_en == 45
    assert args.margin_v == 156
    assert args.margin_h == 80
    assert args.flat_output is False
    assert args.archive_date is None
    assert args.cover_sub == "none"
    assert args.cover_top == 0.70
    assert args.cover_bottom == 1.0
    assert args.cover_opacity == 0.72
    assert args.cover_blur == 45
    assert args.asr == "auto"
    assert args.groq_chunk_sec == 600
    assert args.beam_size == 5
    assert args.translator == "google"
    assert args.max_chars == 52
    assert args.keep_fillers is False
    assert args.start is None
    assert args.end is None


def test_parse_timestamp_and_slice_cues() -> None:
    assert parse_timestamp("00:11:56") == 716.0
    assert parse_timestamp("21:31") == 1291.0
    assert parse_timestamp("12.5") == 12.5
    assert format_timestamp_tag(716.0) == "001156"
    assert format_timestamp_tag(1291.0) == "002131"

    cues = [
        SubtitleCue(1, 710.0, 715.5, "Before", "之前"),
        SubtitleCue(2, 716.4, 718.0, "Start line", "开始"),
        SubtitleCue(3, 1289.0, 1291.5, "End line", "结束"),
        SubtitleCue(4, 1292.0, 1294.0, "After", "之后"),
    ]
    clipped = slice_cues(cues, start_sec=716.0, end_sec=1291.0)
    assert len(clipped) == 2
    assert [c.index for c in clipped] == [1, 2]
    assert clipped[0].start == 0.4 and clipped[0].end == 2.0
    assert clipped[1].start == 573.0 and clipped[1].end == 575.0
    assert clipped[0].translated_text == "开始"


def test_build_soft_sub_cmd_places_t_after_all_inputs() -> None:
    info = VideoInfo(width=1280, height=720, duration=2861.5, fps=29.97, video_codec="h264", audio_codec="aac")
    cmd = build_soft_sub_cmd(
        ffmpeg=Path("ffmpeg"),
        video_path=Path("in.mp4"),
        subtitle_path=Path("sub.ass"),
        output_path=Path("out.mp4"),
        video_info=info,
        start_sec=2430.0,
        end_sec=2568.0,
    )
    i_positions = [idx for idx, tok in enumerate(cmd) if tok == "-i"]
    assert len(i_positions) == 2
    ss_idx = cmd.index("-ss")
    t_idx = cmd.index("-t")
    # -ss must precede first -i (input seek), -t must follow last -i (output duration limit)
    assert ss_idx < i_positions[0]
    assert t_idx > i_positions[-1]
    assert cmd[t_idx + 1] == "138.000"
    assert "-avoid_negative_ts" in cmd
    # Trimmed soft-sub must re-encode video/audio for frame-accurate 0ms sync
    assert cmd[cmd.index("-c:v") + 1] == "libx264"
    assert cmd[cmd.index("-c:a") + 1] == "aac"

    # Untrimmed soft-sub keeps instant lossless stream copy
    untrimmed = build_soft_sub_cmd(
        ffmpeg=Path("ffmpeg"),
        video_path=Path("in.mp4"),
        subtitle_path=Path("sub.ass"),
        output_path=Path("out.mp4"),
        video_info=info,
    )
    assert untrimmed[untrimmed.index("-c:v") + 1] == "copy"
    assert untrimmed[untrimmed.index("-c:a") + 1] == "copy"


def test_smooth_short_cues_merges_and_expands() -> None:
    # 1. Backchannel filler sandwiched by speech is dropped when drop_fillers=True
    with_filler = [
        SubtitleCue(1, 0.0, 2.0, "We saw a bubble.", "我们看到了泡沫。"),
        SubtitleCue(2, 2.1, 2.4, "Right.", "对。"),
        SubtitleCue(3, 2.5, 4.5, "And then it popped.", "然后它就破了。"),
    ]
    cleaned = smooth_short_cues(with_filler, drop_fillers=True)
    assert [c.source_text for c in cleaned] == ["We saw a bubble.", "And then it popped."]
    kept = smooth_short_cues(with_filler, drop_fillers=False)
    assert any("Right." in c.source_text for c in kept)

    # 2. Silence-padding expands an isolated short cue WITHOUT merging into a neighbor
    isolated = [
        SubtitleCue(1, 10.0, 10.45, "It's hard.", "这很难。"),
        SubtitleCue(2, 12.0, 14.0, "We don't know yet.", "我们还不知道。"),
    ]
    padded = smooth_short_cues(isolated)
    assert len(padded) == 2
    assert round(padded[0].end - padded[0].start, 3) >= 0.90
    assert padded[0].source_text == "It's hard."

    # 3. Strict CPL limit prevents merging into an overly long line even for a 0.3s cue
    too_long = [
        SubtitleCue(1, 1.0, 1.3, "At the start,", "一开始，"),
        SubtitleCue(2, 1.3, 3.5, "it is very hard to estimate within that wide range.", "在这个范围内很难估算。"),
    ]
    unmerged = smooth_short_cues(too_long, max_chars=52)
    assert len(unmerged) == 2
    assert unmerged[0].source_text == "At the start,"


def test_split_long_cues() -> None:
    cues = [
        SubtitleCue(
            1,
            0.0,
            4.0,
            "there's a mechanics to that, which means that people want to invest in it",
        )
    ]
    parts = split_long_cues(cues, max_chars=52)
    assert len(parts) == 2
    assert all(len(p.source_text) <= 52 for p in parts)
    assert parts[0].end <= parts[1].start
    assert parts[0].start == 0.0 and parts[-1].end == 4.0


def test_groq_subtitle_translator_payload_and_context(monkeypatch) -> None:
    captured = []

    class DummyResp:
        status_code = 200
        headers = {}

        def __init__(self, translations):
            self._t = translations

        def json(self):
            import json as _json
            return {"choices": [{"message": {"content": _json.dumps({"translations": self._t})}}]}

    def fake_post(self, url, headers=None, json=None, timeout=None):
        captured.append(json)
        items = __import__("json").loads(json["messages"][1]["content"])["items"]
        return DummyResp([f"译:{x}" for x in items])

    import requests
    monkeypatch.setattr(requests.Session, "post", fake_post)

    tr = GroqSubtitleTranslator(api_key="test-key", batch_size=2)
    out = tr.translate_texts(["Hello", "World", "Again"], "en", "zh-CN")
    assert out == ["译:Hello", "译:World", "译:Again"]
    assert len(captured) == 2
    assert captured[0]["reasoning_effort"] == "none"
    second_user = __import__("json").loads(captured[1]["messages"][1]["content"])
    assert len(second_user["context"]) == 2
    assert second_user["context"][0] == {"src": "Hello", "tgt": "译:Hello"}


def test_enforce_min_gap() -> None:
    cues = [
        SubtitleCue(1, 0.0, 3.74, "First cue"),
        SubtitleCue(2, 3.74, 7.40, "Second cue"),
        SubtitleCue(3, 7.40, 7.65, "Tiny"),
        SubtitleCue(4, 7.65, 9.00, "Fourth cue"),
    ]
    out = enforce_min_gap(cues, min_gap=0.04)
    assert out[0].end == 3.70
    assert out[1].start == 3.74
    assert out[1].end == 7.36
    # Tiny cue (duration <= 0.35) is preserved without shrinking below readability
    assert out[2].end == 7.65


def test_load_dotenv_file(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nTEST_AUTO_SUB_A="hello"\nexport TEST_AUTO_SUB_B=world\nTEST_AUTO_SUB_EXISTING=new\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_AUTO_SUB_A", raising=False)
    monkeypatch.delenv("TEST_AUTO_SUB_B", raising=False)
    monkeypatch.setenv("TEST_AUTO_SUB_EXISTING", "keep")

    loaded = load_dotenv_file(env_file)
    assert loaded == env_file
    import os
    assert os.environ["TEST_AUTO_SUB_A"] == "hello"
    assert os.environ["TEST_AUTO_SUB_B"] == "world"
    assert os.environ["TEST_AUTO_SUB_EXISTING"] == "keep"


def test_choose_split_points_silence_snap() -> None:
    assert choose_split_points(300.0, 600.0, []) == [(0.0, 300.0)]

    silences = [(580.0, 582.0), (1188.0, 1190.0)]
    pts = choose_split_points(1500.0, 600.0, silences)
    assert len(pts) == 3
    assert pts[0] == (0.0, 581.0)
    assert pts[1] == (581.0, 1189.0)
    assert pts[2] == (1189.0, 1500.0)

    # Without silences, splits cleanly at exact chunk_seconds
    pts_no_sil = choose_split_points(1500.0, 600.0, [])
    assert pts_no_sil == [(0.0, 600.0), (600.0, 1200.0), (1200.0, 1500.0)]


def test_parse_groq_verbose_json_alignment() -> None:
    payload = {
        "language": "English",
        "segments": [
            {"start": 0.0, "end": 2.5, "text": "Hello, world!"},
            {"start": 2.6, "end": 4.0, "text": "Great test."},
        ],
        "words": [
            {"word": "Hello", "start": 0.2, "end": 0.6},
            {"word": "world", "start": 0.8, "end": 1.4},
            {"word": "Great", "start": 2.7, "end": 3.0},
            {"word": "test", "start": 3.1, "end": 3.8},
        ],
    }
    lang, segs = parse_groq_verbose_json(payload, time_offset=10.0)
    assert lang == "en"
    assert len(segs) == 2
    assert segs[0].start == 10.0
    assert [w.word for w in segs[0].words] == ["Hello,", " world!"]
    assert segs[0].words[0].start == 10.2
    assert segs[1].words[1].word == " test."
    assert segs[1].words[1].end == 13.8


def test_parse_retry_after_seconds() -> None:
    import requests

    r1 = requests.Response()
    r1.status_code = 429
    r1.headers["Retry-After"] = "42"
    assert parse_retry_after_seconds(r1) == 42.0

    r2 = requests.Response()
    r2.status_code = 429
    r2._content = b'{"error":{"message":"Rate limit reached. Please try again in 12m34.5s."}}'
    assert parse_retry_after_seconds(r2) == 754.5


def test_build_burn_filter_cover_modes() -> None:
    info = VideoInfo(width=1288, height=948, duration=10.0, fps=60.0, video_codec="h264", audio_codec="aac")

    flag, expr = build_burn_filter(info, "/tmp/sub.ass", cover=None)
    assert flag == "-vf" and expr == "ass=/tmp/sub.ass"

    flag_s, expr_s = build_burn_filter(info, "/tmp/sub.ass", cover=CoverConfig(style="solid", top=0.70, bottom=1.0))
    assert flag_s == "-vf"
    assert "drawbox=x=0:y=664:w=1288:h=284:color=black@1.00:t=fill" in expr_s
    assert "ass=/tmp/sub.ass" in expr_s

    flag_f, expr_f = build_burn_filter(
        info,
        "/tmp/sub.ass",
        cover=CoverConfig(style="frosted", top=0.695, bottom=1.0, blur=45, opacity=0.72),
    )
    assert flag_f == "-filter_complex"
    assert "boxblur=45:2:22:2" in expr_f
    assert "color=black@0.72:t=fill" in expr_f
    assert "[vout]" in expr_f

    # Small band height clamps boxblur radius safely
    small = VideoInfo(width=320, height=100, duration=5.0, fps=30.0, video_codec="h264", audio_codec="aac")
    flag_sm, expr_sm = build_burn_filter(small, "/tmp/sub.ass", cover=CoverConfig(style="frosted", top=0.80, bottom=1.0, blur=80))
    assert flag_sm == "-filter_complex"
    assert "boxblur=9:2:4:2" in expr_sm


def test_sanitize_cues_strips_all_caps_speaker_tags() -> None:
    cues = [
        SubtitleCue(1, 0.0, 1.0, "MS. I guess when you see earnings."),
        SubtitleCue(2, 1.0, 1.5, "MS."),
        SubtitleCue(3, 1.5, 3.0, "Ms. Quick asked Mr. Buffett."),
        SubtitleCue(4, 3.0, 4.0, "SPEAKER 1: Hello world."),
    ]
    out = sanitize_cues(cues)
    assert len(out) == 3
    assert [c.index for c in out] == [1, 2, 3]
    assert out[0].source_text == "I guess when you see earnings."
    assert out[1].source_text == "Ms. Quick asked Mr. Buffett."
    assert out[2].source_text == "Hello world."
