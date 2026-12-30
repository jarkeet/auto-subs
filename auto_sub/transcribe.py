"""Speech transcription (faster-whisper) and readable cue segmentation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

SENTENCE_END_RE = re.compile(r"[.?!。？！]+[\"'”’\)]*$")
CLAUSE_END_RE = re.compile(r"[,;:，；：]+[\"'”’\)]*$")
MULTISPACE_RE = re.compile(r"\s+")
HALLUCINATED_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:(?:MS|MR|MRS)\.(?:\s+|$)|(?:SPEAKER|HOST|INTERVIEWER|REPORTER)\s*\d*:\s*)+"
)


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class RawSegment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class SubtitleCue:
    index: int
    start: float
    end: float
    source_text: str
    translated_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SubtitleCue":
        return cls(
            index=int(data["index"]),
            start=float(data["start"]),
            end=float(data["end"]),
            source_text=str(data["source_text"]),
            translated_text=str(data.get("translated_text", "")),
        )


def _clean_text(text: str) -> str:
    text = MULTISPACE_RE.sub(" ", text).strip()
    # Fix stray spaces before standard punctuation
    text = re.sub(r"\s+([,.?!;:，。？！；：])", r"\1", text)
    return text


def _join_tokens(words: list[Word]) -> str:
    """Join faster-whisper word tokens cleanly (tokens usually carry leading spaces)."""
    if not words:
        return ""
    raw = "".join(w.word for w in words)
    # Fallback in case tokens have no leading whitespace at all (space-delimited languages)
    if " " not in raw and len(words) > 1 and all(w.word.isascii() for w in words):
        raw = " ".join(w.word.strip() for w in words)
    return _clean_text(raw)


def _is_cjk_heavy(text: str) -> bool:
    if not text:
        return False
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(text) > 0.35


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def transcribe_audio(
    wav_path: Path,
    model_size: str = "small",
    language: str | None = None,
    compute_type: str = "int8",
    cpu_threads: int = 4,
    beam_size: int = 5,
    total_duration: float | None = None,
    progress_cb=None,
    stop_event=None,
) -> tuple[str, list[RawSegment]]:
    """Transcribe a 16kHz mono WAV file using faster-whisper with word timestamps."""
    from faster_whisper import WhisperModel
    from .media import TaskCancelledError

    if stop_event is not None and stop_event.is_set():
        raise TaskCancelledError("任务已被用户停止")

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )
    segments_gen, info = model.transcribe(
        str(wav_path),
        language=language,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        word_timestamps=True,
        beam_size=beam_size,
        condition_on_previous_text=False,
    )

    duration = total_duration if (total_duration and total_duration > 0) else getattr(info, "duration", None)
    total_sec = round(float(duration), 1) if duration and duration > 0 else None
    last_sec = 0.0

    raw_segments: list[RawSegment] = []
    with tqdm(
        total=total_sec,
        unit="s",
        desc="[2/5] 本地转录",
        dynamic_ncols=True,
    ) as pbar:
        for seg in segments_gen:
            if stop_event is not None and stop_event.is_set():
                raise TaskCancelledError("任务已被用户停止")
            words = [
                Word(
                    start=float(w.start),
                    end=float(w.end),
                    word=w.word,
                    probability=float(getattr(w, "probability", 1.0)),
                )
                for w in (seg.words or [])
            ]
            text = _clean_text(seg.text)
            if text:
                raw_segments.append(
                    RawSegment(
                        start=float(seg.start),
                        end=float(seg.end),
                        text=text,
                        words=words,
                    )
                )
            seg_end = float(seg.end)
            if total_sec is not None:
                seg_end = min(seg_end, total_sec)
            delta = seg_end - last_sec
            if delta > 0:
                pbar.update(round(delta, 2))
                last_sec = seg_end
            status = f"片段={len(raw_segments)} | {_fmt_mmss(seg.end)}"
            pbar.set_postfix_str(status)
            if progress_cb is not None:
                progress_cb(seg_end, total_sec, status)
        if total_sec is not None and last_sec < total_sec:
            pbar.update(round(total_sec - last_sec, 2))
            if progress_cb is not None:
                progress_cb(total_sec, total_sec, f"片段={len(raw_segments)}")

    detected_lang = str(info.language or "en")
    return detected_lang, raw_segments


def _raw_segments_to_words(raw_segments: list[RawSegment]) -> list[Word]:
    words: list[Word] = []
    for seg in raw_segments:
        if seg.words:
            for w in seg.words:
                if w.word and w.word.strip():
                    words.append(
                        Word(
                            start=max(0.0, float(w.start)),
                            end=max(float(w.start), float(w.end)),
                            word=w.word,
                            probability=w.probability,
                        )
                    )
        else:
            # Synthesize approximate word timings when word_timestamps are absent
            tokens = seg.text.split()
            if not tokens:
                continue
            total_dur = max(0.4, seg.end - seg.start)
            step = total_dur / len(tokens)
            for i, tok in enumerate(tokens):
                prefix = "" if i == 0 else " "
                words.append(
                    Word(
                        start=seg.start + i * step,
                        end=seg.start + (i + 1) * step,
                        word=f"{prefix}{tok}",
                    )
                )
    return words


def segment_cues(
    raw_segments: list[RawSegment],
    max_chars: int = 52,
    max_words: int = 11,
    max_duration: float = 5.0,
    min_duration: float = 0.85,
) -> list[SubtitleCue]:
    """Segment transcribed segments/words into readable, well-timed subtitle cues."""
    words = _raw_segments_to_words(raw_segments)
    if not words:
        return []

    sample_text = " ".join(s.text for s in raw_segments[:5])
    cjk_mode = _is_cjk_heavy(sample_text)
    effective_max_chars = 26 if cjk_mode else max_chars
    effective_max_words = 26 if cjk_mode else max_words

    groups: list[list[Word]] = []
    current: list[Word] = []

    for idx, w in enumerate(words):
        if not current:
            current.append(w)
            continue

        prev = current[-1]
        gap = max(0.0, w.start - prev.end)
        prev_tok = prev.word.strip()

        candidate_text = _join_tokens(current + [w])
        candidate_dur = w.end - current[0].start
        cur_text = _join_tokens(current)
        cur_dur = prev.end - current[0].start

        should_split = False
        # 1. Hard split on sentence-ending punctuation
        if SENTENCE_END_RE.search(prev_tok) and (len(current) >= 2 or cur_dur >= 0.5):
            should_split = True
        # 2. Split on noticeable pause
        elif gap >= 0.45 and (len(current) >= 2 or cur_dur >= 0.4):
            should_split = True
        # 3. Split on clause punctuation once cue is reasonably filled
        elif CLAUSE_END_RE.search(prev_tok) and (
            len(cur_text) >= int(effective_max_chars * 0.45)
            or cur_dur >= max_duration * 0.45
        ):
            should_split = True
        # 4. Split on length / word-count / duration caps
        elif (
            len(candidate_text) > effective_max_chars
            or (not cjk_mode and len(current) + 1 > effective_max_words)
            or candidate_dur > max_duration
        ):
            should_split = True

        if should_split:
            groups.append(current)
            current = [w]
        else:
            current.append(w)

    if current:
        groups.append(current)

    # Merge tiny trailing orphan fragments (1-2 short words, < 0.7s) when safe
    merged: list[list[Word]] = []
    for grp in groups:
        grp_text = _join_tokens(grp)
        grp_dur = grp[-1].end - grp[0].start
        if (
            merged
            and len(grp) <= 2
            and grp_dur < 0.7
            and grp[0].start - merged[-1][-1].end < 0.5
        ):
            prev_text = _join_tokens(merged[-1])
            combined_text = _join_tokens(merged[-1] + grp)
            combined_dur = grp[-1].end - merged[-1][0].start
            if (
                not SENTENCE_END_RE.search(prev_text)
                and len(combined_text) <= effective_max_chars + 16
                and combined_dur <= max_duration + 1.2
            ):
                merged[-1].extend(grp)
                continue
        if grp_text:
            merged.append(grp)

    cues: list[SubtitleCue] = []
    for grp in merged:
        text = _join_tokens(grp)
        if not text:
            continue
        start = max(0.0, grp[0].start)
        end = max(start + 0.4, grp[-1].end)
        cues.append(SubtitleCue(index=len(cues) + 1, start=start, end=end, source_text=text))

    # Guarantee strictly non-overlapping monotonic timestamps and sensible min duration
    for i, cue in enumerate(cues):
        next_start = cues[i + 1].start if i + 1 < len(cues) else None
        if cue.end - cue.start < min_duration:
            target_end = cue.start + min_duration
            if next_start is not None:
                target_end = min(target_end, next_start)
            cue.end = max(cue.start + 0.25, target_end)

        if next_start is not None and cue.end > next_start:
            # Split overlap fairly at midpoint if needed, keeping monotonic order
            if next_start >= cue.start + 0.2:
                cue.end = next_start
            else:
                mid = (cue.end + next_start) / 2.0
                cue.end = mid
                cues[i + 1].start = mid

    # Final index normalization and speaker-tag hallucination cleanup
    return sanitize_cues(cues)


def enforce_min_gap(
    cues: list[SubtitleCue],
    min_gap: float = 0.04,
) -> list[SubtitleCue]:
    """Ensure a small non-zero gap between consecutive cues to avoid player drops."""
    if len(cues) < 2:
        return cues

    out = list(cues)
    for i in range(len(out) - 1):
        cur = out[i]
        nxt = out[i + 1]
        if cur.end > nxt.start - min_gap and (cur.end - cur.start) > 0.35:
            out[i] = SubtitleCue(
                index=cur.index,
                start=cur.start,
                end=max(cur.start + 0.25, round(nxt.start - min_gap, 3)),
                source_text=cur.source_text,
                translated_text=cur.translated_text,
            )
    return out


def parse_timestamp(value: str) -> float:
    """Parse `HH:MM:SS(.mmm)`, `MM:SS(.mmm)`, or seconds into non-negative float seconds."""
    raw = (value or "").strip()
    if not raw:
        raise ValueError("Empty timestamp")

    parts = raw.split(":")
    try:
        if len(parts) == 1:
            secs = float(parts[0])
        elif len(parts) == 2:
            mins = int(parts[0])
            sec = float(parts[1])
            if mins < 0 or sec < 0:
                raise ValueError
            secs = mins * 60.0 + sec
        elif len(parts) == 3:
            hrs = int(parts[0])
            mins = int(parts[1])
            sec = float(parts[2])
            if hrs < 0 or mins < 0 or sec < 0:
                raise ValueError
            secs = hrs * 3600.0 + mins * 60.0 + sec
        else:
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            f"无效的时间格式 '{value}'，请使用 HH:MM:SS、MM:SS 或秒数"
        ) from exc

    if secs < 0:
        raise ValueError(f"时间不能为负数: '{value}'")
    return secs


def format_timestamp_tag(seconds: float) -> str:
    """Format seconds as compact `HHMMSS` string for clip filenames."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}{mins:02d}{secs:02d}"


def _join_translated(first: str, second: str) -> str:
    a = (first or "").strip()
    b = (second or "").strip()
    if not a:
        return b
    if not b:
        return a
    if _is_cjk_heavy(a) and a[-1] in "，。！？；：、":
        return f"{a}{b}"
    return f"{a} {b}"


_FILLER_TOKENS = {
    "yeah",
    "yes",
    "yep",
    "right",
    "ok",
    "okay",
    "sure",
    "uh",
    "um",
    "uh-huh",
    "mm-hmm",
    "hmm",
    "mhm",
    "no",
    "nope",
    "oh",
    "ah",
}
_SPLIT_CONJUNCTIONS = (
    " and ",
    " but ",
    " or ",
    " because ",
    " which ",
    " that ",
    " when ",
    " while ",
    " so ",
)


def _is_pure_filler(text: str) -> bool:
    tokens = [re.sub(r"^[^a-zA-Z0-9-]+|[^a-zA-Z0-9-]+$", "", t).lower() for t in text.split()]
    tokens = [t for t in tokens if t]
    return bool(tokens) and len(tokens) <= 2 and all(t in _FILLER_TOKENS for t in tokens)


def _sentence_end_count(text: str) -> int:
    return len(re.findall(r"[.?!。？！]+", text))


def _find_best_split_index(text: str) -> int | None:
    """Pick the most natural split character index near the midpoint of a long cue."""
    n = len(text)
    if n < 16:
        return None
    mid = n / 2.0
    lo = max(6, int(n * 0.25))
    hi = min(n - 6, int(n * 0.75))

    def best_match(pattern: str, after_match: bool = True) -> int | None:
        best: int | None = None
        best_dist = float("inf")
        for m in re.finditer(pattern, text):
            pos = m.end() if after_match else m.start()
            if lo <= pos <= hi:
                dist = abs(pos - mid)
                if dist < best_dist:
                    best_dist = dist
                    best = pos
        return best

    # 1. Sentence-ending punctuation
    idx = best_match(r"[.?!。？！]+\s+", after_match=True)
    if idx is not None:
        return idx
    # 2. Clause punctuation
    idx = best_match(r"[,;:，；：]+\s+", after_match=True)
    if idx is not None:
        return idx
    # 3. Conjunction boundary (split BEFORE conjunction)
    best_conj: int | None = None
    best_dist = float("inf")
    low_text = text.lower()
    for conj in _SPLIT_CONJUNCTIONS:
        start_search = lo
        while True:
            pos = low_text.find(conj, start_search, hi)
            if pos == -1:
                break
            dist = abs(pos - mid)
            if dist < best_dist:
                best_dist = dist
                best_conj = pos + 1  # split right after the leading space
            start_search = pos + 1
    if best_conj is not None:
        return best_conj
    # 4. Nearest whitespace
    return best_match(r"\s+", after_match=True)


def split_long_cues(
    cues: list[SubtitleCue],
    max_chars: int = 52,
    min_gap: float = 0.04,
) -> list[SubtitleCue]:
    """Recursively split untranslated cues exceeding `max_chars` near natural clause boundaries."""
    if not cues:
        return []

    out: list[SubtitleCue] = []

    def _split_one(cue: SubtitleCue) -> list[SubtitleCue]:
        text = _clean_text(cue.source_text)
        if cue.translated_text or _is_cjk_heavy(text) or len(text) <= max_chars:
            return [
                SubtitleCue(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    source_text=text,
                    translated_text=cue.translated_text,
                )
            ]
        split_idx = _find_best_split_index(text)
        if split_idx is None:
            return [
                SubtitleCue(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    source_text=text,
                    translated_text="",
                )
            ]
        left_text = _clean_text(text[:split_idx])
        right_text = _clean_text(text[split_idx:])
        if not left_text or not right_text or len(left_text) < 4 or len(right_text) < 4:
            return [
                SubtitleCue(
                    index=cue.index,
                    start=cue.start,
                    end=cue.end,
                    source_text=text,
                    translated_text="",
                )
            ]
        dur = max(0.5, cue.end - cue.start)
        ratio = len(left_text) / (len(left_text) + len(right_text))
        ratio = max(0.25, min(0.75, ratio))
        mid_t = round(cue.start + dur * ratio, 3)
        left_cue = SubtitleCue(index=0, start=cue.start, end=mid_t, source_text=left_text)
        right_cue = SubtitleCue(index=0, start=mid_t, end=cue.end, source_text=right_text)
        return _split_one(left_cue) + _split_one(right_cue)

    for cue in cues:
        out.extend(_split_one(cue))

    out = enforce_min_gap(out, min_gap=min_gap)
    for idx, cue in enumerate(out, start=1):
        cue.index = idx
    return out


def smooth_short_cues(
    cues: list[SubtitleCue],
    min_duration: float = 0.90,
    merge_threshold: float = 0.55,
    max_chars: int = 52,
    max_zh_chars: int = 22,
    max_duration: float = 5.0,
    min_gap: float = 0.04,
    drop_fillers: bool = True,
) -> list[SubtitleCue]:
    """Smooth short cues using Netflix/BBC/VideoCaptioner priority:
    1. Filter ultra-short pure backchannel fillers when sandwiched by speech.
    2. Borrow adjacent silence (padding/time-bleed) without inflating text length.
    3. Merge remaining < merge_threshold cues ONLY within strict single-line CPL limits.
    4. Enforce a clean non-zero gap between consecutive cues.
    """
    if not cues:
        return []

    work = [
        SubtitleCue(
            index=c.index,
            start=c.start,
            end=c.end,
            source_text=_clean_text(c.source_text),
            translated_text=c.translated_text,
        )
        for c in cues
        if _clean_text(c.source_text)
    ]

    # Pass 1: filter ultra-short pure conversational fillers sandwiched by speech
    if drop_fillers and len(work) > 1:
        kept: list[SubtitleCue] = []
        for i, cur in enumerate(work):
            dur = cur.end - cur.start
            if dur < merge_threshold and _is_pure_filler(cur.source_text):
                gap_prev = (cur.start - work[i - 1].end) if i > 0 else float("inf")
                gap_next = (work[i + 1].start - cur.end) if (i + 1 < len(work)) else float("inf")
                if gap_prev < 0.5 or gap_next < 0.5:
                    continue
            kept.append(cur)
        work = kept

    # Pass 2: borrow adjacent silence FIRST (never bloat subtitle text when silence exists)
    for i, cur in enumerate(work):
        dur = cur.end - cur.start
        if dur >= min_duration:
            continue
        next_limit = (work[i + 1].start - min_gap) if (i + 1 < len(work)) else float("inf")
        target_end = min(cur.start + min_duration, next_limit, cur.end + 0.60)
        if target_end > cur.end:
            cur.end = round(target_end, 3)

        dur = cur.end - cur.start
        if dur < min_duration:
            prev_limit = (work[i - 1].end + min_gap) if (i > 0) else 0.0
            earliest = max(0.0, prev_limit, cur.end - min_duration, cur.start - 0.15)
            if earliest < cur.start:
                cur.start = round(earliest, 3)

    # Pass 3: strict CPL-bounded merge ONLY for cues still < merge_threshold
    changed = True
    while changed and len(work) > 1:
        changed = False
        for i, cur in enumerate(work):
            if cur.end - cur.start >= merge_threshold:
                continue

            candidates: list[tuple[float, str]] = []
            for direction, neighbor in (
                ("prev", work[i - 1] if i > 0 else None),
                ("next", work[i + 1] if i + 1 < len(work) else None),
            ):
                if neighbor is None:
                    continue
                first, second = (neighbor, cur) if direction == "prev" else (cur, neighbor)
                gap = max(0.0, second.start - first.end)
                if gap > 0.45:
                    continue
                merged_src = _clean_text(f"{first.source_text} {second.source_text}")
                merged_zh = _join_translated(first.translated_text, second.translated_text)
                merged_dur = max(first.end, second.end) - first.start
                if len(merged_src) > max_chars:
                    continue
                if (first.translated_text or second.translated_text) and len(merged_zh) > max_zh_chars:
                    continue
                if merged_dur > max_duration:
                    continue
                if _sentence_end_count(merged_src) > 2:
                    continue
                candidates.append((gap, direction))

            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0])
            direction = candidates[0][1]
            if direction == "prev":
                prev = work[i - 1]
                work[i - 1] = SubtitleCue(
                    index=prev.index,
                    start=prev.start,
                    end=max(prev.end, cur.end),
                    source_text=_clean_text(f"{prev.source_text} {cur.source_text}"),
                    translated_text=_join_translated(prev.translated_text, cur.translated_text),
                )
                del work[i]
            else:
                nxt = work[i + 1]
                work[i] = SubtitleCue(
                    index=cur.index,
                    start=cur.start,
                    end=max(cur.end, nxt.end),
                    source_text=_clean_text(f"{cur.source_text} {nxt.source_text}"),
                    translated_text=_join_translated(cur.translated_text, nxt.translated_text),
                )
                del work[i + 1]
            changed = True
            break

    work = enforce_min_gap(work, min_gap=min_gap)
    for idx, cue in enumerate(work, start=1):
        cue.index = idx
    return work


def slice_cues(
    cues: list[SubtitleCue],
    start_sec: float = 0.0,
    end_sec: float | None = None,
    min_overlap: float = 0.05,
    max_chars: int = 52,
    drop_fillers: bool = True,
) -> list[SubtitleCue]:
    """Keep cues overlapping `[start_sec, end_sec]`, rebase times to 0, smooth shorts, re-index."""
    s0 = max(0.0, float(start_sec))
    e0 = float(end_sec) if end_sec is not None else None
    clip_dur = (e0 - s0) if e0 is not None else None

    sliced: list[SubtitleCue] = []
    for cue in cues:
        ov_start = max(cue.start, s0)
        ov_end = min(cue.end, e0) if e0 is not None else cue.end
        if ov_end - ov_start < min_overlap:
            continue
        new_start = max(0.0, ov_start - s0)
        new_end = ov_end - s0
        if clip_dur is not None:
            new_end = min(new_end, clip_dur)
        if new_end <= new_start:
            continue
        sliced.append(
            SubtitleCue(
                index=len(sliced) + 1,
                start=round(new_start, 3),
                end=round(new_end, 3),
                source_text=cue.source_text,
                translated_text=cue.translated_text,
            )
        )
    return smooth_short_cues(sliced, max_chars=max_chars, drop_fillers=drop_fillers)


def sanitize_cues(
    cues: list[SubtitleCue],
    max_chars: int = 52,
    drop_fillers: bool = True,
) -> list[SubtitleCue]:
    """Strip spurious ALL-CAPS transcript speaker tags (e.g. `MS.`), drop empties, smooth shorts, re-index."""
    cleaned: list[SubtitleCue] = []
    for cue in cues:
        text = HALLUCINATED_SPEAKER_PREFIX_RE.sub("", cue.source_text).strip()
        text = _clean_text(text)
        if not text:
            continue
        cleaned.append(
            SubtitleCue(
                index=len(cleaned) + 1,
                start=cue.start,
                end=cue.end,
                source_text=text,
                translated_text=cue.translated_text,
            )
        )
    return smooth_short_cues(cleaned, max_chars=max_chars, drop_fillers=drop_fillers)
