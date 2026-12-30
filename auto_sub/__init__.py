"""Automated bilingual (Chinese + English) video subtitle generator."""

from .subtitle import write_bilingual_ass, write_srt
from .transcribe import RawSegment, SubtitleCue, Word, segment_cues, transcribe_audio
from .translate import translate_cues

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Word",
    "RawSegment",
    "SubtitleCue",
    "transcribe_audio",
    "segment_cues",
    "translate_cues",
    "write_srt",
    "write_bilingual_ass",
]
