"""Tests for word alignment, pause detection, and <=24s context window slicing."""

from __future__ import annotations

import numpy as np
import pytest

from linepatch.align import (
    PauseSpan,
    WordToken,
    compute_context_window,
    detect_pauses,
    find_words_for_phrase,
)
from linepatch.exceptions import SpanTooLongError


def _make_words(count: int, step: float = 0.55, word_dur: float = 0.35) -> list[WordToken]:
    tokens = []
    for i in range(count):
        s = 0.2 + i * step
        tokens.append(WordToken(index=i, text=f"word{i}", start=s, end=s + word_dur, probability=0.95))
    return tokens


def test_context_window_respects_24s_limit_and_snaps_to_pauses():
    sr = 16000
    total_sec = 45.0
    audio = np.zeros((2, int(total_sec * sr)), dtype=np.float32)
    words = _make_words(75, step=0.55, word_dur=0.35)
    # Put real speech-level energy inside words and silence in gaps.
    rng = np.random.default_rng(12)
    for w in words:
        s, e = int(w.start * sr), int(w.end * sr)
        audio[:, s:e] = rng.normal(0, 0.08, size=(2, e - s)).astype(np.float32)

    pauses = detect_pauses(words, audio, sr)
    assert len(pauses) > 10

    ctx = compute_context_window(words, pauses, audio, sr, total_sec, 35, 36)
    assert 0.0 <= ctx.slice_start <= ctx.span_start <= ctx.span_end <= ctx.slice_end <= total_sec
    assert ctx.slice_duration <= 24.0
    assert ctx.word_count == 2
    assert not ctx.needs_phrase_split


def test_span_over_24s_raises_with_split_suggestions():
    sr = 16000
    total_sec = 40.0
    audio = np.zeros((1, int(total_sec * sr)), dtype=np.float32)
    words = _make_words(60, step=0.60, word_dur=0.35)
    pauses = [PauseSpan(start=w.end, end=words[i + 1].start, duration=0.25, center=w.end + 0.125) for i, w in enumerate(words[:-1])]

    with pytest.raises(SpanTooLongError) as exc_info:
        compute_context_window(words, pauses, audio, sr, total_sec, 0, 50)

    suggestions = exc_info.value.details["split_suggestions"]
    assert len(suggestions) >= 2
    assert all(chunk["duration_sec"] <= 24.0 for chunk in suggestions)


def test_find_words_for_phrase_matches_case_and_punctuation():
    words = [
        WordToken(0, "Join", 0.1, 0.4),
        WordToken(1, "us", 0.45, 0.65),
        WordToken(2, "next", 0.7, 0.95),
        WordToken(3, "Tuesday,", 1.0, 1.45),
        WordToken(4, "at", 1.55, 1.7),
        WordToken(5, "noon.", 1.75, 2.1),
    ]
    assert find_words_for_phrase(words, "Tuesday") == (3, 3)
    assert find_words_for_phrase(words, "next tuesday") == (2, 3)
    with pytest.raises(ValueError):
        find_words_for_phrase(words, "Friday")
