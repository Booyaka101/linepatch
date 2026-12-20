"""Tests for word alignment, pause detection, and <=24s context window slicing."""

from __future__ import annotations

import builtins
from dataclasses import dataclass

import numpy as np
import pytest

from linepatch import align as align_mod
from linepatch.align import (
    PauseSpan,
    Qwen3ForcedAlignerAdapter,
    WordToken,
    compute_context_window,
    detect_pauses,
    find_words_for_phrase,
    refine_word_timestamps,
    register_forced_aligner,
    resolve_aligner_backend,
    resolve_qwen3_language,
    transcribe_audio,
)
from linepatch.exceptions import SpanTooLongError, TranscriptionError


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


@dataclass
class _FakeQwenWord:
    text: str
    start_time: float
    end_time: float


def test_qwen3_language_and_aligner_backend_resolution():
    assert resolve_qwen3_language(None) == "English"
    assert resolve_qwen3_language("en-US") == "English"
    assert resolve_qwen3_language("fr") == "French"
    assert resolve_qwen3_language("zh-CN") == "Chinese"
    assert resolve_qwen3_language("Spanish") == "Spanish"

    assert resolve_aligner_backend(None, use_whisperx=False) == "none"
    assert resolve_aligner_backend(None, use_whisperx=True) == "whisperx"
    assert resolve_aligner_backend("qwen3", use_whisperx=False) == "qwen3"
    assert resolve_aligner_backend("none", use_whisperx=True) == "none"
    with pytest.raises(ValueError, match="Unknown forced aligner"):
        resolve_aligner_backend("nonexistent")


def test_qwen3_missing_dependency_raises_helpful_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "qwen_asr" or name.startswith("qwen_asr."):
            raise ImportError("No module named 'qwen_asr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(TranscriptionError, match="qwen-asr") as exc_info:
        align_mod._load_qwen3_aligner("cpu")
    assert "linepatch[qwen3]" in (exc_info.value.hint or "")


def test_qwen3_adapter_snaps_boundaries_chunks_long_audio_and_rejects_outliers(monkeypatch):
    sr = 16000
    # 50 seconds spans 2 chunks under the 40s chunk cap.
    words = _make_words(80, step=0.60, word_dur=0.35)
    mono_16k = np.zeros(int(50.0 * sr), dtype=np.float32)

    class FakeQwenModel:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def align(self, *, audio, text, language):
            seg, sample_rate = audio
            assert sample_rate == sr
            assert language == "English"
            self.calls.append(seg.size / float(sample_rate))
            tokens = text.split()
            out = []
            # Shift every word +0.05s tightly within max_shift_sec except word0 (+4.0s outlier).
            cursor = 0.55
            for idx, tok in enumerate(tokens):
                if tok == "word0":
                    out.append(_FakeQwenWord(tok, cursor + 4.0, cursor + 4.35))
                else:
                    out.append(_FakeQwenWord(tok, cursor + 0.05, cursor + 0.38))
                cursor += 0.60
            return [out]

    fake = FakeQwenModel()
    monkeypatch.setattr(align_mod, "_load_qwen3_aligner", lambda device, model_id=align_mod.QWEN3_MODEL_ID: (fake, "cpu"))

    adapter = Qwen3ForcedAlignerAdapter()
    refined = adapter.align_words(words, mono_16k, language="en", device="cpu")

    assert len(fake.calls) == 2
    assert len(refined) == len(words)
    # word0 had a 4.0s outlier shift so it kept its original start.
    assert refined[0].start == pytest.approx(words[0].start, abs=1e-4)
    # Subsequent words snapped cleanly and remained strictly monotonic.
    assert any(abs(r.start - o.start) > 0.01 for r, o in zip(refined[1:], words[1:]))
    for prev_w, next_w in zip(refined, refined[1:]):
        assert prev_w.start <= prev_w.end <= next_w.start


def test_pluggable_aligner_registry_and_cuda_eviction(monkeypatch):
    sr = 16000
    audio = np.zeros((1, sr * 2), dtype=np.float32)
    base_words = [WordToken(0, "hello", 0.2, 0.6, 0.9), WordToken(1, "world", 0.8, 1.3, 0.9)]

    class CustomDummyAligner:
        name = "dummy_test"

        def align_words(self, words, mono_16k, *, language, device):
            return [
                WordToken(w.index, w.text, w.start + 0.02, w.end - 0.02, w.probability)
                for w in words
            ]

    register_forced_aligner("dummy_test", CustomDummyAligner())
    try:
        monkeypatch.setattr(
            align_mod,
            "_run_faster_whisper",
            lambda *a, **k: (base_words, "en", 0.99, "faster-whisper:small:cpu", None),
        )
        tr = transcribe_audio(audio, sr, aligner="dummy_test")
        assert tr.backend == "faster-whisper:small:cpu+dummy_test"
        assert tr.words[0].start == pytest.approx(0.22, abs=1e-4)
        assert tr.words[1].end == pytest.approx(1.28, abs=1e-4)

        direct = refine_word_timestamps(base_words, audio[0], aligner="dummy_test", language="en", device="cpu")
        assert direct[0].start == pytest.approx(0.22, abs=1e-4)
    finally:
        align_mod._FORCED_ALIGNER_REGISTRY.pop("dummy_test", None)

    # Cached CUDA Qwen3 aligner is released alongside Whisper CUDA models before AuK loads.
    align_mod._MODEL_CACHE[("qwen3", "cuda", align_mod.QWEN3_MODEL_ID)] = object()
    align_mod._MODEL_CACHE[("qwen3", "cpu", align_mod.QWEN3_MODEL_ID)] = object()
    try:
        evicted = align_mod.release_whisper_cuda_models()
        assert evicted >= 1
        assert ("qwen3", "cuda", align_mod.QWEN3_MODEL_ID) not in align_mod._MODEL_CACHE
        assert ("qwen3", "cpu", align_mod.QWEN3_MODEL_ID) in align_mod._MODEL_CACHE
    finally:
        align_mod._MODEL_CACHE.pop(("qwen3", "cuda", align_mod.QWEN3_MODEL_ID), None)
        align_mod._MODEL_CACHE.pop(("qwen3", "cpu", align_mod.QWEN3_MODEL_ID), None)
