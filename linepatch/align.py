"""Word-level ASR alignment, pause detection, and <=24s silence-padded context slicing."""

from __future__ import annotations

import difflib
import gc
import logging
import math
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

import numpy as np

from linepatch.exceptions import SpanTooLongError, TranscriptionError
from linepatch.media import load_audio_file, resample_audio


logger = logging.getLogger(__name__)

MAX_CONTEXT_WINDOW_SEC = 24.0
DEFAULT_TARGET_PAD_SEC = 6.0
MAX_RECOMMENDED_WORDS = 10
WHISPER_SAMPLE_RATE = 16000

AlignerBackend = Literal["none", "whisperx", "qwen3"]
ALIGNER_BACKENDS: tuple[str, ...] = ("none", "whisperx", "qwen3")
QWEN3_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
QWEN3_CHUNK_SECONDS = 40.0
QWEN3_PAD_SECONDS = 0.5
QWEN3_MAX_SHIFT_SEC = 2.0

# Matches readalign's language resolution contract for Qwen3-ForcedAligner-0.6B (Apache-2.0).
QWEN3_LANGUAGE_MAP: dict[str, str] = {
    "en": "English",
    "eng": "English",
    "english": "English",
    "zh": "Chinese",
    "zho": "Chinese",
    "chi": "Chinese",
    "cmn": "Chinese",
    "chinese": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "fr": "French",
    "fra": "French",
    "fre": "French",
    "french": "French",
    "de": "German",
    "deu": "German",
    "ger": "German",
    "german": "German",
    "it": "Italian",
    "ita": "Italian",
    "italian": "Italian",
    "ja": "Japanese",
    "jpn": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kor": "Korean",
    "korean": "Korean",
    "pt": "Portuguese",
    "por": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "rus": "Russian",
    "russian": "Russian",
    "es": "Spanish",
    "spa": "Spanish",
    "spanish": "Spanish",
}

_WORD_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)
_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
_DLL_DIRS_REGISTERED = False


@dataclass(frozen=True)
class WordToken:
    index: int
    text: str
    start: float
    end: float
    probability: float = 1.0

    @property
    def clean_text(self) -> str:
        return _WORD_NORM_RE.sub("", self.text).lower()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PauseSpan:
    start: float
    end: float
    duration: float
    center: float
    rms_db: float = -60.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptResult:
    language: str
    language_probability: float
    text: str
    words: list[WordToken]
    pauses: list[PauseSpan]
    backend: str
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
            "pauses": [p.to_dict() for p in self.pauses],
            "backend": self.backend,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class ContextWindow:
    slice_start: float
    slice_end: float
    span_start: float
    span_end: float
    edit_start_in_slice: float
    edit_end_in_slice: float
    selected_words: list[WordToken]
    prefix_words: list[WordToken]
    suffix_words: list[WordToken]
    selected_text: str
    context_transcript: str
    pre_pause_available: float
    post_pause_available: float
    word_count: int
    exceeds_word_guideline: bool
    needs_phrase_split: bool
    split_suggestions: list[dict[str, Any]]

    @property
    def slice_duration(self) -> float:
        return self.slice_end - self.slice_start

    @property
    def span_duration(self) -> float:
        return self.span_end - self.span_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_start": round(self.slice_start, 4),
            "slice_end": round(self.slice_end, 4),
            "slice_duration": round(self.slice_duration, 4),
            "span_start": round(self.span_start, 4),
            "span_end": round(self.span_end, 4),
            "span_duration": round(self.span_duration, 4),
            "edit_start_in_slice": round(self.edit_start_in_slice, 4),
            "edit_end_in_slice": round(self.edit_end_in_slice, 4),
            "selected_text": self.selected_text,
            "context_transcript": self.context_transcript,
            "pre_pause_available": round(self.pre_pause_available, 4),
            "post_pause_available": round(self.post_pause_available, 4),
            "word_count": self.word_count,
            "exceeds_word_guideline": self.exceeds_word_guideline,
            "needs_phrase_split": self.needs_phrase_split,
            "split_suggestions": self.split_suggestions,
            "selected_word_indices": [w.index for w in self.selected_words],
        }


def _register_torch_cuda_dlls() -> None:
    """Expose torch/lib CUDA DLLs on Windows so ctranslate2 finds cublas/cudnn when present."""
    global _DLL_DIRS_REGISTERED
    if _DLL_DIRS_REGISTERED or os.name != "nt":
        return
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:
        pass
    _DLL_DIRS_REGISTERED = True


def _get_whisper_model(model_size: str, device: str, compute_type: str):
    key = (model_size, device, compute_type)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            from faster_whisper import WhisperModel

            _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _MODEL_CACHE[key]


def _is_cuda_cache_key(key: Any) -> bool:
    if isinstance(key, tuple) and len(key) >= 2:
        device = str(key[1]).strip().lower()
        return device == "cuda" or device.startswith("cuda:") or ":cuda" in device
    key_str = str(key).strip().lower()
    return key_str == "cuda" or key_str.startswith("cuda:") or ":cuda" in key_str


def release_whisper_cuda_models() -> int:
    """Evict CUDA-resident faster-whisper models from cache to free GPU VRAM before AuK loads."""
    evicted: list[Any] = []
    with _MODEL_LOCK:
        cuda_keys = [key for key in _MODEL_CACHE if _is_cuda_cache_key(key)]
        for key in cuda_keys:
            evicted.append(_MODEL_CACHE.pop(key, None))

    evicted_count = len(evicted)
    evicted.clear()
    if evicted_count == 0:
        return 0

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return evicted_count


def _resolve_whisper_device(requested: str) -> tuple[str, str]:
    if requested == "cpu":
        return "cpu", "int8"
    if requested == "cuda":
        return "cuda", "float16"
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def _to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    mono = audio.mean(axis=0) if audio.ndim == 2 and audio.shape[0] > 1 else (audio[0] if audio.ndim == 2 else audio)
    if sr != WHISPER_SAMPLE_RATE:
        mono = resample_audio(mono[np.newaxis, :], sr, WHISPER_SAMPLE_RATE)[0]
    return np.ascontiguousarray(mono, dtype=np.float32)


def _run_faster_whisper(
    mono_16k: np.ndarray,
    *,
    model_size: str,
    device: str,
    language: str | None,
) -> tuple[list[WordToken], str, float, str, str | None]:
    _register_torch_cuda_dlls()
    resolved_device, compute_type = _resolve_whisper_device(device)
    fallback_reason: str | None = None

    def _transcribe(dev: str, ctype: str):
        model = _get_whisper_model(model_size, dev, ctype)
        segments, info = model.transcribe(
            mono_16k,
            word_timestamps=True,
            vad_filter=False,
            language=language,
            beam_size=5,
        )
        words: list[WordToken] = []
        total_sec = len(mono_16k) / float(WHISPER_SAMPLE_RATE)
        idx = 0
        for seg in segments:
            seg_words = getattr(seg, "words", None) or []
            if not seg_words and seg.text.strip():
                for part in seg.text.strip().split():
                    words.append(
                        WordToken(
                            index=idx,
                            text=part,
                            start=max(0.0, float(seg.start)),
                            end=min(total_sec, float(seg.end)),
                            probability=0.5,
                        )
                    )
                    idx += 1
                continue
            for w in seg_words:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                ws = max(0.0, min(total_sec, float(w.start)))
                we = max(ws, min(total_sec, float(w.end)))
                words.append(
                    WordToken(
                        index=idx,
                        text=txt,
                        start=ws,
                        end=we,
                        probability=float(getattr(w, "probability", 1.0) or 1.0),
                    )
                )
                idx += 1
        return words, str(getattr(info, "language", "en") or "en"), float(getattr(info, "language_probability", 1.0) or 1.0)

    try:
        words, lang, lang_prob = _transcribe(resolved_device, compute_type)
        return words, lang, lang_prob, f"faster-whisper:{model_size}:{resolved_device}", fallback_reason
    except RuntimeError as exc:
        msg = str(exc).lower()
        if resolved_device == "cuda" and ("cublas" in msg or "cudnn" in msg or "cuda" in msg):
            logger.warning("faster-whisper CUDA encode failed (%s); falling back to CPU int8.", exc)
            fallback_reason = f"CUDA Whisper fallback to CPU int8: {exc}"
            words, lang, lang_prob = _transcribe("cpu", "int8")
            return words, lang, lang_prob, f"faster-whisper:{model_size}:cpu", fallback_reason
        raise TranscriptionError(f"ASR transcription failed: {exc}") from exc
    except Exception as exc:
        raise TranscriptionError(f"ASR transcription failed: {exc}") from exc


def _refine_with_whisperx(
    words: list[WordToken],
    mono_16k: np.ndarray,
    language: str,
    device: str,
) -> list[WordToken]:
    try:
        import whisperx
    except ImportError as exc:
        raise TranscriptionError(
            "WhisperX alignment requested, but `whisperx` is not installed.",
            hint="Install optional WhisperX support with `pip install linepatch[whisperx]` or disable WhisperX.",
        ) from exc

    align_device = "cuda" if device == "cuda" else "cpu"
    model_a, metadata = whisperx.load_align_model(language_code=language, device=align_device)
    transcript = [
        {
            "text": " ".join(w.text for w in words),
            "start": words[0].start,
            "end": words[-1].end,
        }
    ]
    aligned = whisperx.align(transcript, model_a, metadata, mono_16k, align_device, return_char_alignments=False)
    refined: list[WordToken] = []
    idx = 0
    for seg in aligned.get("segments", []):
        for item in seg.get("words", []):
            txt = str(item.get("word") or "").strip()
            if not txt:
                continue
            start = item.get("start")
            end = item.get("end")
            if start is None or end is None:
                continue
            refined.append(
                WordToken(
                    index=idx,
                    text=txt,
                    start=float(start),
                    end=max(float(start), float(end)),
                    probability=float(item.get("score") or 1.0),
                )
            )
            idx += 1
    return refined or words


def resolve_qwen3_language(language: str | None) -> str:
    """Resolve an ISO language code or name to a Qwen3ForcedAligner language label."""
    if not language:
        return "English"
    cleaned = language.strip().lower().split("-")[0].split("_")[0]
    return QWEN3_LANGUAGE_MAP.get(cleaned, language.strip())


def resolve_aligner_backend(
    aligner: str | None = None,
    *,
    use_whisperx: bool = False,
) -> str:
    """Resolve the requested forced-aligner backend while preserving ``use_whisperx`` compat."""
    if aligner is not None:
        normalized = aligner.strip().lower()
        if not normalized or normalized == "none":
            return "none"
        if normalized in _FORCED_ALIGNER_REGISTRY:
            return normalized
        valid = ", ".join(sorted({"none", *_FORCED_ALIGNER_REGISTRY}))
        raise ValueError(f"Unknown forced aligner '{aligner}'. Expected one of: {valid}.")
    return "whisperx" if use_whisperx else "none"


class ForcedAlignerAdapter(Protocol):
    """Pluggable forced-aligner contract shared across linepatch and readalign."""

    name: str

    def align_words(
        self,
        words: Sequence[WordToken],
        mono_16k: np.ndarray,
        *,
        language: str,
        device: str,
    ) -> list[WordToken]:
        """Refine word/syllable boundary timestamps for ``words`` against 16 kHz mono audio."""
        ...


def _load_qwen3_aligner(device: str, model_id: str = QWEN3_MODEL_ID) -> tuple[Any, str]:
    """Load and cache Apache-2.0 Qwen/Qwen3-ForcedAligner-0.6B via optional ``qwen-asr``."""
    try:
        import torch
        from qwen_asr import Qwen3ForcedAligner
    except ImportError as exc:
        raise TranscriptionError(
            "Qwen3 forced alignment requested, but `qwen-asr` is not installed.",
            hint="Install optional Apache-2.0 Qwen3 support with `pip install linepatch[qwen3]`.",
        ) from exc

    resolved = device
    if resolved == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    key = ("qwen3", resolved, model_id)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached, resolved

    if resolved == "cuda":
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        device_map = "cuda:0"
    else:
        dtype = torch.float32
        device_map = resolved

    try:
        model = Qwen3ForcedAligner.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
        )
    except Exception as exc:
        raise TranscriptionError(
            f"Could not load Qwen3 forced aligner '{model_id}': {exc}",
            hint="Verify network access or HF_HOME cache for Qwen/Qwen3-ForcedAligner-0.6B.",
        ) from exc

    with _MODEL_LOCK:
        _MODEL_CACHE[key] = model
    return model, resolved


def _normalize_qwen3_items(raw: Any, duration: float) -> list[tuple[str, float, float]]:
    items = (
        raw[0]
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple))
        else raw
    )
    if not items:
        return []
    normalized: list[tuple[str, float, float]] = []
    for item in items:
        if isinstance(item, dict):
            word_text = str(item.get("text", "")).strip()
            start = item.get("start_time", item.get("start"))
            end = item.get("end_time", item.get("end"))
        else:
            word_text = str(getattr(item, "text", "")).strip()
            start = getattr(item, "start_time", getattr(item, "start", None))
            end = getattr(item, "end_time", getattr(item, "end", None))
        if not word_text or start is None or end is None:
            continue
        start_f = float(start)
        end_f = float(end)
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            continue
        start_f = max(0.0, min(start_f, duration))
        end_f = max(start_f, min(end_f, duration))
        normalized.append((word_text, start_f, end_f))
    return normalized


def _chunk_words_for_aligner(words: Sequence[WordToken], max_chunk_sec: float = QWEN3_CHUNK_SECONDS) -> list[list[WordToken]]:
    chunks: list[list[WordToken]] = []
    current: list[WordToken] = []
    for word in words:
        if current and (word.end - current[0].start) > max_chunk_sec:
            chunks.append(current)
            current = []
        current.append(word)
    if current:
        chunks.append(current)
    return chunks


class Qwen3ForcedAlignerAdapter:
    """Apache-2.0 Qwen3-ForcedAligner-0.6B adapter matching ``readalign``'s alignment contract."""

    name: str = "qwen3"

    def __init__(
        self,
        *,
        model_id: str = QWEN3_MODEL_ID,
        chunk_seconds: float = QWEN3_CHUNK_SECONDS,
        pad_seconds: float = QWEN3_PAD_SECONDS,
        max_shift_sec: float = QWEN3_MAX_SHIFT_SEC,
    ) -> None:
        self.model_id = model_id
        self.chunk_seconds = float(chunk_seconds)
        self.pad_seconds = float(pad_seconds)
        self.max_shift_sec = float(max_shift_sec)

    def align_words(
        self,
        words: Sequence[WordToken],
        mono_16k: np.ndarray,
        *,
        language: str,
        device: str,
    ) -> list[WordToken]:
        if not words or mono_16k.size == 0:
            return list(words)
        model, _ = _load_qwen3_aligner(device, model_id=self.model_id)
        resolved_lang = resolve_qwen3_language(language)
        total_sec = len(mono_16k) / float(WHISPER_SAMPLE_RATE)
        updated = list(words)

        for chunk in _chunk_words_for_aligner(words, max_chunk_sec=self.chunk_seconds):
            begin = max(0.0, chunk[0].start - self.pad_seconds)
            finish = min(total_sec, chunk[-1].end + self.pad_seconds)
            if finish - begin < 0.05:
                continue
            s_idx = max(0, int(round(begin * WHISPER_SAMPLE_RATE)))
            e_idx = min(len(mono_16k), int(round(finish * WHISPER_SAMPLE_RATE)))
            seg = np.ascontiguousarray(mono_16k[s_idx:e_idx], dtype=np.float32)
            if seg.size < WHISPER_SAMPLE_RATE // 10:
                continue

            chunk_text = " ".join(w.text for w in chunk).strip()
            if not chunk_text:
                continue
            try:
                raw = model.align(
                    audio=(seg, WHISPER_SAMPLE_RATE),
                    text=chunk_text,
                    language=resolved_lang,
                )
            except Exception as exc:
                logger.warning("Qwen3 forced aligner failed on chunk [%.2fs-%.2fs]: %s", begin, finish, exc)
                continue

            aligned = _normalize_qwen3_items(raw, seg.size / float(WHISPER_SAMPLE_RATE))
            if not aligned:
                continue

            chunk_norm = [w.clean_text for w in chunk]
            aligned_norm = [_WORD_NORM_RE.sub("", item[0]).lower() for item in aligned]
            matcher = difflib.SequenceMatcher(None, chunk_norm, aligned_norm, autojunk=False)
            for c_off, a_off, length in matcher.get_matching_blocks():
                for step in range(length):
                    word = chunk[c_off + step]
                    _, a_start, a_end = aligned[a_off + step]
                    new_start = max(0.0, min(total_sec, begin + a_start))
                    new_end = max(new_start, min(total_sec, begin + a_end))
                    if new_end <= new_start:
                        continue
                    if (
                        abs(new_start - word.start) > self.max_shift_sec
                        or abs(new_end - word.end) > self.max_shift_sec
                    ):
                        continue
                    updated[word.index] = WordToken(
                        index=word.index,
                        text=word.text,
                        start=float(new_start),
                        end=float(new_end),
                        probability=word.probability,
                    )

        # Enforce strict monotonic non-overlapping ordering so splice windows never invert.
        monotonic: list[WordToken] = []
        prev_end = 0.0
        for idx, w in enumerate(updated):
            ws = max(prev_end, min(total_sec, w.start))
            we = max(ws, min(total_sec, w.end))
            monotonic.append(
                WordToken(
                    index=idx,
                    text=w.text,
                    start=float(ws),
                    end=float(we),
                    probability=w.probability,
                )
            )
            prev_end = we
        return monotonic


class WhisperXForcedAlignerAdapter:
    """Adapter wrapping optional WhisperX alignment under the shared forced-aligner interface."""

    name: str = "whisperx"

    def align_words(
        self,
        words: Sequence[WordToken],
        mono_16k: np.ndarray,
        *,
        language: str,
        device: str,
    ) -> list[WordToken]:
        return _refine_with_whisperx(list(words), mono_16k, language, device)


_FORCED_ALIGNER_REGISTRY: dict[str, ForcedAlignerAdapter] = {
    "qwen3": Qwen3ForcedAlignerAdapter(),
    "whisperx": WhisperXForcedAlignerAdapter(),
}


def register_forced_aligner(name: str, adapter: ForcedAlignerAdapter) -> None:
    """Register a custom forced-aligner adapter under ``name``."""
    key = name.strip().lower()
    if not key or key == "none":
        raise ValueError("Forced aligner name must be non-empty and cannot be 'none'.")
    _FORCED_ALIGNER_REGISTRY[key] = adapter


def get_forced_aligner(name: str) -> ForcedAlignerAdapter:
    """Look up a registered forced-aligner adapter by name."""
    key = name.strip().lower()
    if key not in _FORCED_ALIGNER_REGISTRY:
        valid = ", ".join(sorted(_FORCED_ALIGNER_REGISTRY))
        raise ValueError(f"Unknown forced aligner '{name}'. Registered aligners: {valid}.")
    return _FORCED_ALIGNER_REGISTRY[key]


def inspect_aligners() -> list[dict[str, Any]]:
    """Report supported forced-aligner backends and whether optional extras are installed."""
    import importlib.util

    qwen3_ok = importlib.util.find_spec("qwen_asr") is not None
    whisperx_ok = importlib.util.find_spec("whisperx") is not None
    return [
        {
            "id": "none",
            "label": "None (faster-whisper)",
            "installed": True,
            "extra": None,
        },
        {
            "id": "qwen3",
            "label": "Qwen3 (Apache-2.0)",
            "installed": qwen3_ok,
            "extra": "linepatch[qwen3]",
            "model_id": QWEN3_MODEL_ID,
        },
        {
            "id": "whisperx",
            "label": "WhisperX",
            "installed": whisperx_ok,
            "extra": "linepatch[whisperx]",
        },
    ]


def refine_word_timestamps(
    words: Sequence[WordToken],
    mono_16k: np.ndarray,
    *,
    aligner: str = "qwen3",
    language: str = "en",
    device: str = "auto",
) -> list[WordToken]:
    """Refine ASR word timestamps using a registered forced-aligner adapter."""
    resolved = resolve_aligner_backend(aligner)
    if resolved == "none" or not words:
        return list(words)
    adapter = get_forced_aligner(resolved)
    return adapter.align_words(words, mono_16k, language=language, device=device)


def transcribe_audio(
    audio_or_path: np.ndarray | str | Path,
    sr: int | None = None,
    *,
    model_size: str = "small",
    device: str = "auto",
    language: str | None = None,
    use_whisperx: bool = False,
    aligner: str | None = None,
) -> TranscriptResult:
    """Transcribe local audio and produce word-level timestamps + acoustic pause boundaries."""
    effective_aligner = resolve_aligner_backend(aligner, use_whisperx=use_whisperx)
    if isinstance(audio_or_path, (str, Path)):
        audio, sr_loaded, _ = load_audio_file(audio_or_path)
    else:
        if sr is None or sr <= 0:
            raise ValueError("Sample rate `sr` must be provided when transcribing an array.")
        audio = audio_or_path
        sr_loaded = int(sr)

    mono_16k = _to_mono_16k(audio, sr_loaded)
    words, lang, lang_prob, backend, fallback_reason = _run_faster_whisper(
        mono_16k,
        model_size=model_size,
        device=device,
        language=language,
    )
    if effective_aligner != "none" and words:
        align_dev = "cuda" if backend.endswith(":cuda") else "cpu"
        words = refine_word_timestamps(
            words,
            mono_16k,
            aligner=effective_aligner,
            language=lang,
            device=align_dev,
        )
        backend = f"{backend}+{effective_aligner}"

    pauses = detect_pauses(words, audio, sr_loaded)
    full_text = " ".join(w.text for w in words).strip()
    return TranscriptResult(
        language=lang,
        language_probability=lang_prob,
        text=full_text,
        words=words,
        pauses=pauses,
        backend=backend,
        fallback_reason=fallback_reason,
    )


def _frame_rms_db(audio: np.ndarray, sr: int, hop_sec: float = 0.01) -> tuple[np.ndarray, float]:
    mono = audio.mean(axis=0) if audio.ndim == 2 and audio.shape[0] > 1 else (audio[0] if audio.ndim == 2 else audio)
    hop = max(1, int(round(hop_sec * sr)))
    n_frames = max(1, len(mono) // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    return rms_db, hop / float(sr)


def find_energy_valley(
    audio: np.ndarray,
    sr: int,
    window_start: float,
    window_end: float,
) -> tuple[float, float]:
    """Locate the lowest-energy frame center within [window_start, window_end]."""
    if window_end <= window_start:
        return window_start, -60.0
    total_sec = audio.shape[-1] / float(sr)
    s_idx = max(0, int(round(window_start * sr)))
    e_idx = min(audio.shape[-1], int(round(window_end * sr)))
    if e_idx <= s_idx:
        return min(total_sec, max(0.0, window_start)), -60.0

    mono = audio.mean(axis=0) if audio.ndim == 2 and audio.shape[0] > 1 else (audio[0] if audio.ndim == 2 else audio)
    segment = mono[s_idx:e_idx]
    frame_len = max(1, int(round(0.02 * sr)))
    hop = max(1, int(round(0.005 * sr)))
    if len(segment) <= frame_len:
        rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
        return 0.5 * (window_start + window_end), float(20.0 * np.log10(max(rms, 1e-7)))

    best_pos = 0.5 * (window_start + window_end)
    best_rms = float("inf")
    for offset in range(0, len(segment) - frame_len + 1, hop):
        chunk = segment[offset : offset + frame_len]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        if rms < best_rms:
            best_rms = rms
            best_pos = (s_idx + offset + 0.5 * frame_len) / float(sr)
    return best_pos, float(20.0 * np.log10(max(best_rms, 1e-7)))


def detect_pauses(
    words: Sequence[WordToken],
    audio: np.ndarray,
    sr: int,
    *,
    min_pause_sec: float = 0.08,
) -> list[PauseSpan]:
    """Detect inter-word pauses and refine their centers using waveform energy valleys."""
    total_sec = audio.shape[-1] / float(sr)
    if total_sec <= 0:
        return []

    gaps: list[tuple[float, float]] = []
    if not words:
        rms_db, step = _frame_rms_db(audio, sr)
        speech_ref = float(np.percentile(rms_db, 85)) if rms_db.size else -20.0
        silent = rms_db < (speech_ref - 18.0)
        start_idx: int | None = None
        for i, is_sil in enumerate(silent):
            if is_sil and start_idx is None:
                start_idx = i
            elif not is_sil and start_idx is not None:
                gs, ge = start_idx * step, i * step
                if ge - gs >= min_pause_sec:
                    gaps.append((gs, ge))
                start_idx = None
        if start_idx is not None:
            gs, ge = start_idx * step, total_sec
            if ge - gs >= min_pause_sec:
                gaps.append((gs, ge))
    else:
        if words[0].start >= min_pause_sec:
            gaps.append((0.0, words[0].start))
        for prev_w, next_w in zip(words, words[1:]):
            if next_w.start - prev_w.end >= min_pause_sec:
                gaps.append((prev_w.end, next_w.start))
        if total_sec - words[-1].end >= min_pause_sec:
            gaps.append((words[-1].end, total_sec))

    pauses: list[PauseSpan] = []
    for gs, ge in gaps:
        center, rms_db = find_energy_valley(audio, sr, gs, ge)
        pauses.append(
            PauseSpan(
                start=float(gs),
                end=float(ge),
                duration=float(ge - gs),
                center=float(center),
                rms_db=float(rms_db),
            )
        )
    return pauses


def suggest_phrase_splits(
    words: Sequence[WordToken],
    pauses: Sequence[PauseSpan],
    start_word_idx: int,
    end_word_idx: int,
    *,
    max_chunk_sec: float = 18.0,
) -> list[dict[str, Any]]:
    """Split an oversized selection into pause-bounded chunks fitting inside <=24s."""
    chunks: list[dict[str, Any]] = []
    cur_start = start_word_idx
    while cur_start <= end_word_idx:
        chunk_start_t = words[cur_start].start
        candidate_end = cur_start
        for idx in range(cur_start, end_word_idx + 1):
            if words[idx].end - chunk_start_t <= max_chunk_sec:
                candidate_end = idx
            else:
                break
        if candidate_end > cur_start and candidate_end < end_word_idx:
            # Prefer snapping the chunk break to the widest pause in the second half of the chunk.
            mid_t = 0.5 * (chunk_start_t + words[candidate_end].end)
            best_split = candidate_end
            best_gap = -1.0
            for idx in range(cur_start, candidate_end):
                if words[idx].end >= mid_t:
                    gap = words[idx + 1].start - words[idx].end
                    if gap > best_gap:
                        best_gap = gap
                        best_split = idx
            if best_gap >= 0.08:
                candidate_end = best_split
        chunks.append(
            {
                "start_word_idx": cur_start,
                "end_word_idx": candidate_end,
                "start_sec": round(words[cur_start].start, 3),
                "end_sec": round(words[candidate_end].end, 3),
                "duration_sec": round(words[candidate_end].end - words[cur_start].start, 3),
                "text": " ".join(w.text for w in words[cur_start : candidate_end + 1]),
            }
        )
        cur_start = candidate_end + 1
    return chunks


def _pick_boundary_pause(
    pauses: Sequence[PauseSpan],
    min_bound: float,
    max_bound: float,
    target_pos: float,
) -> float:
    """Choose the best pause center near target_pos within [min_bound, max_bound]."""
    candidates = [p for p in pauses if min_bound <= p.center <= max_bound]
    if not candidates:
        return float(max(min_bound, min(max_bound, target_pos)))
    # Prefer long silent pauses close to target_pos.
    best = max(candidates, key=lambda p: p.duration - 0.04 * abs(p.center - target_pos))
    return float(best.center)


def compute_context_window(
    words: Sequence[WordToken],
    pauses: Sequence[PauseSpan],
    audio: np.ndarray,
    sr: int,
    total_duration: float,
    start_word_idx: int,
    end_word_idx: int,
    *,
    max_window_sec: float = MAX_CONTEXT_WINDOW_SEC,
    target_pad_sec: float = DEFAULT_TARGET_PAD_SEC,
    edge_guard_sec: float = 0.045,
    enforce_span_limit: bool = True,
) -> ContextWindow:
    """Compute a silence-padded <=24s context window around the selected word span."""
    if not words:
        raise TranscriptionError("Transcript has zero words; cannot select a word span.")
    if not (0 <= start_word_idx <= end_word_idx < len(words)):
        raise ValueError(
            f"Word indices [{start_word_idx}, {end_word_idx}] out of range for {len(words)} words."
        )

    raw_start = words[start_word_idx].start
    raw_end = words[end_word_idx].end
    raw_dur = max(0.0, raw_end - raw_start)
    split_suggestions = (
        suggest_phrase_splits(words, pauses, start_word_idx, end_word_idx)
        if raw_dur > max_window_sec
        else []
    )
    if enforce_span_limit and raw_dur > max_window_sec:
        raise SpanTooLongError(
            f"Selected span is {raw_dur:.2f}s, exceeding AuK's {max_window_sec:.0f}s context limit.",
            span_duration=raw_dur,
            max_seconds=max_window_sec,
            split_suggestions=split_suggestions,
        )

    prev_word_end = words[start_word_idx - 1].end if start_word_idx > 0 else 0.0
    next_word_start = words[end_word_idx + 1].start if end_word_idx + 1 < len(words) else total_duration

    pre_gap = max(0.0, raw_start - prev_word_end)
    post_gap = max(0.0, next_word_start - raw_end)

    # Expand edit boundaries slightly into adjacent silence so crossfades never clip consonants.
    pre_step = min(edge_guard_sec, pre_gap * 0.45) if pre_gap > 0 else min(0.02, raw_start)
    post_step = min(edge_guard_sec, post_gap * 0.45) if post_gap > 0 else min(0.02, max(0.0, total_duration - raw_end))
    span_start = max(0.0, raw_start - pre_step)
    span_end = min(total_duration, raw_end + post_step)

    span_dur = span_end - span_start
    remaining_budget = max(0.0, max_window_sec - span_dur)
    left_budget = min(target_pad_sec, remaining_budget * 0.5, span_start)
    right_budget = min(target_pad_sec, remaining_budget - left_budget, total_duration - span_end)
    # Redistribute unused budget from start/end of file to the opposite side up to max_window_sec.
    left_extra = min(target_pad_sec - left_budget, remaining_budget - left_budget - right_budget, max(0.0, span_start - left_budget))
    left_budget += max(0.0, left_extra)
    right_extra = min(
        target_pad_sec - right_budget,
        remaining_budget - left_budget - right_budget,
        max(0.0, (total_duration - span_end) - right_budget),
    )
    right_budget += max(0.0, right_extra)

    min_slice_start = max(0.0, span_start - (remaining_budget - right_budget))
    desired_slice_start = max(0.0, span_start - left_budget)
    slice_start = _pick_boundary_pause(
        pauses,
        min_bound=min_slice_start,
        max_bound=max(min_slice_start, span_start - min(0.5, left_budget * 0.5)),
        target_pos=desired_slice_start,
    )
    # Snap start to acoustic valley if near boundary and not at 0.
    if slice_start > 0.05 and all(abs(p.center - slice_start) > 0.05 for p in pauses):
        slice_start, _ = find_energy_valley(audio, sr, max(min_slice_start, slice_start - 0.12), min(span_start, slice_start + 0.12))

    max_slice_end = min(total_duration, slice_start + max_window_sec)
    desired_slice_end = min(max_slice_end, span_end + right_budget)
    slice_end = _pick_boundary_pause(
        pauses,
        min_bound=min(max_slice_end, span_end + min(0.5, right_budget * 0.5)),
        max_bound=max_slice_end,
        target_pos=desired_slice_end,
    )
    if slice_end < total_duration - 0.05 and all(abs(p.center - slice_end) > 0.05 for p in pauses):
        slice_end, _ = find_energy_valley(audio, sr, max(span_end, slice_end - 0.12), min(max_slice_end, slice_end + 0.12))

    # Guarantee invariant: slice_end - slice_start <= max_window_sec.
    if slice_end - slice_start > max_window_sec:
        slice_end = slice_start + max_window_sec

    selected = list(words[start_word_idx : end_word_idx + 1])
    prefix = [w for w in words[:start_word_idx] if w.end > slice_start + 0.02]
    suffix = [w for w in words[end_word_idx + 1 :] if w.start < slice_end - 0.02]
    context_words = prefix + selected + suffix

    return ContextWindow(
        slice_start=float(slice_start),
        slice_end=float(slice_end),
        span_start=float(span_start),
        span_end=float(span_end),
        edit_start_in_slice=float(span_start - slice_start),
        edit_end_in_slice=float(span_end - slice_start),
        selected_words=selected,
        prefix_words=prefix,
        suffix_words=suffix,
        selected_text=" ".join(w.text for w in selected),
        context_transcript=" ".join(w.text for w in context_words),
        pre_pause_available=max(0.0, span_start - prev_word_end),
        post_pause_available=max(0.0, next_word_start - span_end),
        word_count=len(selected),
        exceeds_word_guideline=len(selected) > MAX_RECOMMENDED_WORDS,
        needs_phrase_split=raw_dur > max_window_sec,
        split_suggestions=split_suggestions,
    )


def find_words_for_phrase(words: Sequence[WordToken], query: str, occurrence: int = 0) -> tuple[int, int]:
    """Locate a 1-N word phrase inside the aligned word transcript (case/punctuation insensitive)."""
    tokens = [t for t in (_WORD_NORM_RE.sub("", part).lower() for part in query.split()) if t]
    if not tokens:
        raise ValueError(f"Phrase query '{query}' produced no searchable tokens.")
    cleaned_words = [w.clean_text for w in words]
    matches: list[tuple[int, int]] = []
    span_len = len(tokens)
    for i in range(0, len(cleaned_words) - span_len + 1):
        if cleaned_words[i : i + span_len] == tokens:
            matches.append((i, i + span_len - 1))
    if not matches:
        transcript_preview = " ".join(w.text for w in words[:40])
        raise ValueError(f"Phrase '{query}' not found in transcript ({transcript_preview}...).")
    if occurrence < 0 or occurrence >= len(matches):
        raise ValueError(f"Occurrence {occurrence} out of range for '{query}' (found {len(matches)} matches).")
    return matches[occurrence]
