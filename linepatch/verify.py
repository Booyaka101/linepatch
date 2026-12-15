"""Round-trip ASR verification, candidate ranking, and AuK Issue #23 shouting detection."""

from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.signal import welch

from linepatch.align import ContextWindow, WordToken, transcribe_audio
from linepatch.auk_bridge import CONTENT_EDIT_TASKS, CandidateTake, EditTask, expected_context_transcript


_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass(frozen=True)
class IntensityReport:
    peak_dbfs: float
    rms_dbfs: float
    crest_factor_db: float
    high_mid_ratio: float
    shouting_advisory: bool
    advisory_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateVerification:
    candidate_index: int
    seed: int
    transcribed_text: str
    transcribed_target_text: str
    expected_target_text: str
    target_wer: float
    target_similarity: float
    context_wer: float
    overall_score: float
    located_span_start: float
    located_span_end: float
    rms_dbfs: float
    peak_dbfs: float
    gen_words: list[WordToken]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "seed": self.seed,
            "transcribed_text": self.transcribed_text,
            "transcribed_target_text": self.transcribed_target_text,
            "expected_target_text": self.expected_target_text,
            "target_wer": round(self.target_wer, 4),
            "target_similarity": round(self.target_similarity, 4),
            "context_wer": round(self.context_wer, 4),
            "overall_score": round(self.overall_score, 4),
            "located_span_start": round(self.located_span_start, 4),
            "located_span_end": round(self.located_span_end, 4),
            "rms_dbfs": round(self.rms_dbfs, 2),
            "peak_dbfs": round(self.peak_dbfs, 2),
        }


def analyze_vocal_intensity(audio: np.ndarray, sr: int) -> IntensityReport:
    """Detect high-intensity shouting/yelling clips affected by Tencent-Hunyuan/AuK Issue #23."""
    mono = audio.mean(axis=0) if audio.ndim == 2 and audio.shape[0] > 1 else (audio[0] if audio.ndim == 2 else audio)
    mono64 = mono.astype(np.float64, copy=False)
    if mono64.size == 0:
        return IntensityReport(-90.0, -90.0, 0.0, 0.0, False, None)

    peak = float(np.max(np.abs(mono64)))
    rms = float(np.sqrt(np.mean(np.square(mono64))))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-7)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-7)))
    crest_db = float(peak_dbfs - rms_dbfs)

    # Compute strained high-mid ratio (1.5-5 kHz vs 100-500 Hz chest fundamental).
    high_mid_ratio = 0.0
    if mono64.size >= min(sr, 2048) and sr >= 12000:
        freqs, psd = welch(mono64, fs=sr, nperseg=min(2048, len(mono64)))
        low_mask = (freqs >= 100.0) & (freqs <= 500.0)
        high_mask = (freqs >= 1500.0) & (freqs <= 5000.0)
        low_e = float(np.sum(psd[low_mask]))
        high_e = float(np.sum(psd[high_mask]))
        high_mid_ratio = float(high_e / max(low_e, 1e-12))

    # Sustained loud vocals with compressed crest or strained 1.5-5 kHz energy trigger Issue #23.
    is_shouting = bool(
        (rms_dbfs >= -13.5 and crest_db <= 14.5 and high_mid_ratio >= 0.45)
        or (rms_dbfs >= -10.5 and peak_dbfs >= -2.0)
    )
    msg = (
        "AuK Issue #23 advisory: High-intensity vocal / shouting detected "
        f"(RMS {rms_dbfs:.1f} dBFS, crest {crest_db:.1f} dB). "
        "AuK-Base and AuK-Flash tend to soften extreme shouting intensity and pitch elevation; "
        "audition A/B carefully."
        if is_shouting
        else None
    )
    return IntensityReport(
        peak_dbfs=round(peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        crest_factor_db=round(crest_db, 2),
        high_mid_ratio=round(high_mid_ratio, 3),
        shouting_advisory=is_shouting,
        advisory_message=msg,
    )


def _norm_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute word error rate using Levenshtein edit distance on normalized word tokens."""
    ref = _norm_tokens(reference)
    hyp = _norm_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_tok in enumerate(hyp, start=1):
            cur = dp[j]
            cost = 0 if r_tok == h_tok else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[-1]) / float(len(ref))


def locate_span_in_transcript(
    gen_words: Sequence[WordToken],
    ctx: ContextWindow,
    slice_duration: float,
    gen_duration: float,
    *,
    task: EditTask,
    expected_target: str,
) -> tuple[float, float, str]:
    """Locate the edited span boundaries in generated words using prefix/suffix anchor matching."""
    fallback_start = ctx.edit_start_in_slice
    fallback_end = min(gen_duration, ctx.edit_end_in_slice * (gen_duration / max(slice_duration, 1e-3)))

    if not gen_words:
        return fallback_start, fallback_end, ""

    if task not in CONTENT_EDIT_TASKS:
        scale = (gen_duration / max(slice_duration, 1e-3)) if task == "speed" else 1.0
        s_t = ctx.edit_start_in_slice * scale
        e_t = min(gen_duration, ctx.edit_end_in_slice * scale)
        matched = [
            w.text
            for w in gen_words
            if s_t <= 0.5 * (w.start + w.end) <= e_t
        ]
        return s_t, max(s_t + 0.04, e_t), " ".join(matched)

    gen_tokens = [w.clean_text for w in gen_words]
    pre_tokens = [w.clean_text for w in ctx.prefix_words if w.clean_text]
    suf_tokens = [w.clean_text for w in ctx.suffix_words if w.clean_text]
    exp_tokens = _norm_tokens(expected_target)

    # Locate the end of the prefix anchor using tail matching.
    span_word_start_idx: int | None = None
    if pre_tokens:
        tail = pre_tokens[-min(4, len(pre_tokens)) :]
        best_ratio = 0.0
        best_end_idx = 0
        for end_idx in range(1, len(gen_tokens) + 1):
            win = gen_tokens[max(0, end_idx - len(tail)) : end_idx]
            ratio = difflib.SequenceMatcher(None, tail, win).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_end_idx = end_idx
        if best_ratio >= 0.55:
            span_word_start_idx = best_end_idx

    # Locate the start of the suffix anchor using head matching.
    span_word_end_idx: int | None = None
    if suf_tokens:
        head = suf_tokens[: min(4, len(suf_tokens))]
        best_ratio = 0.0
        best_start_idx = len(gen_tokens)
        search_from = span_word_start_idx or 0
        for start_idx in range(search_from, len(gen_tokens)):
            win = gen_tokens[start_idx : min(len(gen_tokens), start_idx + len(head))]
            ratio = difflib.SequenceMatcher(None, head, win).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_start_idx = start_idx
        if best_ratio >= 0.55:
            span_word_end_idx = max(search_from, best_start_idx)

    # Direct search for expected target words if one anchor missed.
    if exp_tokens and (span_word_start_idx is None or span_word_end_idx is None):
        best_ratio = 0.0
        best_i, best_j = 0, len(gen_tokens)
        k = len(exp_tokens)
        for i in range(0, len(gen_tokens)):
            for j in range(i + 1, min(len(gen_tokens), i + k + 3) + 1):
                ratio = difflib.SequenceMatcher(None, exp_tokens, gen_tokens[i:j]).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_i, best_j = i, j
        if best_ratio >= 0.5:
            if span_word_start_idx is None:
                span_word_start_idx = best_i
            if span_word_end_idx is None:
                span_word_end_idx = best_j

    if span_word_start_idx is None:
        span_word_start_idx = 0
    if span_word_end_idx is None:
        span_word_end_idx = len(gen_words)

    if task == "remove":
        pre_end = gen_words[span_word_start_idx - 1].end if span_word_start_idx > 0 else fallback_start
        post_start = gen_words[span_word_end_idx].start if span_word_end_idx < len(gen_words) else pre_end
        mid = 0.5 * (pre_end + post_start)
        extracted = " ".join(w.text for w in gen_words[span_word_start_idx:span_word_end_idx])
        return max(0.0, mid - 0.04), min(gen_duration, mid + 0.04), extracted

    if span_word_start_idx < span_word_end_idx and span_word_start_idx < len(gen_words):
        sub_words = gen_words[span_word_start_idx:span_word_end_idx]
        pre_end = gen_words[span_word_start_idx - 1].end if span_word_start_idx > 0 else max(0.0, sub_words[0].start - 0.04)
        post_start = gen_words[span_word_end_idx].start if span_word_end_idx < len(gen_words) else min(gen_duration, sub_words[-1].end + 0.04)
        start_t = max(0.0, sub_words[0].start - min(0.04, 0.45 * max(0.0, sub_words[0].start - pre_end)))
        end_t = min(gen_duration, sub_words[-1].end + min(0.04, 0.45 * max(0.0, post_start - sub_words[-1].end)))
        return start_t, max(start_t + 0.04, end_t), " ".join(w.text for w in sub_words)

    return fallback_start, fallback_end, ""


def verify_and_rank_candidates(
    candidates: Sequence[CandidateTake],
    ctx: ContextWindow,
    *,
    task: EditTask,
    new_text: str | None = None,
    whisper_model: str = "small",
    whisper_device: str = "cpu",
    use_whisperx: bool = False,
    language: str | None = None,
) -> list[CandidateVerification]:
    """Run round-trip ASR verification on each generated candidate and rank best-first."""
    expected_target, expected_context = expected_context_transcript(task, ctx, new_text=new_text)
    verifications: list[CandidateVerification] = []

    for cand in candidates:
        tr = transcribe_audio(
            cand.audio_24k[np.newaxis, :],
            cand.sample_rate,
            model_size=whisper_model,
            device=whisper_device,
            language=language,
            use_whisperx=use_whisperx,
        )
        loc_start, loc_end, span_text = locate_span_in_transcript(
            tr.words,
            ctx,
            ctx.slice_duration,
            cand.actual_seconds,
            task=task,
            expected_target=expected_target,
        )

        if task == "remove":
            # For deletion, success means the target words disappeared and surrounding context held.
            target_wer = 0.0 if not _norm_tokens(span_text) else 1.0
            target_sim = 1.0 if not _norm_tokens(span_text) else 0.0
        else:
            target_wer = compute_wer(expected_target, span_text)
            target_sim = difflib.SequenceMatcher(
                None,
                " ".join(_norm_tokens(expected_target)),
                " ".join(_norm_tokens(span_text)),
            ).ratio()

        context_wer = compute_wer(expected_context, tr.text)
        target_score = max(0.0, 1.0 - min(1.0, target_wer)) * 0.5 + target_sim * 0.5
        context_score = max(0.0, 1.0 - min(1.0, context_wer))

        peak = float(np.max(np.abs(cand.audio_24k))) if cand.audio_24k.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(cand.audio_24k, dtype=np.float64)))) if cand.audio_24k.size else 0.0
        peak_db = 20.0 * np.log10(max(peak, 1e-7))
        rms_db = 20.0 * np.log10(max(rms, 1e-7))
        health = 1.0 if (-45.0 <= rms_db <= -3.0 and peak_db < -0.05) else 0.4
        overall = 0.65 * target_score + 0.25 * context_score + 0.10 * health

        verifications.append(
            CandidateVerification(
                candidate_index=cand.index,
                seed=cand.seed,
                transcribed_text=tr.text,
                transcribed_target_text=span_text,
                expected_target_text=expected_target,
                target_wer=target_wer,
                target_similarity=target_sim,
                context_wer=context_wer,
                overall_score=overall,
                located_span_start=loc_start,
                located_span_end=loc_end,
                rms_dbfs=rms_db,
                peak_dbfs=peak_db,
                gen_words=tr.words,
            )
        )

    verifications.sort(key=lambda v: v.overall_score, reverse=True)
    return verifications
