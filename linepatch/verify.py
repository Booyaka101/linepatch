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


def _word_span_similarity(
    target_tokens: Sequence[str],
    window_tokens: Sequence[str],
    *,
    allow_char_sim: bool = True,
) -> float:
    if not target_tokens or not window_tokens:
        return 0.0
    tok_sim = difflib.SequenceMatcher(None, target_tokens, window_tokens).ratio()
    if not allow_char_sim:
        return tok_sim
    t_str = " ".join(target_tokens)
    w_str = " ".join(window_tokens)
    # Require >=3 chars on both sides so short function words do not false-match on substrings.
    if min(len(t_str), len(w_str)) >= 3 and max(len(t_str), len(w_str)) >= 4:
        return max(tok_sim, difflib.SequenceMatcher(None, t_str, w_str).ratio())
    return tok_sim


def _match_anchor_boundary(
    gen_words: Sequence[WordToken],
    gen_tokens: Sequence[str],
    anchor_tokens: Sequence[str],
    *,
    from_tail: bool,
    search_from: int = 0,
    min_ratio: float = 0.55,
    expected_time: float | None = None,
    max_drift: float | None = None,
) -> int | None:
    """Find best prefix-end or suffix-start index in `gen_tokens`, optionally bounded by time drift."""
    if not anchor_tokens or not gen_tokens:
        return None
    k = min(4, len(anchor_tokens))
    sub = list(anchor_tokens[-k:] if from_tail else anchor_tokens[:k])
    best_ratio = 0.0
    best_dist = float("inf")
    best_idx: int | None = None

    if from_tail:
        for end_idx in range(1, len(gen_tokens) + 1):
            dist = abs(gen_words[end_idx - 1].end - expected_time) if expected_time is not None else 0.0
            if max_drift is not None and dist > max_drift:
                continue
            win = gen_tokens[max(0, end_idx - k) : end_idx]
            base_ratio = difflib.SequenceMatcher(None, sub, win).ratio()
            ratio = base_ratio * (0.5 + 0.5 * (len(win) / float(k)))
            if win and win[-1] == sub[-1]:
                ratio += 0.08
            if ratio > best_ratio + 1e-6 or (abs(ratio - best_ratio) <= 1e-6 and dist < best_dist):
                best_ratio = ratio
                best_dist = dist
                best_idx = end_idx
    else:
        for start_idx in range(search_from, len(gen_tokens)):
            dist = abs(gen_words[start_idx].start - expected_time) if expected_time is not None else 0.0
            if max_drift is not None and dist > max_drift:
                continue
            win = gen_tokens[start_idx : min(len(gen_tokens), start_idx + k)]
            base_ratio = difflib.SequenceMatcher(None, sub, win).ratio()
            ratio = base_ratio * (0.5 + 0.5 * (len(win) / float(k)))
            if win and win[0] == sub[0]:
                ratio += 0.08
            if ratio > best_ratio + 1e-6 or (abs(ratio - best_ratio) <= 1e-6 and dist < best_dist):
                best_ratio = ratio
                best_dist = dist
                best_idx = max(search_from, start_idx)

    if best_idx is not None and best_ratio >= min_ratio:
        return best_idx
    return None


def _search_token_span(
    gen_words: Sequence[WordToken],
    gen_tokens: Sequence[str],
    target_tokens: Sequence[str],
    lo: int,
    hi: int,
    *,
    min_ratio: float,
    max_window_pad: int = 3,
    allow_char_sim: bool = False,
    expected_mid: float | None = None,
    max_drift: float | None = None,
) -> tuple[int, int] | None:
    """Search `gen_tokens[lo:hi]` for the sub-span best matching `target_tokens`."""
    if not target_tokens or lo >= hi:
        return None
    best_ratio = 0.0
    best_dist = float("inf")
    best_span: tuple[int, int] | None = None
    k = len(target_tokens)
    for i in range(lo, hi):
        for j in range(i + 1, min(hi, i + k + max_window_pad) + 1):
            win_mid = 0.5 * (gen_words[i].start + gen_words[j - 1].end)
            dist = abs(win_mid - expected_mid) if expected_mid is not None else 0.0
            if max_drift is not None and dist > max_drift:
                continue
            ratio = _word_span_similarity(target_tokens, gen_tokens[i:j], allow_char_sim=allow_char_sim)
            if ratio > best_ratio + 1e-6 or (abs(ratio - best_ratio) <= 1e-6 and dist < best_dist):
                best_ratio = ratio
                best_dist = dist
                best_span = (i, j)
    if best_span is not None and best_ratio >= min_ratio:
        return best_span
    return None


def _span_timestamps(
    gen_words: Sequence[WordToken],
    start_idx: int,
    end_idx: int,
    gen_duration: float,
) -> tuple[float, float, str]:
    sub_words = gen_words[start_idx:end_idx]
    pre_end = gen_words[start_idx - 1].end if start_idx > 0 else 0.0
    post_start = gen_words[end_idx].start if end_idx < len(gen_words) else gen_duration
    pre_guard = min(0.04, 0.45 * max(0.0, sub_words[0].start - pre_end)) if start_idx > 0 else min(0.04, sub_words[0].start)
    post_guard = (
        min(0.04, 0.45 * max(0.0, post_start - sub_words[-1].end))
        if end_idx < len(gen_words)
        else min(0.04, max(0.0, gen_duration - sub_words[-1].end))
    )
    start_t = max(0.0, sub_words[0].start - pre_guard)
    end_t = min(gen_duration, sub_words[-1].end + post_guard)
    return start_t, max(start_t + 0.04, end_t), " ".join(w.text for w in sub_words)


def _locate_remove_span(
    gen_words: Sequence[WordToken],
    gen_tokens: Sequence[str],
    pre_tokens: Sequence[str],
    suf_tokens: Sequence[str],
    ctx: ContextWindow,
    gen_duration: float,
    fallback_start: float,
    fallback_end: float,
    span_word_start_idx: int | None,
    span_word_end_idx: int | None,
) -> tuple[float, float, str]:
    """Locate deletion seam or unremoved target tokens across start, middle, end, and partial-anchor misses."""
    pre_resolved = (not pre_tokens) or (span_word_start_idx is not None)
    suf_resolved = (not suf_tokens) or (span_word_end_idx is not None)

    if pre_resolved and suf_resolved:
        s_idx = 0 if not pre_tokens else int(span_word_start_idx)  # type: ignore[arg-type]
        e_idx = len(gen_words) if not suf_tokens else int(span_word_end_idx)  # type: ignore[arg-type]
        if s_idx < e_idx and s_idx < len(gen_words):
            return _span_timestamps(gen_words, s_idx, e_idx, gen_duration)
        pre_end = gen_words[s_idx - 1].end if s_idx > 0 else 0.0
        post_start = gen_words[e_idx].start if e_idx < len(gen_words) else pre_end
        mid = 0.5 * (pre_end + post_start)
        return max(0.0, mid - 0.04), min(gen_duration, mid + 0.04), ""

    bound_lo = span_word_start_idx if span_word_start_idx is not None else 0
    bound_hi = span_word_end_idx if span_word_end_idx is not None else len(gen_tokens)
    sel_tokens = [w.clean_text for w in ctx.selected_words if w.clean_text]
    k = max(1, len(sel_tokens))

    # Constrain search to the immediate neighbor window of any matched anchor so a missed
    # opposite anchor never sweeps surviving context words into `extracted`.
    if pre_resolved and not suf_resolved:
        adj_lo = bound_lo
        adj_hi = min(bound_hi, bound_lo + k + 1)
    elif suf_resolved and not pre_resolved:
        adj_lo = max(bound_lo, bound_hi - (k + 1))
        adj_hi = bound_hi
    else:
        adj_lo = bound_lo
        adj_hi = bound_hi

    target_mid = 0.5 * (ctx.edit_start_in_slice + ctx.edit_end_in_slice)
    match = _search_token_span(
        gen_words,
        gen_tokens,
        sel_tokens,
        adj_lo,
        adj_hi,
        min_ratio=0.7,
        max_window_pad=2,
        allow_char_sim=True,
        expected_mid=target_mid,
    )
    if match is not None:
        return _span_timestamps(gen_words, match[0], match[1], gen_duration)

    if pre_resolved:
        pre_end = gen_words[bound_lo - 1].end if bound_lo > 0 else 0.0
        post_start = gen_words[bound_lo].start if bound_lo < len(gen_words) else pre_end
        mid = 0.5 * (pre_end + post_start)
    elif suf_resolved:
        post_start = gen_words[bound_hi].start if bound_hi < len(gen_words) else fallback_start
        pre_end = gen_words[bound_hi - 1].end if bound_hi > 0 else 0.0
        mid = 0.5 * (pre_end + post_start)
    else:
        mid = 0.5 * (fallback_start + fallback_end)
    return max(0.0, mid - 0.04), min(gen_duration, mid + 0.04), ""


def _locate_non_content_span(
    gen_words: Sequence[WordToken],
    gen_tokens: Sequence[str],
    pre_tokens: Sequence[str],
    suf_tokens: Sequence[str],
    ctx: ContextWindow,
    slice_duration: float,
    gen_duration: float,
    *,
    task: EditTask,
    remove_side: str | None = None,
) -> tuple[float, float, str]:
    """Locate non-content edit spans via high-confidence drift-bounded anchors, falling back to scaled time."""
    scale = (gen_duration / max(slice_duration, 1e-3)) if task == "speed" else 1.0
    nom_start = max(0.0, min(gen_duration, ctx.edit_start_in_slice * scale))
    nom_end = max(nom_start, min(gen_duration, ctx.edit_end_in_slice * scale))
    max_drift = (
        max(1.5, min(4.0, 0.25 * max(slice_duration, gen_duration)))
        if task == "speed"
        else max(1.2, min(2.5, 0.20 * max(slice_duration, gen_duration)))
    )

    sel_tokens = [w.clean_text for w in ctx.selected_words if w.clean_text]
    pre_idx = _match_anchor_boundary(
        gen_words,
        gen_tokens,
        pre_tokens,
        from_tail=True,
        min_ratio=0.65,
        expected_time=nom_start,
        max_drift=max_drift,
    )
    suf_idx = _match_anchor_boundary(
        gen_words,
        gen_tokens,
        suf_tokens,
        from_tail=False,
        search_from=pre_idx or 0,
        min_ratio=0.65,
        expected_time=nom_end,
        max_drift=max_drift,
    )

    s_idx: int | None = None
    e_idx: int | None = None
    if pre_tokens and suf_tokens and pre_idx is not None and suf_idx is not None and pre_idx < suf_idx:
        if not sel_tokens or (suf_idx - pre_idx) <= max(4, len(sel_tokens) * 3):
            s_idx, e_idx = pre_idx, suf_idx

    if s_idx is None or e_idx is None:
        bound_lo = pre_idx if pre_idx is not None else 0
        bound_hi = suf_idx if suf_idx is not None else len(gen_tokens)
        sel_match = _search_token_span(
            gen_words,
            gen_tokens,
            sel_tokens,
            bound_lo,
            bound_hi,
            min_ratio=0.65,
            max_window_pad=2,
            allow_char_sim=True,
            expected_mid=0.5 * (nom_start + nom_end),
            max_drift=max_drift,
        )
        if sel_match is not None:
            s_idx, e_idx = sel_match

    if s_idx is not None and e_idx is not None and s_idx < e_idx and s_idx < len(gen_words):
        sub_words = gen_words[s_idx:e_idx]
        if task == "add_nonverbal":
            pre_end = (
                gen_words[pre_idx - 1].end
                if pre_idx is not None and pre_idx > 0
                else (gen_words[s_idx - 1].end if s_idx > 0 else 0.0)
            )
            post_start = (
                gen_words[suf_idx].start
                if suf_idx is not None and suf_idx < len(gen_words)
                else (gen_words[e_idx].start if e_idx < len(gen_words) else gen_duration)
            )
            pre_gap = max(0.0, sub_words[0].start - pre_end)
            post_gap = max(0.0, post_start - sub_words[-1].end)
            side = (
                remove_side
                if remove_side in {"before", "after"}
                else (
                    "after"
                    if post_gap > ctx.post_pause_available + 0.12 and pre_gap <= ctx.pre_pause_available + 0.12
                    else "before"
                )
            )
            if side == "after":
                start_t = max(0.0, sub_words[0].start - min(0.04, 0.45 * pre_gap))
                end_t = min(gen_duration, sub_words[-1].end + min(0.6, post_gap))
            else:
                start_t = max(0.0, sub_words[0].start - min(0.6, pre_gap))
                end_t = min(gen_duration, sub_words[-1].end + min(0.04, 0.45 * post_gap))
            return start_t, max(start_t + 0.04, end_t), " ".join(w.text for w in sub_words)

        start_t, end_t, text = _span_timestamps(gen_words, s_idx, e_idx, gen_duration)
        if abs(start_t - nom_start) <= max_drift and abs(end_t - nom_end) <= max_drift:
            return start_t, end_t, text

    extra_end = min(0.6, max(0.0, gen_duration - slice_duration)) if task == "add_nonverbal" else 0.0
    fb_start = nom_start
    fb_end = min(gen_duration, nom_end + extra_end)
    matched = [w.text for w in gen_words if fb_start <= 0.5 * (w.start + w.end) <= fb_end]
    return fb_start, max(fb_start + 0.04, fb_end), " ".join(matched)


def locate_span_in_transcript(
    gen_words: Sequence[WordToken],
    ctx: ContextWindow,
    slice_duration: float,
    gen_duration: float,
    *,
    task: EditTask,
    expected_target: str,
    remove_side: str | None = None,
) -> tuple[float, float, str]:
    """Locate the edited span boundaries in generated words using prefix/suffix anchor matching."""
    fallback_start = ctx.edit_start_in_slice
    fallback_end = min(gen_duration, ctx.edit_end_in_slice * (gen_duration / max(slice_duration, 1e-3)))

    if not gen_words:
        return fallback_start, fallback_end, ""

    gen_tokens = [w.clean_text for w in gen_words]
    pre_tokens = [w.clean_text for w in ctx.prefix_words if w.clean_text]
    suf_tokens = [w.clean_text for w in ctx.suffix_words if w.clean_text]

    if task not in CONTENT_EDIT_TASKS:
        return _locate_non_content_span(
            gen_words,
            gen_tokens,
            pre_tokens,
            suf_tokens,
            ctx,
            slice_duration,
            gen_duration,
            task=task,
            remove_side=remove_side,
        )

    exp_tokens = _norm_tokens(expected_target)
    span_word_start_idx = _match_anchor_boundary(gen_words, gen_tokens, pre_tokens, from_tail=True, min_ratio=0.55)
    span_word_end_idx = _match_anchor_boundary(
        gen_words,
        gen_tokens,
        suf_tokens,
        from_tail=False,
        search_from=span_word_start_idx or 0,
        min_ratio=0.55,
    )

    if task == "remove":
        return _locate_remove_span(
            gen_words,
            gen_tokens,
            pre_tokens,
            suf_tokens,
            ctx,
            gen_duration,
            fallback_start,
            fallback_end,
            span_word_start_idx,
            span_word_end_idx,
        )

    # Constrain target fallback search strictly inside any matched anchor bounds so duplicate
    # target words cannot jump before a matched prefix or past a matched suffix.
    bound_lo = span_word_start_idx if span_word_start_idx is not None else 0
    bound_hi = span_word_end_idx if span_word_end_idx is not None else len(gen_tokens)
    if exp_tokens and (span_word_start_idx is None or span_word_end_idx is None) and bound_lo < bound_hi:
        match = _search_token_span(
            gen_words,
            gen_tokens,
            exp_tokens,
            bound_lo,
            bound_hi,
            min_ratio=0.5,
            max_window_pad=3,
        )
        if match is not None:
            if span_word_start_idx is None:
                span_word_start_idx = match[0]
            if span_word_end_idx is None:
                span_word_end_idx = match[1]

    if span_word_start_idx is None:
        span_word_start_idx = 0
    if span_word_end_idx is None:
        span_word_end_idx = len(gen_words)

    if span_word_start_idx < span_word_end_idx and span_word_start_idx < len(gen_words):
        return _span_timestamps(gen_words, span_word_start_idx, span_word_end_idx, gen_duration)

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
    aligner: str | None = None,
    language: str | None = None,
    remove_side: str | None = None,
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
            aligner=aligner,
        )
        cand_side = remove_side
        if cand_side is None and task == "add_nonverbal":
            cand_side = "after" if " after '" in cand.instruction else "before"

        loc_start, loc_end, span_text = locate_span_in_transcript(
            tr.words,
            ctx,
            ctx.slice_duration,
            cand.actual_seconds,
            task=task,
            expected_target=expected_target,
            remove_side=cand_side,
        )

        context_wer = compute_wer(expected_context, tr.text)
        if task == "remove":
            # For deletion, success means the target words disappeared and surrounding context held.
            exp_ctx_toks = _norm_tokens(expected_context)
            context_collapsed = bool(exp_ctx_toks) and (
                (not _norm_tokens(tr.text))
                or (len(exp_ctx_toks) >= 2 and context_wer >= 0.85)
            )
            removed_cleanly = (not _norm_tokens(span_text)) and (not context_collapsed)
            target_wer = 0.0 if removed_cleanly else 1.0
            target_sim = 1.0 if removed_cleanly else 0.0
        else:
            target_wer = compute_wer(expected_target, span_text)
            target_sim = difflib.SequenceMatcher(
                None,
                " ".join(_norm_tokens(expected_target)),
                " ".join(_norm_tokens(span_text)),
            ).ratio()

        target_score = max(0.0, 1.0 - min(1.0, target_wer)) * 0.5 + target_sim * 0.5
        context_score = max(0.0, 1.0 - min(1.0, context_wer))

        avail_dur = max(0.04, (ctx.span_end - ctx.span_start) + ctx.pre_pause_available + ctx.post_pause_available)
        cand_dur = max(0.04, loc_end - loc_start)
        if task in {"speed", "remove", "remove_nonverbal", "add_nonverbal"}:
            dur_fit = 1.0
        else:
            compression_ratio = cand_dur / avail_dur
            dur_fit = max(0.0, 1.0 - max(0.0, compression_ratio - 1.08) * 1.25)

        peak = float(np.max(np.abs(cand.audio_24k))) if cand.audio_24k.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(cand.audio_24k, dtype=np.float64)))) if cand.audio_24k.size else 0.0
        peak_db = 20.0 * np.log10(max(peak, 1e-7))
        rms_db = 20.0 * np.log10(max(rms, 1e-7))
        health = 1.0 if (-45.0 <= rms_db <= -3.0 and peak_db < -0.05) else 0.4
        overall = 0.60 * target_score + 0.22 * context_score + 0.10 * dur_fit + 0.08 * health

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
