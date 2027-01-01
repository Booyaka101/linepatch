"""End-to-end audio surgery orchestration shared by the FastAPI server and headless CLI."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from linepatch.align import (
    MAX_CONTEXT_WINDOW_SEC,
    ContextWindow,
    TranscriptResult,
    WordToken,
    compute_context_window,
    detect_pauses,
    find_words_for_phrase,
    suggest_phrase_splits,
    transcribe_audio,
)
from linepatch.auk_bridge import (
    CONTENT_EDIT_TASKS,
    DEFAULT_CHAIN_MAX_CHUNK_SEC,
    DEFAULT_CHAIN_OVERLAP_SEC,
    EditTask,
    build_auk_instruction,
    estimate_target_duration,
    generate_candidates,
    generate_chained_candidates,
    snap_speed_factor,
)
from linepatch.media import (
    MediaInfo,
    compute_waveform_peaks,
    export_media,
    load_audio_file,
)
from linepatch.models import ModelVariant, separate_vocals_and_accompaniment
from linepatch.splice import SpliceMetrics, prepare_and_splice_patch, splice_patch_into_buffer
from linepatch.verify import CandidateVerification, IntensityReport, analyze_vocal_intensity, verify_and_rank_candidates


logger = logging.getLogger(__name__)


@dataclass
class CandidateResult:
    index: int
    seed: int
    verification: CandidateVerification
    metrics: SpliceMetrics
    patched_audio: np.ndarray
    peaks: dict[str, Any]
    gen_audio_24k: np.ndarray
    gen_sr: int

    def to_summary(self, *, include_peaks: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "seed": self.seed,
            "verification": self.verification.to_dict(),
            "splice_metrics": self.metrics.to_dict(),
        }
        if include_peaks:
            payload["peaks"] = self.peaks
        return payload


@dataclass
class EditRecord:
    edit_id: str
    task: EditTask
    instruction: str
    context: ContextWindow
    intensity: IntensityReport
    vocal_mode: bool
    separation_backend: str | None
    model_variant: ModelVariant
    candidates: list[CandidateResult]
    selected_candidate_index: int
    preserve_duration: bool = True
    slice_start_sample: int = 0
    vocals_slice: np.ndarray | None = None
    accomp_slice: np.ndarray | None = None
    overlap_chain: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)

    @property
    def active_candidate(self) -> CandidateResult:
        for c in self.candidates:
            if c.index == self.selected_candidate_index:
                return c
        return self.candidates[0]

    def to_dict(self, *, include_peaks: bool = False) -> dict[str, Any]:
        active = self.active_candidate
        payload = {
            "edit_id": self.edit_id,
            "task": self.task,
            "instruction": self.instruction,
            "context": self.context.to_dict(),
            "intensity": self.intensity.to_dict(),
            "vocal_mode": self.vocal_mode,
            "separation_backend": self.separation_backend,
            "model_variant": self.model_variant,
            "selected_candidate_index": self.selected_candidate_index,
            "candidates": [c.to_summary(include_peaks=include_peaks) for c in self.candidates],
            "active_diff": {
                "before": self.context.selected_text,
                "after": active.verification.transcribed_target_text or active.verification.expected_target_text,
                "expected": active.verification.expected_target_text,
                "target_wer": round(active.verification.target_wer, 4),
                "context_wer": round(active.verification.context_wer, 4),
            },
        }
        if self.overlap_chain is not None:
            payload["overlap_chain"] = self.overlap_chain
        return payload


@dataclass
class ProjectSession:
    project_id: str
    media_info: MediaInfo
    original_audio: np.ndarray
    working_audio: np.ndarray
    sample_rate: int
    transcript: TranscriptResult
    intensity: IntensityReport
    undo_stack: list[tuple[np.ndarray, TranscriptResult]] = field(default_factory=list)
    redo_stack: list[tuple[np.ndarray, TranscriptResult, dict[str, Any]]] = field(default_factory=list)
    current_edit: EditRecord | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    audio_cache: dict[tuple[str, int], bytes] = field(default_factory=dict)
    spectrogram_cache: dict[tuple[str, int], bytes] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def active_patched_audio(self) -> np.ndarray:
        if self.current_edit is not None:
            return self.current_edit.active_candidate.patched_audio
        return self.working_audio

    def _invalidate_audio_cache(self, *, keep_original: bool = True) -> None:
        if keep_original:
            self.audio_cache = {k: v for k, v in self.audio_cache.items() if k[0] == "original"}
        else:
            self.audio_cache.clear()
        self.spectrogram_cache.clear()

    def _get_or_build_lru(
        self,
        cache: dict[tuple[str, int], bytes],
        key: tuple[str, int],
        builder: Callable[[], bytes],
        *,
        max_entries: int,
    ) -> bytes:
        with self.lock:
            cached = cache.pop(key, None)
            if cached is not None:
                cache[key] = cached
                return cached
        value = builder()
        with self.lock:
            cache.pop(key, None)
            while len(cache) >= max_entries:
                cache.pop(next(iter(cache)), None)
            cache[key] = value
        return value

    def get_cached_wav(self, variant_key: str, audio_arr: np.ndarray, sr: int) -> bytes:
        """Return cached PCM_16 WAV bytes for `(variant_key, id(audio_arr))` with a 6-entry LRU cap."""
        from linepatch.media import encode_wav_bytes

        return self._get_or_build_lru(
            self.audio_cache,
            (variant_key, id(audio_arr)),
            lambda: encode_wav_bytes(audio_arr, sr, subtype="PCM_16"),
            max_entries=6,
        )

    def get_cached_spectrogram(
        self,
        cache_key: tuple[str, int],
        builder: Callable[[], bytes],
    ) -> bytes:
        """Return cached spectrogram JSON bytes with a dedicated 12-entry LRU cap."""
        return self._get_or_build_lru(
            self.spectrogram_cache,
            cache_key,
            builder,
            max_entries=12,
        )

    def to_load_payload(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "media_info": self.media_info.to_dict(),
            "transcript": self.transcript.to_dict(),
            "intensity": self.intensity.to_dict(),
            "original_peaks": compute_waveform_peaks(self.original_audio, self.sample_rate),
            "patched_peaks": compute_waveform_peaks(self.active_patched_audio, self.sample_rate),
            "has_pending_edit": self.current_edit is not None,
            "current_edit": self.current_edit.to_dict() if self.current_edit else None,
            "undo_depth": len(self.undo_stack),
            "redo_depth": len(self.redo_stack),
            "history": self.history,
        }


class ProjectStore:
    """Thread-safe in-memory workbench session store with bounded LRU capacity."""

    def __init__(self, max_sessions: int = 8) -> None:
        self._sessions: dict[str, ProjectSession] = {}
        self._max_sessions = max(1, int(max_sessions))
        self._lock = threading.Lock()

    def create_session(self, session: ProjectSession) -> ProjectSession:
        with self._lock:
            self._sessions.pop(session.project_id, None)
            self._sessions[session.project_id] = session
            while len(self._sessions) > self._max_sessions:
                oldest_id = next(iter(self._sessions))
                if oldest_id == session.project_id:
                    break
                evicted = self._sessions.pop(oldest_id, None)
                if evicted is not None:
                    evicted.audio_cache.clear()
                    evicted.spectrogram_cache.clear()
        return session

    def get(self, project_id: str) -> ProjectSession:
        with self._lock:
            sess = self._sessions.pop(project_id, None)
            if sess is not None:
                self._sessions[project_id] = sess
        if sess is None:
            raise KeyError(f"Unknown project session '{project_id}'.")
        return sess


def load_project(
    path: str | Path,
    *,
    whisper_model: str = "small",
    whisper_device: str = "auto",
    language: str | None = None,
    use_whisperx: bool = False,
    aligner: str | None = None,
) -> ProjectSession:
    """Load local media, align words with faster-whisper, detect pauses & shouting intensity."""
    audio, sr, info = load_audio_file(path)
    transcript = transcribe_audio(
        audio,
        sr,
        model_size=whisper_model,
        device=whisper_device,
        language=language,
        use_whisperx=use_whisperx,
        aligner=aligner,
    )
    intensity = analyze_vocal_intensity(audio, sr)
    return ProjectSession(
        project_id=uuid.uuid4().hex[:12],
        media_info=info,
        original_audio=audio,
        working_audio=audio.copy(),
        sample_rate=sr,
        transcript=transcript,
        intensity=intensity,
    )


def _resolve_task_anchor(
    task: EditTask,
    ctx: ContextWindow,
    anchor: str | None,
    remove_side: str | None,
) -> tuple[str | None, str | None]:
    """Resolve implicit task anchors cleanly so preview and execution never diverge."""
    explicit = (anchor or "").strip()
    if explicit:
        return explicit, remove_side
    if task in {"insert_before", "insert_after", "add_nonverbal"}:
        return ctx.selected_text, remove_side
    if task == "remove":
        if remove_side == "after":
            resolved = ctx.prefix_words[-1].text if ctx.prefix_words else None
        else:
            resolved = ctx.suffix_words[0].text if ctx.suffix_words else None
        return resolved, (remove_side if resolved is not None else None)
    return ctx.selected_text, remove_side


def _prepare_edit_plan(
    audio: np.ndarray,
    sr: int,
    transcript: TranscriptResult,
    *,
    start_word_idx: int,
    end_word_idx: int,
    task: EditTask,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
) -> tuple[ContextWindow, str, float, IntensityReport]:
    """Compute context bounds, AuK instruction, target duration, and shouting advisory."""
    ctx = compute_context_window(
        transcript.words,
        transcript.pauses,
        audio,
        sr,
        audio.shape[1] / float(sr),
        start_word_idx,
        end_word_idx,
    )
    resolved_anchor, resolved_side = _resolve_task_anchor(task, ctx, anchor, remove_side)
    instruction = build_auk_instruction(
        task,
        old_text=ctx.selected_text,
        new_text=new_text,
        anchor=resolved_anchor,
        remove_side=resolved_side,
        pitch_semitones=pitch_semitones,
        speed_factor=speed_factor,
        volume_db=volume_db,
        nonverbal_target=nonverbal_target,
    )
    s_idx = max(0, int(round(ctx.span_start * sr)))
    e_idx = min(audio.shape[1], int(round(ctx.span_end * sr)))
    span_intensity = analyze_vocal_intensity(audio[:, s_idx:e_idx], sr)
    gen_seconds = estimate_target_duration(
        task,
        ctx.slice_duration,
        ctx.context_transcript,
        old_text=ctx.selected_text,
        new_text=new_text,
        speed_factor=speed_factor,
    )
    return ctx, instruction, gen_seconds, span_intensity


def preview_edit_plan(
    session: ProjectSession,
    *,
    start_word_idx: int,
    end_word_idx: int,
    task: EditTask,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
) -> dict[str, Any]:
    """Compute <=24s context bounds, instruction string, and shouting advisory without running GPU."""
    ctx, instruction, gen_seconds, span_intensity = _prepare_edit_plan(
        session.working_audio,
        session.sample_rate,
        session.transcript,
        start_word_idx=start_word_idx,
        end_word_idx=end_word_idx,
        task=task,
        new_text=new_text,
        anchor=anchor,
        remove_side=remove_side,
        pitch_semitones=pitch_semitones,
        speed_factor=speed_factor,
        volume_db=volume_db,
        nonverbal_target=nonverbal_target,
    )
    return {
        "context": ctx.to_dict(),
        "instruction": instruction,
        "estimated_gen_seconds": round(gen_seconds, 3),
        "intensity": span_intensity.to_dict(),
    }


def _splice_candidate_audio(
    working_audio: np.ndarray,
    sr: int,
    ctx: ContextWindow,
    gen_audio_24k: np.ndarray,
    gen_sr: int,
    ver: CandidateVerification,
    *,
    task: EditTask = "replace",
    effective_vocal_mode: bool,
    vocals_slice: np.ndarray | None,
    accomp_slice: np.ndarray | None,
    slice_s: int,
    fade_ms: float,
    preserve_duration: bool,
    eq_strength: float = 0.65,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
) -> tuple[np.ndarray, SpliceMetrics]:
    apply_loudness_match = task != "remove"
    preserve_relative_loudness = task == "volume"
    replace_with_room_tone = task == "remove" and preserve_duration

    if effective_vocal_mode and vocals_slice is not None and accomp_slice is not None:
        patched_vocals, v_metrics = prepare_and_splice_patch(
            vocals_slice,
            sr,
            gen_audio_24k,
            gen_sr,
            slice_start_sec=0.0,
            slice_end_sec=vocals_slice.shape[1] / float(sr),
            orig_edit_start_sec=ctx.edit_start_in_slice,
            orig_edit_end_sec=ctx.edit_end_in_slice,
            gen_span_start_sec=ver.located_span_start,
            gen_span_end_sec=ver.located_span_end,
            fade_ms=fade_ms,
            preserve_duration=True,
            pre_pause_available_sec=ctx.pre_pause_available,
            post_pause_available_sec=ctx.post_pause_available,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
            apply_loudness_match=apply_loudness_match,
            preserve_relative_loudness=preserve_relative_loudness,
            replace_with_room_tone=replace_with_room_tone,
        )
        remixed_slice = np.clip(patched_vocals + accomp_slice, -1.0, 1.0).astype(np.float32)
        e_in_s = v_metrics.edit_start_sample
        e_in_e = v_metrics.edit_end_sample
        return splice_patch_into_buffer(
            working_audio,
            sr,
            remixed_slice[:, e_in_s:e_in_e],
            slice_s + e_in_s,
            slice_s + e_in_e,
            fade_ms=fade_ms,
            preserve_duration=True,
            ref_lufs=v_metrics.ref_lufs,
            before_lufs=v_metrics.patch_lufs_before,
            after_lufs=v_metrics.patch_lufs_after,
            gain_db=v_metrics.gain_applied_db,
            eq_applied=v_metrics.eq_applied,
            hf_air_applied=v_metrics.hf_air_applied,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
        )

    return prepare_and_splice_patch(
        working_audio,
        sr,
        gen_audio_24k,
        gen_sr,
        slice_start_sec=ctx.slice_start,
        slice_end_sec=ctx.slice_end,
        orig_edit_start_sec=ctx.span_start,
        orig_edit_end_sec=ctx.span_end,
        gen_span_start_sec=ver.located_span_start,
        gen_span_end_sec=ver.located_span_end,
        fade_ms=fade_ms,
        preserve_duration=preserve_duration,
        pre_pause_available_sec=ctx.pre_pause_available,
        post_pause_available_sec=ctx.post_pause_available,
        eq_strength=eq_strength,
        start_offset_ms=start_offset_ms,
        end_offset_ms=end_offset_ms,
        apply_loudness_match=apply_loudness_match,
        preserve_relative_loudness=preserve_relative_loudness,
        replace_with_room_tone=replace_with_room_tone,
    )


def _prepare_slice_and_stems(
    audio: np.ndarray,
    sr: int,
    ctx: ContextWindow,
    *,
    task: EditTask,
    vocal_mode: bool,
    model_variant: ModelVariant,
    auto_download: bool,
) -> tuple[int, np.ndarray, bool, str | None, np.ndarray | None, np.ndarray | None]:
    """Slice audio to `ctx` and run optional vocal separation."""
    effective_vocal_mode = vocal_mode or (task == "lyric_edit")
    slice_s = max(0, int(round(ctx.slice_start * sr)))
    slice_e = min(audio.shape[1], int(round(ctx.slice_end * sr)))
    slice_audio = audio[:, slice_s:slice_e]
    if not effective_vocal_mode:
        return slice_s, slice_audio, False, None, None, None
    vocals_slice, accomp_slice, sep_backend = separate_vocals_and_accompaniment(
        slice_audio,
        sr,
        variant=model_variant,
        auto_download=auto_download,
    )
    return slice_s, vocals_slice, True, sep_backend, vocals_slice, accomp_slice


def _verify_splice_and_record(
    session: ProjectSession,
    audio: np.ndarray,
    sr: int,
    *,
    ctx: ContextWindow,
    task: EditTask,
    instruction: str,
    span_intensity: IntensityReport,
    takes: list[Any],
    new_text: str | None,
    effective_vocal_mode: bool,
    sep_backend: str | None,
    vocals_slice: np.ndarray | None,
    accomp_slice: np.ndarray | None,
    slice_s: int,
    model_variant: ModelVariant,
    fade_ms: float,
    preserve_duration: bool,
    eq_strength: float,
    start_offset_ms: float,
    end_offset_ms: float,
    whisper_model: str,
    whisper_device: str,
    use_whisperx: bool,
    aligner: str | None,
    chain_by_idx: dict[int, Any] | None = None,
    chain_meta: dict[str, Any] | None = None,
) -> EditRecord:
    """Verify generated takes, splice into `audio`, and store the pending EditRecord."""
    verifications = verify_and_rank_candidates(
        takes,
        ctx,
        task=task,
        new_text=new_text,
        whisper_model=whisper_model,
        whisper_device=whisper_device,
        use_whisperx=use_whisperx,
        aligner=aligner,
        language=session.transcript.language,
    )
    take_by_idx = {t.index: t for t in takes}
    candidate_results: list[CandidateResult] = []
    for ver in verifications:
        take = take_by_idx[ver.candidate_index]
        patched_full, metrics = _splice_candidate_audio(
            audio,
            sr,
            ctx,
            take.audio_24k,
            take.sample_rate,
            ver,
            task=task,
            effective_vocal_mode=effective_vocal_mode,
            vocals_slice=vocals_slice,
            accomp_slice=accomp_slice,
            slice_s=slice_s,
            fade_ms=fade_ms,
            preserve_duration=preserve_duration,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
        )
        peaks = compute_waveform_peaks(patched_full, sr)
        candidate_results.append(
            CandidateResult(
                index=take.index,
                seed=take.seed,
                verification=ver,
                metrics=metrics,
                patched_audio=patched_full,
                peaks=peaks,
                gen_audio_24k=take.audio_24k,
                gen_sr=take.sample_rate,
            )
        )

    best_idx = candidate_results[0].index
    overlap_chain: dict[str, Any] | None = None
    if chain_by_idx is not None:
        overlap_chain = {
            **(chain_meta or {}),
            "active_take": chain_by_idx[best_idx].to_summary(),
            "takes": [chain_by_idx[c.index].to_summary() for c in candidate_results],
        }
    record = EditRecord(
        edit_id=uuid.uuid4().hex[:10],
        task=task,
        instruction=instruction,
        context=ctx,
        intensity=span_intensity,
        vocal_mode=effective_vocal_mode,
        separation_backend=sep_backend,
        model_variant=model_variant,
        candidates=candidate_results,
        selected_candidate_index=best_idx,
        preserve_duration=preserve_duration,
        slice_start_sample=slice_s,
        vocals_slice=vocals_slice,
        accomp_slice=accomp_slice,
        overlap_chain=overlap_chain,
    )
    session.current_edit = record
    session._invalidate_audio_cache()
    return record


def execute_edit(
    session: ProjectSession,
    *,
    start_word_idx: int,
    end_word_idx: int,
    task: EditTask,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
    vocal_mode: bool = False,
    model_variant: ModelVariant = "flash",
    num_takes: int = 2,
    seeds: list[int] | None = None,
    preserve_duration: bool = True,
    fade_ms: float = 35.0,
    eq_strength: float = 0.65,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
    whisper_model: str = "small",
    whisper_device: str = "cpu",
    use_whisperx: bool = False,
    aligner: str | None = None,
    auto_download: bool = False,
) -> EditRecord:
    """Run full surgical edit: <=24s slice -> optional vocal isolation -> AuK takes -> verify -> splice."""
    with session.lock:
        audio = session.working_audio
        sr = session.sample_rate

        ctx, instruction, gen_seconds, span_intensity = _prepare_edit_plan(
            audio,
            sr,
            session.transcript,
            start_word_idx=start_word_idx,
            end_word_idx=end_word_idx,
            task=task,
            new_text=new_text,
            anchor=anchor,
            remove_side=remove_side,
            pitch_semitones=pitch_semitones,
            speed_factor=speed_factor,
            volume_db=volume_db,
            nonverbal_target=nonverbal_target,
        )
        slice_s, auk_input_slice, effective_vocal_mode, sep_backend, vocals_slice, accomp_slice = (
            _prepare_slice_and_stems(
                audio,
                sr,
                ctx,
                task=task,
                vocal_mode=vocal_mode,
                model_variant=model_variant,
                auto_download=auto_download,
            )
        )
        takes = generate_candidates(
            auk_input_slice,
            sr,
            instruction,
            gen_seconds,
            variant=model_variant,
            num_takes=num_takes,
            seeds=seeds,
            auto_download=auto_download,
        )
        return _verify_splice_and_record(
            session,
            audio,
            sr,
            ctx=ctx,
            task=task,
            instruction=instruction,
            span_intensity=span_intensity,
            takes=takes,
            new_text=new_text,
            effective_vocal_mode=effective_vocal_mode,
            sep_backend=sep_backend,
            vocals_slice=vocals_slice,
            accomp_slice=accomp_slice,
            slice_s=slice_s,
            model_variant=model_variant,
            fade_ms=fade_ms,
            preserve_duration=preserve_duration,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            use_whisperx=use_whisperx,
            aligner=aligner,
        )


def resplice_pending_edit(
    session: ProjectSession,
    *,
    candidate_index: int | None = None,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
    fade_ms: float = 35.0,
    eq_strength: float = 0.65,
) -> EditRecord:
    """Re-splice an already-generated candidate on CPU with fine boundary/crossfade/EQ adjustments."""
    with session.lock:
        if session.current_edit is None:
            raise ValueError("No pending edit to resplice.")
        edit = session.current_edit
        target_idx = edit.selected_candidate_index if candidate_index is None else int(candidate_index)
        cand = next((c for c in edit.candidates if c.index == target_idx), None)
        if cand is None:
            raise ValueError(f"Candidate {target_idx} not found.")
        edit.selected_candidate_index = target_idx

        patched_full, metrics = _splice_candidate_audio(
            session.working_audio,
            session.sample_rate,
            edit.context,
            cand.gen_audio_24k,
            cand.gen_sr,
            cand.verification,
            task=edit.task,
            effective_vocal_mode=edit.vocal_mode,
            vocals_slice=edit.vocals_slice,
            accomp_slice=edit.accomp_slice,
            slice_s=edit.slice_start_sample,
            fade_ms=fade_ms,
            preserve_duration=edit.preserve_duration,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
        )
        cand.patched_audio = patched_full
        cand.metrics = metrics
        cand.peaks = compute_waveform_peaks(patched_full, session.sample_rate)
        session._invalidate_audio_cache()
        return edit


def execute_overlap_chained_edit(
    session: ProjectSession,
    *,
    start_word_idx: int,
    end_word_idx: int,
    task: EditTask,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
    vocal_mode: bool = False,
    model_variant: ModelVariant = "flash",
    num_takes: int = 2,
    seeds: list[int] | None = None,
    preserve_duration: bool = True,
    fade_ms: float = 35.0,
    eq_strength: float = 0.65,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
    whisper_model: str = "small",
    whisper_device: str = "cpu",
    use_whisperx: bool = False,
    aligner: str | None = None,
    max_chunk_sec: float = DEFAULT_CHAIN_MAX_CHUNK_SEC,
    overlap_sec: float = DEFAULT_CHAIN_OVERLAP_SEC,
    auto_download: bool = False,
) -> EditRecord:
    """Apply a >24s non-content edit via boundary-conditioned overlap-add chaining across AuK chunks."""
    if task in CONTENT_EDIT_TASKS:
        raise ValueError(
            "Content/lyric word replacement across >24s spans must be applied to individual phrase splits "
            "so each replacement phrase aligns cleanly."
        )
    with session.lock:
        audio = session.working_audio
        sr = session.sample_rate
        total_dur = audio.shape[1] / float(sr)
        words = session.transcript.words
        pauses = session.transcript.pauses
        if not words or not (0 <= start_word_idx <= end_word_idx < len(words)):
            raise ValueError(
                f"Word indices [{start_word_idx}, {end_word_idx}] out of range for {len(words)} words."
            )

        raw_span_dur = max(0.0, words[end_word_idx].end - words[start_word_idx].start)
        ctx = compute_context_window(
            words,
            pauses,
            audio,
            sr,
            total_dur,
            start_word_idx,
            end_word_idx,
            max_window_sec=max(MAX_CONTEXT_WINDOW_SEC, raw_span_dur + 4.0),
            target_pad_sec=2.0,
            enforce_span_limit=False,
        )
        resolved_anchor, resolved_side = _resolve_task_anchor(task, ctx, anchor, remove_side)
        instruction = build_auk_instruction(
            task,
            old_text=ctx.selected_text,
            new_text=new_text,
            anchor=resolved_anchor,
            remove_side=resolved_side,
            pitch_semitones=pitch_semitones,
            speed_factor=speed_factor,
            volume_db=volume_db,
            nonverbal_target=nonverbal_target,
        )
        s_idx = max(0, int(round(ctx.span_start * sr)))
        e_idx = min(audio.shape[1], int(round(ctx.span_end * sr)))
        span_intensity = analyze_vocal_intensity(audio[:, s_idx:e_idx], sr)

        slice_s, auk_input_slice, effective_vocal_mode, sep_backend, vocals_slice, accomp_slice = (
            _prepare_slice_and_stems(
                audio,
                sr,
                ctx,
                task=task,
                vocal_mode=vocal_mode,
                model_variant=model_variant,
                auto_download=auto_download,
            )
        )
        pause_centers_in_slice = [
            p.center - ctx.slice_start
            for p in pauses
            if ctx.slice_start < p.center < ctx.slice_end
        ]
        gen_ratio = (1.0 / snap_speed_factor(speed_factor or 1.25)) if task == "speed" else 1.0
        takes, chains = generate_chained_candidates(
            auk_input_slice,
            sr,
            instruction,
            variant=model_variant,
            num_takes=num_takes,
            seeds=seeds,
            max_chunk_sec=max_chunk_sec,
            overlap_sec=overlap_sec,
            pause_centers_sec=pause_centers_in_slice,
            auto_download=auto_download,
            gen_seconds_ratio=gen_ratio,
        )
        return _verify_splice_and_record(
            session,
            audio,
            sr,
            ctx=ctx,
            task=task,
            instruction=instruction,
            span_intensity=span_intensity,
            takes=takes,
            new_text=new_text,
            effective_vocal_mode=effective_vocal_mode,
            sep_backend=sep_backend,
            vocals_slice=vocals_slice,
            accomp_slice=accomp_slice,
            slice_s=slice_s,
            model_variant=model_variant,
            fade_ms=fade_ms,
            preserve_duration=preserve_duration,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            use_whisperx=use_whisperx,
            aligner=aligner,
            chain_by_idx={c.index: c for c in chains},
            chain_meta={"max_chunk_sec": float(max_chunk_sec), "overlap_sec": float(overlap_sec)},
        )


def execute_batch_split_edit(
    session: ProjectSession,
    *,
    start_word_idx: int,
    end_word_idx: int,
    task: EditTask,
    use_overlap_chain: bool = False,
    **edit_kwargs: Any,
) -> dict[str, Any]:
    """Automatically split a >24s selection at pauses and apply edits sequentially (or overlap-chain)."""
    if use_overlap_chain:
        rec = execute_overlap_chained_edit(
            session,
            start_word_idx=start_word_idx,
            end_word_idx=end_word_idx,
            task=task,
            **edit_kwargs,
        )
        payload = commit_pending_edit(session, realign=False)
        payload["overlap_chain"] = rec.overlap_chain
        payload["batch_splits"] = [
            {
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "duration_sec": chunk["duration_sec"],
                "instruction": rec.instruction,
                "winner_score": round(rec.active_candidate.verification.overall_score, 4),
            }
            for chunk in (rec.overlap_chain or {}).get("active_take", {}).get("chunks", [])
        ]
        return payload

    if task in CONTENT_EDIT_TASKS:
        raise ValueError(
            "Content/lyric word replacement across >24s spans must be applied to individual phrase splits "
            "so each replacement phrase aligns cleanly."
        )
    words = session.transcript.words
    pauses = session.transcript.pauses
    splits = suggest_phrase_splits(words, pauses, start_word_idx, end_word_idx)
    if not splits:
        raise ValueError("Could not compute phrase splits for the selected span.")

    applied: list[dict[str, Any]] = []
    for chunk in splits:
        rec = execute_edit(
            session,
            start_word_idx=int(chunk["start_word_idx"]),
            end_word_idx=int(chunk["end_word_idx"]),
            task=task,
            **edit_kwargs,
        )
        applied.append(
            {
                "start_word_idx": chunk["start_word_idx"],
                "end_word_idx": chunk["end_word_idx"],
                "duration_sec": chunk["duration_sec"],
                "instruction": rec.instruction,
                "winner_score": round(rec.active_candidate.verification.overall_score, 4),
            }
        )
        commit_pending_edit(session, realign=False)

    payload = session.to_load_payload()
    payload["batch_splits"] = applied
    return payload


def select_candidate(session: ProjectSession, candidate_index: int) -> EditRecord:
    with session.lock:
        if session.current_edit is None:
            raise ValueError("No pending edit to select a candidate from.")
        valid = {c.index for c in session.current_edit.candidates}
        if candidate_index not in valid:
            raise ValueError(f"Candidate {candidate_index} not found (available: {sorted(valid)}).")
        session.current_edit.selected_candidate_index = candidate_index
        if session.current_edit.overlap_chain is not None:
            takes_list = session.current_edit.overlap_chain.get("takes") or []
            matched = next((t for t in takes_list if t.get("index") == candidate_index), None)
            if matched is not None:
                session.current_edit.overlap_chain["active_take"] = matched
        session.audio_cache = {k: v for k, v in session.audio_cache.items() if k[0] != "patched"}
        session.spectrogram_cache = {
            k: v for k, v in session.spectrogram_cache.items() if not k[0].endswith(":patched")
        }
        return session.current_edit


def discard_pending_edit(session: ProjectSession) -> dict[str, Any]:
    """Clear any uncommitted edit draft without altering committed undo history."""
    with session.lock:
        session.current_edit = None
        session._invalidate_audio_cache()
        return session.to_load_payload()


def _shift_word(word: WordToken, delta_sec: float, index: int) -> WordToken:
    start = max(0.0, word.start + delta_sec)
    end = max(start, word.end + delta_sec)
    return WordToken(index=index, text=word.text, start=start, end=end, probability=word.probability)


def _update_transcript_after_commit(
    transcript: TranscriptResult,
    edit: EditRecord,
    active_cand: CandidateResult,
    sample_rate: int,
) -> TranscriptResult:
    """Sync word tokens and timestamps after committing without re-running Whisper."""
    words = list(transcript.words)
    selected = edit.context.selected_words
    metrics = active_cand.metrics
    delta_sec = metrics.duration_delta_samples / float(sample_rate)

    if words and selected:
        start_idx = selected[0].index
        end_idx = selected[-1].index
        if 0 <= start_idx <= end_idx < len(words):
            if edit.task in CONTENT_EDIT_TASKS:
                if edit.task == "remove":
                    new_tokens: list[str] = []
                else:
                    target_text = (
                        active_cand.verification.expected_target_text
                        or active_cand.verification.transcribed_target_text
                        or ""
                    )
                    new_tokens = [tok for tok in target_text.split() if tok]

                span_start_t = max(0.0, metrics.fade_in_start_sample / float(sample_rate))
                adj_end_out = metrics.edit_end_sample + metrics.duration_delta_samples
                span_end_t = max(span_start_t, adj_end_out / float(sample_rate))

                inserted: list[WordToken] = []
                n_tok = len(new_tokens)
                for i, tok in enumerate(new_tokens):
                    w_start = span_start_t + (span_end_t - span_start_t) * (i / n_tok)
                    w_end = span_start_t + (span_end_t - span_start_t) * ((i + 1) / n_tok)
                    inserted.append(
                        WordToken(
                            index=start_idx + i,
                            text=tok,
                            start=float(w_start),
                            end=float(max(w_start, w_end)),
                            probability=1.0,
                        )
                    )
                combined = list(words[:start_idx]) + inserted + [
                    _shift_word(w, delta_sec, 0) for w in words[end_idx + 1 :]
                ]
            else:
                # Non-content tasks preserve word count/indices so batch-split chunks stay aligned.
                combined = list(words[: end_idx + 1]) + [
                    _shift_word(w, delta_sec, 0) for w in words[end_idx + 1 :]
                ]

            words = [
                WordToken(index=i, text=w.text, start=w.start, end=w.end, probability=w.probability)
                for i, w in enumerate(combined)
            ]

    new_text = (
        " ".join(w.text for w in words).strip()
        if words
        else ("" if (transcript.words and edit.task in CONTENT_EDIT_TASKS) else transcript.text)
    )
    new_pauses = (
        detect_pauses(words, active_cand.patched_audio, sample_rate)
        if active_cand.patched_audio is not None
        else list(transcript.pauses)
    )
    return TranscriptResult(
        language=transcript.language,
        language_probability=transcript.language_probability,
        text=new_text,
        words=words,
        pauses=new_pauses,
        backend=transcript.backend,
        fallback_reason=transcript.fallback_reason,
    )


def commit_pending_edit(
    session: ProjectSession,
    *,
    realign: bool = False,
    whisper_model: str = "small",
    use_whisperx: bool = False,
    aligner: str | None = None,
) -> dict[str, Any]:
    """Commit the active candidate to `working_audio` and push previous state onto undo stack."""
    with session.lock:
        if session.current_edit is None:
            raise ValueError("No pending edit to commit.")
        edit = session.current_edit
        active = edit.active_candidate
        session.undo_stack.append((session.working_audio, session.transcript))
        session.redo_stack.clear()
        session.working_audio = active.patched_audio
        history_entry: dict[str, Any] = {
            "edit_id": edit.edit_id,
            "task": edit.task,
            "instruction": edit.instruction,
            "before": edit.context.selected_text,
            "after": active.verification.transcribed_target_text or active.verification.expected_target_text,
            "candidate_index": active.index,
            "score": round(float(active.verification.overall_score), 4),
            "target_wer": round(float(active.verification.target_wer), 4),
            "lufs_shift": round(float(active.metrics.patch_lufs_after - active.metrics.patch_lufs_before), 2),
        }
        if edit.overlap_chain is not None:
            history_entry["overlap_chain"] = dict(edit.overlap_chain)
        session.history.append(history_entry)
        if realign:
            session.transcript = transcribe_audio(
                session.working_audio,
                session.sample_rate,
                model_size=whisper_model,
                device="cpu",
                language=session.transcript.language,
                use_whisperx=use_whisperx,
                aligner=aligner,
            )
        else:
            session.transcript = _update_transcript_after_commit(
                session.transcript,
                edit,
                active,
                session.sample_rate,
            )
        session.current_edit = None
        session._invalidate_audio_cache()
        return session.to_load_payload()


def undo_last_commit(session: ProjectSession) -> dict[str, Any]:
    with session.lock:
        if session.current_edit is not None:
            session.current_edit = None
            session._invalidate_audio_cache()
            return session.to_load_payload()
        if not session.undo_stack:
            raise ValueError("Nothing to undo.")
        prev_audio, prev_transcript = session.undo_stack.pop()
        hist_entry = session.history.pop() if session.history else {}
        session.redo_stack.append((session.working_audio, session.transcript, hist_entry))
        session.working_audio = prev_audio
        session.transcript = prev_transcript
        session._invalidate_audio_cache()
        return session.to_load_payload()


def redo_last_edit(session: ProjectSession) -> dict[str, Any]:
    """Re-apply the most recently undone commit onto `working_audio`."""
    with session.lock:
        if not session.redo_stack:
            raise ValueError("Nothing to redo.")
        next_audio, next_transcript, hist_entry = session.redo_stack.pop()
        session.undo_stack.append((session.working_audio, session.transcript))
        session.working_audio = next_audio
        session.transcript = next_transcript
        if hist_entry:
            session.history.append(hist_entry)
        session.current_edit = None
        session._invalidate_audio_cache()
        return session.to_load_payload()


def export_session_audio(session: ProjectSession, output_path: str | Path) -> Path:
    audio = session.active_patched_audio
    return export_media(
        audio,
        session.sample_rate,
        output_path,
        source_path=session.media_info.path,
        has_video=session.media_info.has_video,
        wav_subtype=session.media_info.subtype,
    )


def resolve_span_indices(
    session: ProjectSession,
    *,
    phrase: str | None = None,
    occurrence: int = 0,
    start_word: int | None = None,
    end_word: int | None = None,
) -> tuple[int, int]:
    if start_word is not None:
        ew = end_word if end_word is not None else start_word
        return int(start_word), int(ew)
    if phrase:
        return find_words_for_phrase(session.transcript.words, phrase, occurrence=occurrence)
    raise ValueError("Provide either `--span` phrase or `--start-word`/`--end-word` indices.")
