"""End-to-end audio surgery orchestration shared by the FastAPI server and headless CLI."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from linepatch.align import (
    ContextWindow,
    TranscriptResult,
    compute_context_window,
    detect_pauses,
    find_words_for_phrase,
    transcribe_audio,
)
from linepatch.auk_bridge import (
    EditTask,
    build_auk_instruction,
    estimate_target_duration,
    generate_candidates,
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
    created_at: float = field(default_factory=time.time)

    @property
    def active_candidate(self) -> CandidateResult:
        for c in self.candidates:
            if c.index == self.selected_candidate_index:
                return c
        return self.candidates[0]

    def to_dict(self, *, include_peaks: bool = False) -> dict[str, Any]:
        active = self.active_candidate
        return {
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
    current_edit: EditRecord | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def active_patched_audio(self) -> np.ndarray:
        if self.current_edit is not None:
            return self.current_edit.active_candidate.patched_audio
        return self.working_audio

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
            "history": self.history,
        }


class ProjectStore:
    """Thread-safe in-memory workbench session store."""

    def __init__(self) -> None:
        self._sessions: dict[str, ProjectSession] = {}
        self._lock = threading.Lock()

    def create_session(self, session: ProjectSession) -> ProjectSession:
        with self._lock:
            self._sessions[session.project_id] = session
        return session

    def get(self, project_id: str) -> ProjectSession:
        with self._lock:
            sess = self._sessions.get(project_id)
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
    ctx = compute_context_window(
        session.transcript.words,
        session.transcript.pauses,
        session.working_audio,
        session.sample_rate,
        session.working_audio.shape[1] / float(session.sample_rate),
        start_word_idx,
        end_word_idx,
    )
    instruction = build_auk_instruction(
        task,
        old_text=ctx.selected_text,
        new_text=new_text,
        anchor=anchor or (ctx.suffix_words[0].text if ctx.suffix_words else ctx.selected_text),
        remove_side=remove_side,
        pitch_semitones=pitch_semitones,
        speed_factor=speed_factor,
        volume_db=volume_db,
        nonverbal_target=nonverbal_target,
    )
    s_idx = max(0, int(round(ctx.span_start * session.sample_rate)))
    e_idx = min(session.working_audio.shape[1], int(round(ctx.span_end * session.sample_rate)))
    span_intensity = analyze_vocal_intensity(session.working_audio[:, s_idx:e_idx], session.sample_rate)
    gen_seconds = estimate_target_duration(
        task,
        ctx.slice_duration,
        ctx.context_transcript,
        old_text=ctx.selected_text,
        new_text=new_text,
        speed_factor=speed_factor,
    )
    return {
        "context": ctx.to_dict(),
        "instruction": instruction,
        "estimated_gen_seconds": round(gen_seconds, 3),
        "intensity": span_intensity.to_dict(),
    }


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
    whisper_model: str = "small",
    whisper_device: str = "cpu",
    use_whisperx: bool = False,
    auto_download: bool = False,
) -> EditRecord:
    """Run full surgical edit: <=24s slice -> optional vocal isolation -> AuK takes -> verify -> splice."""
    with session.lock:
        audio = session.working_audio
        sr = session.sample_rate
        total_dur = audio.shape[1] / float(sr)

        ctx = compute_context_window(
            session.transcript.words,
            session.transcript.pauses,
            audio,
            sr,
            total_dur,
            start_word_idx,
            end_word_idx,
        )

        # Lyric Mode always forces Vocal Mode semantics unless explicitly kept speech-only.
        effective_vocal_mode = vocal_mode or (task == "lyric_edit")
        instruction = build_auk_instruction(
            task,
            old_text=ctx.selected_text,
            new_text=new_text,
            anchor=anchor or (ctx.suffix_words[0].text if ctx.suffix_words else ctx.selected_text),
            remove_side=remove_side,
            pitch_semitones=pitch_semitones,
            speed_factor=speed_factor,
            volume_db=volume_db,
            nonverbal_target=nonverbal_target,
        )
        gen_seconds = estimate_target_duration(
            task,
            ctx.slice_duration,
            ctx.context_transcript,
            old_text=ctx.selected_text,
            new_text=new_text,
            speed_factor=speed_factor,
        )

        slice_s = max(0, int(round(ctx.slice_start * sr)))
        slice_e = min(audio.shape[1], int(round(ctx.slice_end * sr)))
        slice_audio = audio[:, slice_s:slice_e]

        span_s = max(0, int(round(ctx.span_start * sr)))
        span_e = min(audio.shape[1], int(round(ctx.span_end * sr)))
        span_intensity = analyze_vocal_intensity(audio[:, span_s:span_e], sr)

        sep_backend: str | None = None
        vocals_slice: np.ndarray | None = None
        accomp_slice: np.ndarray | None = None
        auk_input_slice = slice_audio

        if effective_vocal_mode:
            vocals_slice, accomp_slice, sep_backend = separate_vocals_and_accompaniment(slice_audio, sr)
            auk_input_slice = vocals_slice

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

        verifications = verify_and_rank_candidates(
            takes,
            ctx,
            task=task,
            new_text=new_text,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            use_whisperx=use_whisperx,
            language=session.transcript.language,
        )
        take_by_idx = {t.index: t for t in takes}

        candidate_results: list[CandidateResult] = []
        for ver in verifications:
            take = take_by_idx[ver.candidate_index]
            if effective_vocal_mode and vocals_slice is not None and accomp_slice is not None:
                # Splice patched vocal cleanly into isolated vocal stem, remix with accompaniment,
                # then splice only the edit window back into untouched master stereo audio.
                patched_vocals, v_metrics = prepare_and_splice_patch(
                    vocals_slice,
                    sr,
                    take.audio_24k,
                    take.sample_rate,
                    slice_start_sec=0.0,
                    orig_edit_start_sec=ctx.edit_start_in_slice,
                    orig_edit_end_sec=ctx.edit_end_in_slice,
                    gen_span_start_sec=ver.located_span_start,
                    gen_span_end_sec=ver.located_span_end,
                    fade_ms=fade_ms,
                    preserve_duration=True,
                    pre_pause_available_sec=ctx.pre_pause_available,
                    post_pause_available_sec=ctx.post_pause_available,
                )
                remixed_slice = np.clip(patched_vocals + accomp_slice, -1.0, 1.0).astype(np.float32)
                e_in_s = v_metrics.edit_start_sample
                e_in_e = v_metrics.edit_end_sample
                patched_full, metrics = splice_patch_into_buffer(
                    audio,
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
                )
            else:
                patched_full, metrics = prepare_and_splice_patch(
                    audio,
                    sr,
                    take.audio_24k,
                    take.sample_rate,
                    slice_start_sec=ctx.slice_start,
                    orig_edit_start_sec=ctx.span_start,
                    orig_edit_end_sec=ctx.span_end,
                    gen_span_start_sec=ver.located_span_start,
                    gen_span_end_sec=ver.located_span_end,
                    fade_ms=fade_ms,
                    preserve_duration=preserve_duration,
                    pre_pause_available_sec=ctx.pre_pause_available,
                    post_pause_available_sec=ctx.post_pause_available,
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
                )
            )

        best_idx = candidate_results[0].index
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
        )
        session.current_edit = record
        return record


def select_candidate(session: ProjectSession, candidate_index: int) -> EditRecord:
    with session.lock:
        if session.current_edit is None:
            raise ValueError("No pending edit to select a candidate from.")
        valid = {c.index for c in session.current_edit.candidates}
        if candidate_index not in valid:
            raise ValueError(f"Candidate {candidate_index} not found (available: {sorted(valid)}).")
        session.current_edit.selected_candidate_index = candidate_index
        return session.current_edit


def commit_pending_edit(
    session: ProjectSession,
    *,
    realign: bool = False,
    whisper_model: str = "small",
) -> dict[str, Any]:
    """Commit the active candidate to `working_audio` and push previous state onto undo stack."""
    with session.lock:
        if session.current_edit is None:
            raise ValueError("No pending edit to commit.")
        edit = session.current_edit
        active = edit.active_candidate
        session.undo_stack.append((session.working_audio, session.transcript))
        session.working_audio = active.patched_audio
        session.history.append(
            {
                "edit_id": edit.edit_id,
                "task": edit.task,
                "instruction": edit.instruction,
                "before": edit.context.selected_text,
                "after": active.verification.transcribed_target_text or active.verification.expected_target_text,
                "candidate_index": active.index,
            }
        )
        if realign:
            session.transcript = transcribe_audio(
                session.working_audio,
                session.sample_rate,
                model_size=whisper_model,
                device="cpu",
                language=session.transcript.language,
            )
        else:
            # Update pauses cleanly while keeping timeline indices intact.
            new_pauses = detect_pauses(session.transcript.words, session.working_audio, session.sample_rate)
            session.transcript = TranscriptResult(
                language=session.transcript.language,
                language_probability=session.transcript.language_probability,
                text=session.transcript.text,
                words=session.transcript.words,
                pauses=new_pauses,
                backend=session.transcript.backend,
                fallback_reason=session.transcript.fallback_reason,
            )
        session.current_edit = None
        return session.to_load_payload()


def undo_last_commit(session: ProjectSession) -> dict[str, Any]:
    with session.lock:
        if session.current_edit is not None:
            session.current_edit = None
            return session.to_load_payload()
        if not session.undo_stack:
            raise ValueError("Nothing to undo.")
        prev_audio, prev_transcript = session.undo_stack.pop()
        session.working_audio = prev_audio
        session.transcript = prev_transcript
        if session.history:
            session.history.pop()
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
