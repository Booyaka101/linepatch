"""ChatML instruction formatting (docs/COOKBOOK.md) and AuK candidate invocation."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import soundfile as sf

from linepatch.align import ContextWindow
from linepatch.media import clamp_duration_hint, resample_audio
from linepatch.models import ModelVariant, run_serialized_auk
from linepatch.splice import measure_lufs_and_rms


EditTask = Literal[
    "replace",
    "insert_before",
    "insert_after",
    "remove",
    "lyric_edit",
    "pitch",
    "speed",
    "volume",
    "remove_nonverbal",
    "add_nonverbal",
    "dereverb",
    "denoise",
    "enhance",
    "separate_vocals",
]

CONTENT_EDIT_TASKS = frozenset({"replace", "insert_before", "insert_after", "remove", "lyric_edit"})
EQUAL_LENGTH_TASKS = frozenset({"pitch", "volume", "dereverb", "denoise", "enhance", "separate_vocals"})

ALLOWED_SPEED_FACTORS = (0.5, 0.75, 1.25, 1.5, 2.0)
ALLOWED_VOLUME_DB = (5, 10, 15)
ALLOWED_PITCH_SEMITONES = (1, 2, 3)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


@dataclass(frozen=True)
class CandidateTake:
    index: int
    seed: int
    instruction: str
    gen_seconds_requested: float
    audio_24k: np.ndarray
    sample_rate: int
    actual_seconds: float

    def to_summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "instruction": self.instruction,
            "gen_seconds_requested": round(self.gen_seconds_requested, 4),
            "sample_rate": self.sample_rate,
            "actual_seconds": round(self.actual_seconds, 4),
        }


def snap_pitch_semitones(value: int | float) -> int:
    """Snap pitch shift to supported +/-1..3 semitones (non-zero)."""
    v = int(round(float(value)))
    if v == 0:
        raise ValueError("Pitch shift must be non-zero (+/- 1, 2, or 3 semitones).")
    sign = 1 if v > 0 else -1
    mag = min(ALLOWED_PITCH_SEMITONES, key=lambda c: abs(c - abs(v)))
    return sign * mag


def snap_speed_factor(value: float) -> float:
    """Snap speaking speed multiplier to COOKBOOK-supported discrete speeds."""
    f = float(value)
    if abs(f - 1.0) < 1e-6:
        raise ValueError("Speed factor 1.0x is a no-op; choose 0.5, 0.75, 1.25, 1.5, or 2.0.")
    return min(ALLOWED_SPEED_FACTORS, key=lambda c: abs(c - f))


def snap_volume_db(value: int | float) -> int:
    """Snap volume gain in dB to COOKBOOK-supported +/-5, 10, or 15 dB."""
    v = int(round(float(value)))
    if v == 0:
        raise ValueError("Volume adjustment 0 dB is a no-op; choose +/- 5, 10, or 15 dB.")
    sign = 1 if v > 0 else -1
    mag = min(ALLOWED_VOLUME_DB, key=lambda c: abs(c - abs(v)))
    return sign * mag


def _clean_span_for_prompt(val: str | None, field_name: str) -> str:
    txt = _require_text(val, field_name)
    cleaned = txt.strip(" \t\r\n.,!?;:\"'()[]{}")
    return cleaned or txt


def build_auk_instruction(
    task: EditTask,
    *,
    old_text: str | None = None,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
) -> str:
    """Format exact `docs/COOKBOOK.md` English instruction strings for AuK."""
    if task == "replace":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        new_s = _require_text(new_text, "new_text")
        return f"Replace '{old_s}' with '{new_s}'."

    if task == "insert_before":
        new_s = _require_text(new_text, "new_text")
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        return f"Add '{new_s}' before '{anc_s}'."

    if task == "insert_after":
        new_s = _require_text(new_text, "new_text")
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        return f"Add '{new_s}' after '{anc_s}'."

    if task == "remove":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        if anchor and remove_side in {"before", "after"}:
            return f"Remove '{old_s}' {remove_side} '{_clean_span_for_prompt(anchor, 'anchor')}'."
        return f"Remove '{old_s}'."

    if task == "lyric_edit":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        new_s = _require_text(new_text, "new_text")
        return f'Change "{old_s}" to "{new_s}" in the vocal recording.'

    if task == "pitch":
        if pitch_semitones is None:
            raise ValueError("pitch_semitones is required for pitch task.")
        snapped = snap_pitch_semitones(pitch_semitones)
        verb = "Raise" if snapped > 0 else "Lower"
        return f"{verb} the pitch by {abs(snapped)} semitones."

    if task == "speed":
        if speed_factor is None:
            raise ValueError("speed_factor is required for speed task.")
        snapped = snap_speed_factor(speed_factor)
        return f"Adjust the speech speed to {snapped:g}x."

    if task == "volume":
        if volume_db is None:
            raise ValueError("volume_db is required for volume task.")
        snapped = snap_volume_db(volume_db)
        verb = "Increase" if snapped > 0 else "Decrease"
        return f"{verb} the volume by {abs(snapped)} dB."

    if task == "remove_nonverbal":
        target = (nonverbal_target or "breaths").strip()
        if not target:
            target = "breaths"
        return f"Remove all {target} from the audio."

    if task == "add_nonverbal":
        target = (nonverbal_target or "breath").strip() or "breath"
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        side = remove_side if remove_side in {"before", "after"} else "before"
        article = "an" if target[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
        return f"Add {article} {target} {side} '{anc_s}'"

    if task == "dereverb":
        return "Remove only the room reverberation, preserve everything else, and output audio of the same length."

    if task == "denoise":
        return "Remove only the background noise, preserve everything else, and output audio of the same length."

    if task == "enhance":
        return "Preserve all speakers, remove noise and reverberation, and output clean speech of the same length."

    if task == "separate_vocals":
        return "Keep only the singing voice and remove everything else."

    raise ValueError(f"Unsupported AuK edit task: '{task}'")


def build_chatml_messages(instruction: str, audio_path: str | None = None) -> list[dict[str, Any]]:
    """Build the exact ChatML turn list consumed by `AukInfer.generate`."""
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    if audio_path is not None:
        content.append({"type": "audio", "audio": str(audio_path)})
    return [{"role": "user", "content": content}]


def estimate_spoken_duration(text: str | None) -> float:
    """Upstream AuK spoken-duration heuristic (0.30s/EN word, 0.21s/CJK char)."""
    value = str(text or "")
    num_zh = len(_CJK_RE.findall(value))
    num_en = len(_EN_WORD_RE.findall(value))
    dur = num_zh * 0.21 + num_en * 0.30
    if dur > 0:
        return dur
    units = len(value.split())
    return units * 0.30


def estimate_target_duration(
    task: EditTask,
    slice_duration: float,
    context_transcript: str,
    *,
    old_text: str | None = None,
    new_text: str | None = None,
    speed_factor: float | None = None,
) -> float:
    """Estimate `gen_seconds` for the context slice using upstream AuK conventions."""
    if task in EQUAL_LENGTH_TASKS:
        return clamp_duration_hint(slice_duration)

    if task == "speed":
        factor = snap_speed_factor(speed_factor or 1.25)
        return clamp_duration_hint(slice_duration / factor)

    if task == "remove_nonverbal":
        return clamp_duration_hint(max(0.4, slice_duration - 0.35))

    if task == "add_nonverbal":
        return clamp_duration_hint(slice_duration + 0.45)

    orig_spoken = estimate_spoken_duration(context_transcript)
    if orig_spoken <= 0:
        return clamp_duration_hint(slice_duration)

    edited_spoken = orig_spoken
    if task in {"replace", "lyric_edit"}:
        edited_spoken = orig_spoken - estimate_spoken_duration(old_text) + estimate_spoken_duration(new_text)
    elif task in {"insert_before", "insert_after"}:
        edited_spoken = orig_spoken + estimate_spoken_duration(new_text)
    elif task == "remove":
        edited_spoken = orig_spoken - estimate_spoken_duration(old_text)

    scaled = slice_duration * max(0.05, edited_spoken) / orig_spoken
    return clamp_duration_hint(scaled)


def expected_context_transcript(
    task: EditTask,
    ctx: ContextWindow,
    *,
    new_text: str | None = None,
) -> tuple[str, str]:
    """Return `(expected_target_text, expected_full_context_text)` for round-trip verification."""
    prefix = " ".join(w.text for w in ctx.prefix_words)
    suffix = " ".join(w.text for w in ctx.suffix_words)
    selected = ctx.selected_text

    if task in {"replace", "lyric_edit"}:
        target = (new_text or "").strip()
    elif task == "insert_before":
        target = f"{(new_text or '').strip()} {selected}".strip()
    elif task == "insert_after":
        target = f"{selected} {(new_text or '').strip()}".strip()
    elif task == "remove":
        target = ""
    else:
        target = selected

    parts = [p for p in (prefix, target, suffix) if p]
    return target, " ".join(parts)


def generate_candidates(
    slice_audio: np.ndarray,
    sr: int,
    instruction: str,
    gen_seconds: float,
    *,
    variant: ModelVariant = "flash",
    num_takes: int = 2,
    seeds: list[int] | None = None,
    nfe: int = 32,
    cfg_strength: float = 2.0,
    auto_download: bool = False,
) -> list[CandidateTake]:
    """Run AuK inference for `num_takes` seeds on a <=24s mono-averaged slice."""
    mono = slice_audio.mean(axis=0) if slice_audio.ndim == 2 and slice_audio.shape[0] > 1 else (
        slice_audio[0] if slice_audio.ndim == 2 else slice_audio
    )
    mono = np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)

    use_seeds = list(seeds) if seeds else [42 + i * 77 for i in range(max(1, num_takes))]
    use_seeds = use_seeds[: max(1, num_takes)]

    with tempfile.NamedTemporaryFile(prefix="linepatch_slice_", suffix=".wav", delete=False) as tmp:
        slice_wav = Path(tmp.name)

    takes: list[CandidateTake] = []
    try:
        sf.write(str(slice_wav), mono, sr, format="WAV", subtype="FLOAT")
        messages = build_chatml_messages(instruction, str(slice_wav))
        for idx, seed in enumerate(use_seeds):
            audio_24k, out_sr = run_serialized_auk(
                messages,
                variant=variant,
                audio_path=str(slice_wav),
                gen_seconds=gen_seconds,
                seed=seed,
                nfe=nfe,
                cfg_strength=cfg_strength,
                auto_download=auto_download,
            )
            takes.append(
                CandidateTake(
                    index=idx,
                    seed=seed,
                    instruction=instruction,
                    gen_seconds_requested=float(gen_seconds),
                    audio_24k=audio_24k,
                    sample_rate=out_sr,
                    actual_seconds=float(len(audio_24k)) / float(out_sr),
                )
            )
    finally:
        slice_wav.unlink(missing_ok=True)

    return takes


def _require_text(val: str | None, field_name: str) -> str:
    txt = str(val or "").strip()
    if not txt:
        raise ValueError(f"'{field_name}' must be non-empty.")
    return txt


# --- Boundary-conditioned overlap-add chaining beyond the 24s AuK cap -------------------------


DEFAULT_CHAIN_MAX_CHUNK_SEC = 22.0
DEFAULT_CHAIN_OVERLAP_SEC = 1.5
MAX_AUK_CHUNK_SEC = 24.0


@dataclass(frozen=True)
class OverlapChunkPlan:
    chunk_index: int
    start_sample: int
    end_sample: int
    overlap_left_samples: int
    overlap_right_samples: int
    core_start_sample: int
    core_end_sample: int
    start_sec: float
    end_sec: float
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "overlap_left_samples": self.overlap_left_samples,
            "overlap_right_samples": self.overlap_right_samples,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
        }


@dataclass(frozen=True)
class SeamContinuityReport:
    seam_index: int
    seam_sec: float
    overlap_samples: int
    lufs_delta_db: float
    gain_correction_db: float
    phase_correlation: float
    polarity_inverted: bool
    lag_samples: int
    continuity_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "seam_index": self.seam_index,
            "seam_sec": round(self.seam_sec, 4),
            "overlap_samples": self.overlap_samples,
            "lufs_delta_db": round(self.lufs_delta_db, 3),
            "gain_correction_db": round(self.gain_correction_db, 3),
            "phase_correlation": round(self.phase_correlation, 4),
            "polarity_inverted": self.polarity_inverted,
            "lag_samples": self.lag_samples,
            "continuity_ok": self.continuity_ok,
        }


@dataclass(frozen=True)
class OverlapChainResult:
    index: int
    seed: int
    instruction: str
    sample_rate: int
    actual_seconds: float
    chunks: list[OverlapChunkPlan]
    seams: list[SeamContinuityReport]
    all_seams_continuous: bool

    def to_summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "instruction": self.instruction,
            "sample_rate": self.sample_rate,
            "actual_seconds": round(self.actual_seconds, 4),
            "num_chunks": len(self.chunks),
            "all_seams_continuous": self.all_seams_continuous,
            "chunks": [c.to_dict() for c in self.chunks],
            "seams": [s.to_dict() for s in self.seams],
        }


def plan_overlap_chunks(
    total_samples: int,
    sr: int,
    *,
    max_chunk_sec: float = DEFAULT_CHAIN_MAX_CHUNK_SEC,
    overlap_sec: float = DEFAULT_CHAIN_OVERLAP_SEC,
    pause_centers_sec: Sequence[float] | None = None,
) -> list[OverlapChunkPlan]:
    """Tile a >24s buffer into overlapping <=24s chunks, optionally snapping seams to pauses."""
    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")
    if sr <= 0:
        raise ValueError("Sample rate sr must be positive.")
    if not (0.5 <= max_chunk_sec <= MAX_AUK_CHUNK_SEC):
        raise ValueError(f"max_chunk_sec must be within [0.5, {MAX_AUK_CHUNK_SEC}], got {max_chunk_sec}.")
    if not (0.05 <= overlap_sec <= max_chunk_sec * 0.45):
        raise ValueError(
            f"overlap_sec must be within [0.05, {max_chunk_sec * 0.45:.2f}], got {overlap_sec}."
        )

    max_chunk_samples = max(2, int(round(max_chunk_sec * sr)))
    overlap_samples = max(2, int(round(overlap_sec * sr)))

    if total_samples <= max_chunk_samples:
        dur = total_samples / float(sr)
        return [
            OverlapChunkPlan(
                chunk_index=0,
                start_sample=0,
                end_sample=total_samples,
                overlap_left_samples=0,
                overlap_right_samples=0,
                core_start_sample=0,
                core_end_sample=total_samples,
                start_sec=0.0,
                end_sec=dur,
                duration_sec=dur,
            )
        ]

    pause_samples = sorted(
        int(round(p * sr))
        for p in (pause_centers_sec or ())
        if 0.0 < p < (total_samples / float(sr))
    )

    bounds: list[tuple[int, int]] = []
    cur_start = 0
    min_step = max(overlap_samples + 1, max_chunk_samples // 3)
    while cur_start < total_samples:
        raw_end = min(total_samples, cur_start + max_chunk_samples)
        if raw_end >= total_samples:
            bounds.append((cur_start, total_samples))
            break

        # Snap seam midpoint toward an acoustic pause in the second half of the chunk if available.
        chosen_end = raw_end
        if pause_samples:
            lo = cur_start + max(min_step, int(round(max_chunk_samples * 0.55)))
            hi = raw_end - (overlap_samples // 2)
            cands = [p for p in pause_samples if lo <= p <= hi]
            if cands:
                target_mid = cur_start + int(round(max_chunk_samples * 0.85))
                best_pause = min(cands, key=lambda p: abs(p - target_mid))
                chosen_end = min(raw_end, best_pause + overlap_samples // 2)

        # Avoid leaving a tiny final tail shorter than 2*overlap by pulling the seam slightly left.
        next_start = chosen_end - overlap_samples
        remaining = total_samples - next_start
        if remaining < 2 * overlap_samples:
            desired_next_start = max(cur_start + overlap_samples + 1, total_samples - 2 * overlap_samples)
            desired_end = min(raw_end, desired_next_start + overlap_samples)
            if desired_end - cur_start > overlap_samples + 1:
                chosen_end = desired_end
                next_start = chosen_end - overlap_samples

        bounds.append((cur_start, chosen_end))
        cur_start = next_start

    plans: list[OverlapChunkPlan] = []
    for idx, (s, e) in enumerate(bounds):
        ov_left = (bounds[idx - 1][1] - s) if idx > 0 else 0
        ov_right = (e - bounds[idx + 1][0]) if idx + 1 < len(bounds) else 0
        core_s = s + (ov_left // 2)
        core_e = e - (ov_right - ov_right // 2)
        plans.append(
            OverlapChunkPlan(
                chunk_index=idx,
                start_sample=s,
                end_sample=e,
                overlap_left_samples=ov_left,
                overlap_right_samples=ov_right,
                core_start_sample=core_s,
                core_end_sample=core_e,
                start_sec=s / float(sr),
                end_sec=e / float(sr),
                duration_sec=(e - s) / float(sr),
            )
        )
    return plans


def measure_and_align_seam(
    prev_tail: np.ndarray,
    next_head: np.ndarray,
    sr: int,
    *,
    seam_index: int = 0,
    seam_sec: float = 0.0,
    max_lag_ms: float = 5.0,
    max_gain_trim_db: float = 6.0,
    max_lufs_delta_db: float = 2.5,
    min_phase_corr: float = 0.25,
) -> tuple[float, int, bool, SeamContinuityReport]:
    """Check loudness and phase continuity across an overlap seam and compute micro-alignment."""
    a = np.asarray(prev_tail, dtype=np.float64).ravel()
    b = np.asarray(next_head, dtype=np.float64).ravel()
    ov = min(a.size, b.size)
    if ov == 0:
        report = SeamContinuityReport(
            seam_index=seam_index,
            seam_sec=float(seam_sec),
            overlap_samples=0,
            lufs_delta_db=0.0,
            gain_correction_db=0.0,
            phase_correlation=1.0,
            polarity_inverted=False,
            lag_samples=0,
            continuity_ok=True,
        )
        return 0.0, 0, False, report

    a = a[-ov:]
    b = b[:ov]
    prev_db, prev_rms_db = measure_lufs_and_rms(a, sr)
    next_db, next_rms_db = measure_lufs_and_rms(b, sr)

    if prev_rms_db <= -60.0 or next_rms_db <= -60.0:
        report = SeamContinuityReport(
            seam_index=seam_index,
            seam_sec=float(seam_sec),
            overlap_samples=ov,
            lufs_delta_db=0.0,
            gain_correction_db=0.0,
            phase_correlation=1.0,
            polarity_inverted=False,
            lag_samples=0,
            continuity_ok=True,
        )
        return 0.0, 0, False, report

    lufs_delta_db = prev_db - next_db
    gain_correction_db = float(np.clip(lufs_delta_db, -max_gain_trim_db, max_gain_trim_db))

    max_lag = min(max(0, int(round(max_lag_ms * sr / 1000.0))), max(0, ov // 4))
    best_lag = 0
    best_corr = 0.0
    best_abs = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            seg_a = a[lag:]
            seg_b = b[: ov - lag]
        else:
            seg_a = a[: ov + lag]
            seg_b = b[-lag:]
        if seg_a.size < 8:
            continue
        denom = float(np.linalg.norm(seg_a) * np.linalg.norm(seg_b))
        corr = float(np.dot(seg_a, seg_b) / denom) if denom > 1e-12 else 0.0
        if abs(corr) > best_abs:
            best_abs = abs(corr)
            best_corr = corr
            best_lag = lag

    polarity_inverted = bool(best_corr < -0.35)
    phase_corr = -best_corr if polarity_inverted else best_corr
    residual_db = abs(lufs_delta_db - gain_correction_db)
    continuity_ok = bool(residual_db <= max_lufs_delta_db and phase_corr >= min_phase_corr)

    report = SeamContinuityReport(
        seam_index=seam_index,
        seam_sec=float(seam_sec),
        overlap_samples=ov,
        lufs_delta_db=float(lufs_delta_db),
        gain_correction_db=float(gain_correction_db),
        phase_correlation=float(phase_corr),
        polarity_inverted=polarity_inverted,
        lag_samples=int(best_lag),
        continuity_ok=continuity_ok,
    )
    return gain_correction_db, int(best_lag), polarity_inverted, report


def cosine_overlap_add(
    prev_audio: np.ndarray,
    next_audio: np.ndarray,
    overlap_samples: int,
    sr: int,
    *,
    seam_index: int = 0,
    seam_sec: float = 0.0,
    max_lag_ms: float = 5.0,
    max_gain_trim_db: float = 6.0,
) -> tuple[np.ndarray, SeamContinuityReport]:
    """Stitch ``next_audio`` onto ``prev_audio`` with raised-cosine overlap-add and seam checks."""
    prev_arr = np.asarray(prev_audio, dtype=np.float32).ravel()
    next_arr = np.asarray(next_audio, dtype=np.float32).ravel()
    ov = max(0, min(int(overlap_samples), prev_arr.size, next_arr.size))
    if ov < 2:
        report = SeamContinuityReport(
            seam_index=seam_index,
            seam_sec=float(seam_sec),
            overlap_samples=ov,
            lufs_delta_db=0.0,
            gain_correction_db=0.0,
            phase_correlation=1.0,
            polarity_inverted=False,
            lag_samples=0,
            continuity_ok=True,
        )
        return np.ascontiguousarray(np.concatenate([prev_arr, next_arr]), dtype=np.float32), report

    gain_db, lag, inverted, report = measure_and_align_seam(
        prev_arr[-ov:],
        next_arr[:ov],
        sr,
        seam_index=seam_index,
        seam_sec=seam_sec,
        max_lag_ms=max_lag_ms,
        max_gain_trim_db=max_gain_trim_db,
    )

    scale = float(10.0 ** (gain_db / 20.0)) * (-1.0 if inverted else 1.0)
    next_adj = np.clip(next_arr.astype(np.float64) * scale, -1.0, 1.0)

    # Apply micro-lag shift so waveforms crossfade in phase.
    if lag > 0:
        eff_ov = ov - lag
        prev_prefix = prev_arr[: prev_arr.size - eff_ov]
        prev_seg = prev_arr[prev_arr.size - eff_ov :].astype(np.float64)
        next_seg = next_adj[:eff_ov]
        next_suffix = next_adj[eff_ov:]
    elif lag < 0:
        shift = -lag
        eff_ov = ov - shift
        prev_prefix = prev_arr[: prev_arr.size - ov]
        prev_seg = prev_arr[prev_arr.size - ov : prev_arr.size - shift].astype(np.float64)
        next_seg = next_adj[shift : shift + eff_ov]
        next_suffix = next_adj[shift + eff_ov :]
    else:
        eff_ov = ov
        prev_prefix = prev_arr[: prev_arr.size - ov]
        prev_seg = prev_arr[prev_arr.size - ov :].astype(np.float64)
        next_seg = next_adj[:ov]
        next_suffix = next_adj[ov:]

    t = np.linspace(0.0, 1.0, eff_ov, dtype=np.float64)
    # Raised-cosine (Hann) crossfade: w_out + w_in == 1.0 identically for coherent phase-locked OLA.
    w_out = 0.5 * (1.0 + np.cos(np.pi * t))
    w_in = 0.5 * (1.0 - np.cos(np.pi * t))
    blended = prev_seg * w_out + next_seg * w_in
    stitched = np.concatenate([prev_prefix.astype(np.float64), blended, next_suffix])
    return np.ascontiguousarray(np.clip(stitched, -1.0, 1.0), dtype=np.float32), report


def _condition_chunk_boundary(
    chunk_mono: np.ndarray,
    prev_generated_24k: np.ndarray,
    prev_sr: int,
    target_sr: int,
    overlap_samples_src: int,
) -> np.ndarray:
    """Inject the trailing overlap of chunk k-1 into chunk k's input prefix for acoustic continuity."""
    if overlap_samples_src <= 0 or prev_generated_24k.size == 0:
        return chunk_mono
    ov_prev = min(
        prev_generated_24k.size,
        max(1, int(round(overlap_samples_src * prev_sr / float(target_sr)))),
    )
    tail_src = resample_audio(prev_generated_24k[-ov_prev:][np.newaxis, :], prev_sr, target_sr)[0]
    n = min(overlap_samples_src, chunk_mono.size, tail_src.size)
    if n < 4:
        return chunk_mono

    out = chunk_mono.astype(np.float64, copy=True)
    # Use generated prefix for the first 85% of the overlap, ramping smoothly into the source chunk.
    ramp = max(2, n // 6)
    solid = n - ramp
    out[:solid] = tail_src[:solid]
    t = np.linspace(0.0, 1.0, ramp, dtype=np.float64)
    w_tail = 0.5 * (1.0 + np.cos(np.pi * t))
    out[solid:n] = tail_src[solid:n] * w_tail + out[solid:n] * (1.0 - w_tail)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def generate_chained_candidates(
    long_audio: np.ndarray,
    sr: int,
    instruction: str,
    *,
    variant: ModelVariant = "flash",
    num_takes: int = 2,
    seeds: list[int] | None = None,
    max_chunk_sec: float = DEFAULT_CHAIN_MAX_CHUNK_SEC,
    overlap_sec: float = DEFAULT_CHAIN_OVERLAP_SEC,
    pause_centers_sec: Sequence[float] | None = None,
    nfe: int = 32,
    cfg_strength: float = 2.0,
    auto_download: bool = False,
    gen_seconds_ratio: float = 1.0,
) -> tuple[list[CandidateTake], list[OverlapChainResult]]:
    """Run boundary-conditioned overlap-add AuK chaining for edits exceeding the 24s cap."""
    mono = (
        long_audio.mean(axis=0)
        if long_audio.ndim == 2 and long_audio.shape[0] > 1
        else (long_audio[0] if long_audio.ndim == 2 else long_audio)
    )
    mono = np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)
    chunks = plan_overlap_chunks(
        mono.size,
        sr,
        max_chunk_sec=max_chunk_sec,
        overlap_sec=overlap_sec,
        pause_centers_sec=pause_centers_sec,
    )
    use_seeds = list(seeds) if seeds else [42 + i * 77 for i in range(max(1, num_takes))]
    use_seeds = use_seeds[: max(1, num_takes)]

    takes: list[CandidateTake] = []
    chains: list[OverlapChainResult] = []
    ratio = max(0.25, min(2.5, float(gen_seconds_ratio)))

    for take_idx, seed in enumerate(use_seeds):
        stitched: np.ndarray | None = None
        out_sr = 24000
        seams: list[SeamContinuityReport] = []

        for chunk in chunks:
            chunk_in = mono[chunk.start_sample : chunk.end_sample]
            if stitched is not None and chunk.overlap_left_samples > 0:
                chunk_in = _condition_chunk_boundary(
                    chunk_in,
                    stitched,
                    out_sr,
                    sr,
                    chunk.overlap_left_samples,
                )
            chunk_gen_sec = clamp_duration_hint(chunk.duration_sec * ratio)
            chunk_take = generate_candidates(
                chunk_in,
                sr,
                instruction,
                chunk_gen_sec,
                variant=variant,
                num_takes=1,
                seeds=[seed],
                nfe=nfe,
                cfg_strength=cfg_strength,
                auto_download=auto_download,
            )[0]
            out_sr = chunk_take.sample_rate
            if stitched is None:
                stitched = np.ascontiguousarray(chunk_take.audio_24k, dtype=np.float32)
            else:
                ov_out = int(round((chunk.overlap_left_samples / float(sr)) * out_sr * ratio))
                stitched, seam_report = cosine_overlap_add(
                    stitched,
                    chunk_take.audio_24k,
                    ov_out,
                    out_sr,
                    seam_index=chunk.chunk_index - 1,
                    seam_sec=chunk.start_sec + 0.5 * (chunk.overlap_left_samples / float(sr)),
                )
                seams.append(seam_report)

        assert stitched is not None
        total_req_sec = (mono.size / float(sr)) * ratio
        actual_sec = float(stitched.size) / float(out_sr)
        takes.append(
            CandidateTake(
                index=take_idx,
                seed=seed,
                instruction=instruction,
                gen_seconds_requested=float(total_req_sec),
                audio_24k=stitched,
                sample_rate=out_sr,
                actual_seconds=actual_sec,
            )
        )
        chains.append(
            OverlapChainResult(
                index=take_idx,
                seed=seed,
                instruction=instruction,
                sample_rate=out_sr,
                actual_seconds=actual_sec,
                chunks=chunks,
                seams=seams,
                all_seams_continuous=all(s.continuity_ok for s in seams),
            )
        )

    return takes, chains
