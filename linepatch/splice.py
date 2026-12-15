"""Surgical DSP splicing: upsample, spectral/air tilt match, LUFS/RMS match, equal-power crossfade."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.signal import firwin2, oaconvolve, welch

from linepatch.align import find_energy_valley
from linepatch.media import resample_audio


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpliceMetrics:
    source_sample_rate: int
    source_channels: int
    original_num_samples: int
    patched_num_samples: int
    edit_start_sample: int
    edit_end_sample: int
    fade_in_start_sample: int
    fade_out_end_sample: int
    fade_ms: float
    preserve_duration: bool
    ref_lufs: float
    patch_lufs_before: float
    patch_lufs_after: float
    gain_applied_db: float
    eq_applied: bool
    hf_air_applied: bool
    duration_delta_samples: int
    absorbed_in_pause_samples: int
    time_fit_ratio: float
    start_offset_ms: float = 0.0
    end_offset_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_lufs_and_rms(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Measure integrated LUFS (via pyloudnorm when >=0.4s) and RMS dBFS on mid channel."""
    mono = audio.mean(axis=0) if audio.ndim == 2 and audio.shape[0] > 1 else (audio[0] if audio.ndim == 2 else audio)
    mono64 = mono.astype(np.float64, copy=False)
    if mono64.size == 0:
        return -70.0, -70.0
    rms = float(np.sqrt(np.mean(np.square(mono64))))
    rms_db = float(20.0 * np.log10(max(rms, 1e-7)))

    lufs = rms_db
    try:
        import pyloudnorm as pyln

        min_samples = int(0.45 * sr)
        probe = mono64 if len(mono64) >= min_samples else np.tile(mono64, int(np.ceil(min_samples / max(1, len(mono64)))))
        measured = float(pyln.Meter(sr).integrated_loudness(probe))
        if np.isfinite(measured) and measured > -70.0:
            lufs = measured
    except Exception:
        pass
    return lufs, rms_db


def _synthesize_hf_air(
    patch_mono: np.ndarray,
    ref_mono: np.ndarray,
    freqs: np.ndarray,
    psd_ref: np.ndarray,
    sr: int,
    *,
    strength: float = 0.65,
) -> tuple[np.ndarray, bool]:
    """Extend 12-19.5 kHz studio air from 6-11 kHz sibilant harmonics when ref has >12 kHz energy."""
    nyquist = sr * 0.5
    hf_lo = 11800.0
    hf_hi = min(19500.0, nyquist * 0.92)
    if sr < 32000 or hf_hi - hf_lo < 1500.0 or len(patch_mono) < 512:
        return patch_mono, False

    mid_mask = (freqs >= 3000.0) & (freqs <= 9000.0)
    hf_mask = (freqs >= hf_lo) & (freqs <= hf_hi)
    if not np.any(mid_mask) or not np.any(hf_mask):
        return patch_mono, False

    ref_mid_e = float(np.mean(psd_ref[mid_mask]))
    ref_hf_e = float(np.mean(psd_ref[hf_mask]))
    ratio = ref_hf_e / max(ref_mid_e, 1e-12)
    # Skip air synthesis if source itself is narrowband / low-passed (< -45 dB above 12 kHz).
    if ratio < 3e-5:
        return patch_mono, False

    src_band = firwin2(
        129,
        [0.0, 5200.0 / nyquist, 5800.0 / nyquist, 10800.0 / nyquist, 11500.0 / nyquist, 1.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    )
    upper_mid = oaconvolve(patch_mono.astype(np.float64), src_band, mode="same")
    # Half-wave / soft harmonic nonlinearities generate 2nd harmonics into 12-20 kHz.
    harmonics = np.abs(upper_mid) - np.mean(np.abs(upper_mid))
    air_bp = firwin2(
        129,
        [0.0, (hf_lo - 600.0) / nyquist, hf_lo / nyquist, hf_hi / nyquist, min(0.99, (hf_hi + 600.0) / nyquist), 1.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    )
    air_sig = oaconvolve(harmonics, air_bp, mode="same")
    air_rms = float(np.sqrt(np.mean(np.square(air_sig))))
    if air_rms < 1e-8:
        return patch_mono, False

    # Target HF RMS calibrated conservatively from reference HF/mid spectral energy ratio.
    mid_bp = firwin2(
        129,
        [0.0, 2700.0 / nyquist, 3000.0 / nyquist, 9000.0 / nyquist, 9500.0 / nyquist, 1.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    )
    pat_mid_rms = float(np.sqrt(np.mean(np.square(oaconvolve(patch_mono.astype(np.float64), mid_bp, mode="same")))))
    target_air_rms = pat_mid_rms * float(np.sqrt(ratio)) * min(1.0, max(0.0, strength))
    scale = min(0.35, target_air_rms / air_rms)
    return np.ascontiguousarray(patch_mono.astype(np.float64) + air_sig * scale, dtype=np.float32), True


def apply_spectral_air_match(
    patch: np.ndarray,
    ref_context: np.ndarray,
    sr: int,
    *,
    strength: float = 0.65,
    max_boost_db: float = 5.5,
) -> tuple[np.ndarray, bool, bool]:
    """Match vocal spectral tilt (300 Hz - 11.5 kHz) and optional 12-19.5 kHz studio air."""
    if patch.size < 512 or ref_context.size < 512 or sr < 8000 or strength <= 0.0:
        return np.ascontiguousarray(patch, dtype=np.float32), False, False

    ref_mono = ref_context.mean(axis=0) if ref_context.ndim == 2 else ref_context
    patch_mono = patch[0] if patch.ndim == 2 else patch

    nperseg = min(1024, len(patch_mono), len(ref_mono))
    if nperseg < 256:
        return np.ascontiguousarray(patch, dtype=np.float32), False, False

    freqs, psd_ref = welch(ref_mono.astype(np.float64), fs=sr, nperseg=nperseg)
    _, psd_pat = welch(patch_mono.astype(np.float64), fs=sr, nperseg=nperseg)

    nyquist = sr * 0.5
    band_edges = np.array([150, 300, 600, 1200, 2400, 4800, 7500, 10500, 11800], dtype=np.float64)
    band_edges = band_edges[band_edges < nyquist * 0.96]
    if len(band_edges) < 4:
        return np.ascontiguousarray(patch, dtype=np.float32), False, False

    gains_db = []
    for f0 in band_edges:
        lo, hi = f0 * 0.78, f0 * 1.28
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            gains_db.append(0.0)
            continue
        e_ref = float(np.mean(psd_ref[mask]))
        e_pat = float(np.mean(psd_pat[mask]))
        delta_db = 10.0 * np.log10(max(e_ref, 1e-12) / max(e_pat, 1e-12))
        gains_db.append(float(np.clip(delta_db * strength, -max_boost_db, max_boost_db)))

    # Normalize overall mid-band gain so loudness matching stays strictly in charge of level.
    gains_arr = np.array(gains_db, dtype=np.float64)
    gains_arr -= float(np.median(gains_arr[: min(4, len(gains_arr))]))
    gains_arr = np.clip(gains_arr, -max_boost_db, max_boost_db)

    ctrl_freqs = np.concatenate(([0.0], band_edges / nyquist, [1.0]))
    ctrl_gains = np.concatenate(([1.0], np.power(10.0, gains_arr / 20.0), [1.0]))
    ctrl_freqs = np.clip(ctrl_freqs, 0.0, 1.0)
    keep_mask = np.concatenate(([True], np.diff(ctrl_freqs) > 1e-6))
    ctrl_freqs = ctrl_freqs[keep_mask]
    ctrl_gains = ctrl_gains[keep_mask]
    if len(ctrl_freqs) < 3 or ctrl_freqs[-1] != 1.0:
        ctrl_freqs[-1] = 1.0
    taps = firwin2(129, ctrl_freqs, ctrl_gains)

    filtered = oaconvolve(patch_mono.astype(np.float64), taps, mode="same")
    filtered, hf_applied = _synthesize_hf_air(filtered, ref_mono, freqs, psd_ref, sr, strength=strength)
    return np.ascontiguousarray(filtered, dtype=np.float32), True, hf_applied


def match_loudness(
    patch: np.ndarray,
    ref_context: np.ndarray,
    sr: int,
    *,
    peak_ceiling: float = 0.95,
) -> tuple[np.ndarray, float, float, float, float]:
    """Match patch LUFS/RMS to the surrounding untouched reference context."""
    ref_lufs, ref_rms_db = measure_lufs_and_rms(ref_context, sr)
    pat_lufs, pat_rms_db = measure_lufs_and_rms(patch, sr)

    if pat_lufs <= -65.0:
        return np.ascontiguousarray(patch, dtype=np.float32), ref_lufs, pat_lufs, pat_lufs, 0.0

    delta_lufs = float(np.clip(ref_lufs - pat_lufs, -18.0, 18.0))
    delta_rms = float(np.clip(ref_rms_db - pat_rms_db, -18.0, 18.0))
    # Blend LUFS and RMS delta for short single-word patches.
    gain_db = 0.65 * delta_lufs + 0.35 * delta_rms
    gain_lin = float(10.0 ** (gain_db / 20.0))

    scaled = patch.astype(np.float64) * gain_lin
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > peak_ceiling:
        scaled *= peak_ceiling / peak

    out = np.ascontiguousarray(scaled, dtype=np.float32)
    after_lufs, _ = measure_lufs_and_rms(out, sr)
    return out, float(ref_lufs), float(pat_lufs), float(after_lufs), float(gain_db)


def equal_power_crossfade(out_seg: np.ndarray, in_seg: np.ndarray) -> np.ndarray:
    """Equal-power raised-cosine crossfade (`cos^2 + sin^2 == 1`) across matching shapes."""
    n = out_seg.shape[-1]
    if n == 0:
        return out_seg
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w_out = np.cos(0.5 * np.pi * t)
    w_in = np.sin(0.5 * np.pi * t)
    blended = out_seg.astype(np.float64) * w_out + in_seg.astype(np.float64) * w_in
    return np.ascontiguousarray(blended, dtype=np.float32)


def _compute_stereo_pan_gains(ref_audio: np.ndarray) -> tuple[float, float]:
    """Compute local L/R gain factors so a mono edit preserves speaker pan."""
    if ref_audio.ndim < 2 or ref_audio.shape[0] != 2 or ref_audio.shape[1] == 0:
        return 1.0, 1.0
    l_rms = float(np.sqrt(np.mean(np.square(ref_audio[0], dtype=np.float64))))
    r_rms = float(np.sqrt(np.mean(np.square(ref_audio[1], dtype=np.float64))))
    mid_rms = max(0.5 * (l_rms + r_rms), 1e-7)
    l_gain = float(np.clip(l_rms / mid_rms, 0.25, 1.75))
    r_gain = float(np.clip(r_rms / mid_rms, 0.25, 1.75))
    return l_gain, r_gain


def _room_tone_bed(ref_context: np.ndarray, target_samples: int, channels: int, rng_seed: int = 17) -> np.ndarray:
    """Synthesize low-level room tone matched to the quietest pause floor of the reference."""
    if target_samples <= 0:
        return np.zeros((channels, 0), dtype=np.float32)
    mono = ref_context.mean(axis=0) if ref_context.ndim == 2 else ref_context
    if len(mono) < 64:
        return np.zeros((channels, target_samples), dtype=np.float32)
    chunk = min(256, max(32, len(mono) // 20))
    n_blocks = max(1, len(mono) // chunk)
    blocks = mono[: n_blocks * chunk].reshape(n_blocks, chunk)
    block_rms = np.sqrt(np.mean(np.square(blocks, dtype=np.float64), axis=1))
    quietest_idx = int(np.argmin(block_rms))
    floor_rms = min(float(block_rms[quietest_idx]), 0.002)
    rng = np.random.default_rng(rng_seed)
    bed = rng.normal(0.0, floor_rms * 0.7, size=(channels, target_samples)).astype(np.float32)
    return bed


def prepare_and_splice_patch(
    orig_audio: np.ndarray,
    orig_sr: int,
    gen_slice_24k: np.ndarray,
    gen_sr: int,
    *,
    slice_start_sec: float,
    slice_end_sec: float | None = None,
    orig_edit_start_sec: float,
    orig_edit_end_sec: float,
    gen_span_start_sec: float,
    gen_span_end_sec: float,
    fade_ms: float = 35.0,
    preserve_duration: bool = True,
    pre_pause_available_sec: float = 0.0,
    post_pause_available_sec: float = 0.0,
    apply_eq: bool = True,
    eq_strength: float = 0.65,
    apply_loudness_match: bool = True,
    preserve_relative_loudness: bool = False,
    replace_with_room_tone: bool = False,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
) -> tuple[np.ndarray, SpliceMetrics]:
    """Extract edited span from 24kHz AuK slice, DSP-match, and splice bit-exact elsewhere."""
    orig_channels, orig_total = orig_audio.shape
    slice_start_sample = max(0, int(round(slice_start_sec * orig_sr)))
    start_shift_sec = start_offset_ms / 1000.0
    end_shift_sec = end_offset_ms / 1000.0
    adj_orig_start_sec = max(0.0, orig_edit_start_sec + start_shift_sec)
    adj_orig_end_sec = max(adj_orig_start_sec + 0.04, orig_edit_end_sec + end_shift_sec)

    orig_edit_start = max(0, min(orig_total, int(round(adj_orig_start_sec * orig_sr))))
    orig_edit_end = max(orig_edit_start + 1, min(orig_total, int(round(adj_orig_end_sec * orig_sr))))

    # Reference context from the untouched surrounding slice (excluding edit span when wide enough).
    slice_end_limit = slice_end_sec if slice_end_sec is not None else slice_start_sec + 24.0
    slice_end_sample = min(orig_total, max(slice_start_sample, int(round(slice_end_limit * orig_sr))))
    ref_left = orig_audio[:, slice_start_sample:orig_edit_start]
    ref_right = orig_audio[:, orig_edit_end:slice_end_sample]
    ref_parts = [p for p in (ref_left, ref_right) if p.shape[1] >= int(0.15 * orig_sr)]
    ref_context = np.concatenate(ref_parts, axis=1) if ref_parts else orig_audio[:, orig_edit_start:orig_edit_end]

    if replace_with_room_tone:
        # Fixed-duration deletion: fill the removed slot with quiet room tone instead of amplifying tails.
        target_samples = orig_edit_end - orig_edit_start
        patch_ch = _room_tone_bed(ref_context, target_samples, orig_channels)
        ref_lufs, _ = measure_lufs_and_rms(ref_context, orig_sr)
        bed_lufs, _ = measure_lufs_and_rms(patch_ch, orig_sr)
        return splice_patch_into_buffer(
            orig_audio,
            orig_sr,
            patch_ch,
            orig_edit_start,
            orig_edit_end,
            fade_ms=fade_ms,
            preserve_duration=preserve_duration,
            pre_pause_samples=int(round(pre_pause_available_sec * orig_sr)),
            post_pause_samples=int(round(post_pause_available_sec * orig_sr)),
            ref_context=ref_context,
            ref_lufs=ref_lufs,
            before_lufs=bed_lufs,
            after_lufs=bed_lufs,
            gain_db=0.0,
            eq_applied=False,
            hf_air_applied=False,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
        )

    gen_dur = len(gen_slice_24k) / float(gen_sr)
    adj_gen_start = max(0.0, min(gen_dur - 0.04, gen_span_start_sec + start_shift_sec))
    adj_gen_end = max(adj_gen_start + 0.04, min(gen_dur, gen_span_end_sec + end_shift_sec))

    # Refine cut points inside gen_slice_24k to local low-energy valleys unless manually nudged.
    if abs(start_offset_ms) < 1.0:
        g_start_refined, _ = find_energy_valley(
            gen_slice_24k,
            gen_sr,
            max(0.0, adj_gen_start - 0.03),
            min(gen_dur, adj_gen_start + 0.03),
        )
    else:
        g_start_refined = adj_gen_start
    if abs(end_offset_ms) < 1.0:
        g_end_refined, _ = find_energy_valley(
            gen_slice_24k,
            gen_sr,
            max(g_start_refined + 0.02, adj_gen_end - 0.03),
            min(gen_dur, adj_gen_end + 0.03),
        )
    else:
        g_end_refined = adj_gen_end

    gs_idx = max(0, int(round(g_start_refined * gen_sr)))
    ge_idx = max(gs_idx + 1, min(len(gen_slice_24k), int(round(g_end_refined * gen_sr))))
    patch_24k = gen_slice_24k[gs_idx:ge_idx]

    if preserve_duration and abs(start_offset_ms) < 1.0 and abs(end_offset_ms) < 1.0:
        slot_sec = (orig_edit_end - orig_edit_start) / float(orig_sr) + pre_pause_available_sec + post_pause_available_sec
        patch_24k = _trim_dead_silence_ends(patch_24k, gen_sr, int(round(slot_sec * gen_sr)))

    # 1. Upsample mono patch from 24 kHz to source sample rate.
    patch_up = resample_audio(patch_24k[np.newaxis, :], gen_sr, orig_sr)[0]

    # 2. Spectral / air tilt match + >12 kHz air extension.
    eq_applied = False
    hf_air_applied = False
    if apply_eq and eq_strength > 0.0:
        patch_up, eq_applied, hf_air_applied = apply_spectral_air_match(
            patch_up,
            ref_context,
            orig_sr,
            strength=eq_strength,
        )

    # 3. LUFS / RMS loudness match (or relative baseline calibration for volume edits).
    if preserve_relative_loudness:
        ref_lufs, _ = measure_lufs_and_rms(ref_context, orig_sr)
        before_lufs, _ = measure_lufs_and_rms(patch_up, orig_sr)
        gen_ctx_parts = [p for p in (gen_slice_24k[:gs_idx], gen_slice_24k[ge_idx:]) if p.size > 0]
        gen_untreated = np.concatenate(gen_ctx_parts) if gen_ctx_parts else np.empty(0, dtype=np.float32)
        if ref_parts and len(gen_untreated) >= int(0.25 * gen_sr):
            gen_ctx_up = resample_audio(gen_untreated[np.newaxis, :], gen_sr, orig_sr)[0]
            _, ref_lufs, _, _, gain_db = match_loudness(gen_ctx_up, ref_context, orig_sr)
            scaled = patch_up.astype(np.float64) * float(10.0 ** (gain_db / 20.0))
            peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
            if peak > 0.96:
                scaled *= 0.96 / peak
            patch_matched = np.ascontiguousarray(scaled, dtype=np.float32)
            after_lufs, _ = measure_lufs_and_rms(patch_matched, orig_sr)
        else:
            patch_matched = np.ascontiguousarray(patch_up, dtype=np.float32)
            after_lufs = before_lufs
            gain_db = 0.0
    elif apply_loudness_match:
        patch_matched, ref_lufs, before_lufs, after_lufs, gain_db = match_loudness(patch_up, ref_context, orig_sr)
    else:
        ref_lufs, _ = measure_lufs_and_rms(ref_context, orig_sr)
        before_lufs, _ = measure_lufs_and_rms(patch_up, orig_sr)
        patch_matched = np.ascontiguousarray(patch_up, dtype=np.float32)
        after_lufs = before_lufs
        gain_db = 0.0

    # 4. Project to source channel layout matching local stereo pan.
    if orig_channels == 1:
        patch_ch = patch_matched[np.newaxis, :]
    else:
        local_ref = orig_audio[:, max(0, orig_edit_start - int(0.5 * orig_sr)) : min(orig_total, orig_edit_end + int(0.5 * orig_sr))]
        l_gain, r_gain = _compute_stereo_pan_gains(local_ref)
        patch_ch = np.stack([patch_matched * l_gain, patch_matched * r_gain], axis=0).astype(np.float32)

    return splice_patch_into_buffer(
        orig_audio,
        orig_sr,
        patch_ch,
        orig_edit_start,
        orig_edit_end,
        fade_ms=fade_ms,
        preserve_duration=preserve_duration,
        pre_pause_samples=int(round(pre_pause_available_sec * orig_sr)),
        post_pause_samples=int(round(post_pause_available_sec * orig_sr)),
        ref_context=ref_context,
        ref_lufs=ref_lufs,
        before_lufs=before_lufs,
        after_lufs=after_lufs,
        gain_db=gain_db,
        eq_applied=eq_applied,
        hf_air_applied=hf_air_applied,
        start_offset_ms=start_offset_ms,
        end_offset_ms=end_offset_ms,
    )


def splice_patch_into_buffer(
    orig_audio: np.ndarray,
    sr: int,
    patch_ch: np.ndarray,
    edit_start_sample: int,
    edit_end_sample: int,
    *,
    fade_ms: float = 35.0,
    preserve_duration: bool = True,
    pre_pause_samples: int = 0,
    post_pause_samples: int = 0,
    ref_context: np.ndarray | None = None,
    ref_lufs: float = -23.0,
    before_lufs: float = -23.0,
    after_lufs: float = -23.0,
    gain_db: float = 0.0,
    eq_applied: bool = False,
    hf_air_applied: bool = False,
    start_offset_ms: float = 0.0,
    end_offset_ms: float = 0.0,
) -> tuple[np.ndarray, SpliceMetrics]:
    """Splice `(channels, M)` patch into `orig_audio` with 35ms equal-power crossfade.

    Samples outside `[fade_in_start, fade_out_end]` are copied bit-for-bit identically.
    """
    orig_channels, orig_total = orig_audio.shape
    if patch_ch.ndim == 1:
        patch_ch = np.repeat(patch_ch[np.newaxis, :], orig_channels, axis=0)
    if patch_ch.shape[0] != orig_channels:
        raise ValueError(f"Channel mismatch: patch has {patch_ch.shape[0]}, source has {orig_channels}.")

    edit_start = max(0, min(orig_total - 1, int(edit_start_sample)))
    edit_end = max(edit_start + 1, min(orig_total, int(edit_end_sample)))
    orig_span_len = edit_end - edit_start
    raw_patch_len = patch_ch.shape[1]
    delta = raw_patch_len - orig_span_len
    absorbed_samples = 0
    time_fit_ratio = 1.0

    adj_start = edit_start
    adj_end = edit_end

    if preserve_duration and delta != 0:
        if delta > 0:
            # Absorb extra length inside adjacent pause silence before resorting to gentle time-fit.
            pre_avail = min(max(0, pre_pause_samples), adj_start)
            post_avail = min(max(0, post_pause_samples), orig_total - adj_end)
            take_pre = min(pre_avail, delta // 2)
            take_post = min(post_avail, delta - take_pre)
            if take_pre + take_post < delta:
                extra_pre = min(pre_avail - take_pre, delta - take_pre - take_post)
                take_pre += extra_pre
            adj_start -= take_pre
            adj_end += take_post
            absorbed_samples = take_pre + take_post
            target_len = adj_end - adj_start
            if raw_patch_len > target_len:
                # Fit remaining excess to exact target length cleanly.
                time_fit_ratio = raw_patch_len / float(target_len)
                patch_ch = _time_fit_array(patch_ch, target_len, sr=sr)
        else:
            # Pad shorter word symmetrically with quiet local room tone to keep exact duration.
            missing = orig_span_len - raw_patch_len
            pad_left = missing // 2
            pad_right = missing - pad_left
            ref_src = ref_context if ref_context is not None else orig_audio[:, max(0, edit_start - sr) : min(orig_total, edit_end + sr)]
            left_bed = _room_tone_bed(ref_src, pad_left, orig_channels, rng_seed=11)
            right_bed = _room_tone_bed(ref_src, pad_right, orig_channels, rng_seed=29)
            patch_ch = np.concatenate([left_bed, patch_ch, right_bed], axis=1)
            absorbed_samples = -missing

    fade_samples = max(1, int(round((fade_ms / 1000.0) * sr)))
    # Crossfade inside [adj_start, adj_end] so samples outside the edit window stay bit-exact.
    fade_in = min(fade_samples, max(1, patch_ch.shape[1] // 3), max(1, (adj_end - adj_start) // 3))
    fade_out = min(fade_samples, max(1, patch_ch.shape[1] // 3), max(1, (adj_end - adj_start) // 3))
    fade_in_start = adj_start
    fade_in_end = adj_start + fade_in
    fade_out_start = adj_end - fade_out
    fade_out_end = adj_end

    prefix_exact = orig_audio[:, :fade_in_start]
    suffix_exact = orig_audio[:, fade_out_end:]

    in_blend = equal_power_crossfade(
        orig_audio[:, fade_in_start:fade_in_end],
        patch_ch[:, :fade_in],
    )
    middle = patch_ch[:, fade_in : patch_ch.shape[1] - fade_out]
    out_blend = equal_power_crossfade(
        patch_ch[:, patch_ch.shape[1] - fade_out :],
        orig_audio[:, fade_out_start:fade_out_end],
    )

    out_audio = np.ascontiguousarray(
        np.concatenate([prefix_exact, in_blend, middle, out_blend, suffix_exact], axis=1),
        dtype=orig_audio.dtype,
    )

    metrics = SpliceMetrics(
        source_sample_rate=int(sr),
        source_channels=int(orig_channels),
        original_num_samples=int(orig_total),
        patched_num_samples=int(out_audio.shape[1]),
        edit_start_sample=int(adj_start),
        edit_end_sample=int(adj_end),
        fade_in_start_sample=int(fade_in_start),
        fade_out_end_sample=int(fade_out_end),
        fade_ms=float(fade_ms),
        preserve_duration=preserve_duration,
        ref_lufs=float(ref_lufs),
        patch_lufs_before=float(before_lufs),
        patch_lufs_after=float(after_lufs),
        gain_applied_db=float(gain_db),
        eq_applied=eq_applied,
        hf_air_applied=hf_air_applied,
        duration_delta_samples=int(out_audio.shape[1] - orig_total),
        absorbed_in_pause_samples=int(absorbed_samples),
        time_fit_ratio=round(float(time_fit_ratio), 4),
        start_offset_ms=round(float(start_offset_ms), 2),
        end_offset_ms=round(float(end_offset_ms), 2),
    )
    return out_audio, metrics


def _trim_dead_silence_ends(patch: np.ndarray, sr: int, max_target_samples: int) -> np.ndarray:
    """Trim leading/trailing near-silence (< -42 dB peak) only when patch overflows its slot."""
    cur_len = len(patch)
    excess = cur_len - max_target_samples
    if excess <= int(0.02 * sr) or cur_len < int(0.18 * sr):
        return patch

    hop = max(1, int(round(0.005 * sr)))
    win = max(hop, int(round(0.010 * sr)))
    if cur_len < win:
        return patch

    starts = range(0, cur_len - win + 1, hop)
    rms = np.array([float(np.sqrt(np.mean(patch[i : i + win] ** 2))) for i in starts], dtype=np.float64)
    if rms.size == 0:
        return patch
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return patch

    thresh = max(peak_rms * 0.008, 1e-5)
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return patch

    guard = int(round(0.025 * sr))
    min_keep = int(round(0.12 * sr))
    speech_start = max(0, int(active[0]) * hop - guard)
    speech_end = min(cur_len, int(active[-1]) * hop + win + guard)
    if speech_end - speech_start < min_keep:
        return patch

    # Trim trailing dead silence first, then leading, stopping as soon as excess is recovered.
    trim_right = min(excess, max(0, cur_len - speech_end))
    trim_left = min(excess - trim_right, speech_start)
    new_start = trim_left
    new_end = cur_len - trim_right
    if new_end - new_start < min_keep:
        return patch
    return patch[new_start:new_end]


def _linear_resample_array(arr: np.ndarray, target_len: int) -> np.ndarray:
    cur_len = arr.shape[1]
    if cur_len == target_len:
        return arr
    x_old = np.linspace(0.0, 1.0, cur_len, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    out = np.empty((arr.shape[0], target_len), dtype=np.float32)
    for ch in range(arr.shape[0]):
        out[ch] = np.interp(x_new, x_old, arr[ch].astype(np.float64)).astype(np.float32)
    return out


def _wsola_find_match(
    mono: np.ndarray,
    ref: np.ndarray,
    nom_in: int,
    lo: int,
    hi: int,
    max_seek: int,
) -> int:
    """Pick input offset in [lo, hi] minimizing waveform phase mismatch with ref overlap."""
    nom_clamped = max(lo, min(hi, nom_in))
    if hi <= lo:
        return nom_clamped
    ref_e = float(np.dot(ref, ref))
    if ref_e <= 1e-10:
        return nom_clamped

    ref_len = len(ref)
    cand = mono[lo : hi + ref_len]
    dots = np.correlate(cand, ref, mode="valid")
    sq = np.concatenate(([0.0], np.cumsum(cand * cand)))
    cand_e = np.maximum(sq[ref_len:] - sq[:-ref_len], 1e-12)
    offsets = (np.arange(len(dots), dtype=np.float64) + lo - nom_clamped) / float(max(1, max_seek))
    score = (dots / np.sqrt(ref_e * cand_e)) - 1e-4 * (offsets * offsets)
    return lo + int(np.argmax(score))


def _time_fit_array(arr: np.ndarray, target_len: int, *, sr: int = 44100) -> np.ndarray:
    """Pitch- and formant-preserving stereo-coherent WSOLA time-scale modification."""
    cur_len = arr.shape[1]
    if cur_len == target_len or target_len <= 0:
        return arr

    win_len = max(128, int(round(0.024 * sr)))
    win_len += win_len % 2
    hs = win_len // 2
    max_seek = max(32, int(round(0.012 * sr)))

    if cur_len < win_len + 16 or target_len < win_len + 16:
        return _linear_resample_array(arr, target_len)

    t_idx = np.arange(win_len, dtype=np.float64) + 0.5
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_idx / win_len))
    w0 = win.copy()
    w0[:hs] = 1.0

    channels = arr.shape[0]
    arr64 = arr.astype(np.float64)
    mono = np.mean(arr64, axis=0)
    out = np.zeros((channels, target_len), dtype=np.float64)
    win_sum = np.zeros(target_len, dtype=np.float64)

    out[:, :win_len] += arr64[:, :win_len] * w0[np.newaxis, :]
    win_sum[:win_len] += w0
    prev_in = 0
    pos_out = hs
    scale = (cur_len - win_len) / float(max(1, target_len - win_len))

    while pos_out + win_len < target_len:
        ref = mono[prev_in + hs : prev_in + win_len]
        nom_in = max(0, min(cur_len - win_len, int(round(pos_out * scale))))
        lo = max(0, nom_in - max_seek)
        hi = min(cur_len - win_len, nom_in + max_seek)
        best_in = _wsola_find_match(mono, ref, nom_in, lo, hi, max_seek)
        out[:, pos_out : pos_out + win_len] += arr64[:, best_in : best_in + win_len] * win[np.newaxis, :]
        win_sum[pos_out : pos_out + win_len] += win
        prev_in = best_in
        pos_out += hs

    rem = target_len - pos_out
    w_end = np.ones(rem, dtype=np.float64)
    w_end[:hs] = win[:hs]
    ref_end = mono[prev_in + hs : prev_in + win_len]
    nom_end = cur_len - rem
    lo_end = max(0, nom_end - max_seek)
    best_end = _wsola_find_match(mono, ref_end, nom_end, lo_end, nom_end, max_seek)
    out[:, pos_out:target_len] += arr64[:, best_end : best_end + rem] * w_end[np.newaxis, :]
    win_sum[pos_out:target_len] += w_end

    return (out / np.maximum(win_sum[np.newaxis, :], 1e-8)).astype(np.float32)
