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
    duration_delta_samples: int
    absorbed_in_pause_samples: int
    time_fit_ratio: float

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


def apply_spectral_air_match(
    patch: np.ndarray,
    ref_context: np.ndarray,
    sr: int,
    *,
    strength: float = 0.65,
    max_boost_db: float = 5.5,
) -> tuple[np.ndarray, bool]:
    """Match vocal spectral tilt/air (300 Hz - 11.5 kHz) using a linear-phase FIR EQ."""
    if patch.size < 512 or ref_context.size < 512 or sr < 8000:
        return np.ascontiguousarray(patch, dtype=np.float32), False

    ref_mono = ref_context.mean(axis=0) if ref_context.ndim == 2 else ref_context
    patch_mono = patch[0] if patch.ndim == 2 else patch

    nperseg = min(1024, len(patch_mono), len(ref_mono))
    if nperseg < 256:
        return np.ascontiguousarray(patch, dtype=np.float32), False

    freqs, psd_ref = welch(ref_mono.astype(np.float64), fs=sr, nperseg=nperseg)
    _, psd_pat = welch(patch_mono.astype(np.float64), fs=sr, nperseg=nperseg)

    nyquist = sr * 0.5
    band_edges = np.array([150, 300, 600, 1200, 2400, 4800, 7500, 10500, 11800], dtype=np.float64)
    band_edges = band_edges[band_edges < nyquist * 0.96]
    if len(band_edges) < 4:
        return np.ascontiguousarray(patch, dtype=np.float32), False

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
    # Remove any duplicate/non-monotonic frequency points before firwin2.
    keep_mask = np.concatenate(([True], np.diff(ctrl_freqs) > 1e-6))
    ctrl_freqs = ctrl_freqs[keep_mask]
    ctrl_gains = ctrl_gains[keep_mask]
    if len(ctrl_freqs) < 3 or ctrl_freqs[-1] != 1.0:
        ctrl_freqs[-1] = 1.0
    numtaps = 129
    taps = firwin2(numtaps, ctrl_freqs, ctrl_gains)

    filtered = oaconvolve(patch_mono.astype(np.float64), taps, mode="same")
    # Preserve edge continuity and avoid boundary zeroing.
    return np.ascontiguousarray(filtered, dtype=np.float32), True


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
    orig_edit_start_sec: float,
    orig_edit_end_sec: float,
    gen_span_start_sec: float,
    gen_span_end_sec: float,
    fade_ms: float = 35.0,
    preserve_duration: bool = True,
    pre_pause_available_sec: float = 0.0,
    post_pause_available_sec: float = 0.0,
    apply_eq: bool = True,
) -> tuple[np.ndarray, SpliceMetrics]:
    """Extract edited span from 24kHz AuK slice, DSP-match, and splice bit-exacts elsewhere."""
    orig_channels, orig_total = orig_audio.shape
    slice_start_sample = max(0, int(round(slice_start_sec * orig_sr)))
    orig_edit_start = max(0, min(orig_total, int(round(orig_edit_start_sec * orig_sr))))
    orig_edit_end = max(orig_edit_start + 1, min(orig_total, int(round(orig_edit_end_sec * orig_sr))))

    # Refine cut points inside gen_slice_24k to local low-energy valleys.
    g_start_refined, _ = find_energy_valley(
        gen_slice_24k,
        gen_sr,
        max(0.0, gen_span_start_sec - 0.03),
        min(len(gen_slice_24k) / float(gen_sr), gen_span_start_sec + 0.03),
    )
    g_end_refined, _ = find_energy_valley(
        gen_slice_24k,
        gen_sr,
        max(g_start_refined + 0.02, gen_span_end_sec - 0.03),
        min(len(gen_slice_24k) / float(gen_sr), gen_span_end_sec + 0.03),
    )
    gs_idx = max(0, int(round(g_start_refined * gen_sr)))
    ge_idx = max(gs_idx + 1, min(len(gen_slice_24k), int(round(g_end_refined * gen_sr))))
    patch_24k = gen_slice_24k[gs_idx:ge_idx]

    # Reference context from the untouched surrounding slice (excluding edit span when wide enough).
    slice_end_sample = min(orig_total, slice_start_sample + int(round(24.0 * orig_sr)))
    ref_left = orig_audio[:, slice_start_sample:orig_edit_start]
    ref_right = orig_audio[:, orig_edit_end:slice_end_sample]
    ref_parts = [p for p in (ref_left, ref_right) if p.shape[1] >= int(0.15 * orig_sr)]
    ref_context = np.concatenate(ref_parts, axis=1) if ref_parts else orig_audio[:, orig_edit_start:orig_edit_end]

    # 1. Upsample mono patch from 24 kHz to source sample rate.
    patch_up = resample_audio(patch_24k[np.newaxis, :], gen_sr, orig_sr)[0]

    # 2. Spectral / air tilt match.
    eq_applied = False
    if apply_eq:
        patch_up, eq_applied = apply_spectral_air_match(patch_up, ref_context, orig_sr)

    # 3. LUFS / RMS loudness match.
    patch_matched, ref_lufs, before_lufs, after_lufs, gain_db = match_loudness(patch_up, ref_context, orig_sr)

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
                patch_ch = _time_fit_array(patch_ch, target_len)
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
        duration_delta_samples=int(out_audio.shape[1] - orig_total),
        absorbed_in_pause_samples=int(absorbed_samples),
        time_fit_ratio=round(float(time_fit_ratio), 4),
    )
    return out_audio, metrics


def _time_fit_array(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linear/polyphase time-fit fallback when extra word delta exceeds pause room."""
    cur_len = arr.shape[1]
    if cur_len == target_len:
        return arr
    x_old = np.linspace(0.0, 1.0, cur_len, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    out = np.empty((arr.shape[0], target_len), dtype=np.float32)
    for ch in range(arr.shape[0]):
        out[ch] = np.interp(x_new, x_old, arr[ch].astype(np.float64)).astype(np.float32)
    return out
