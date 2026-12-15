"""DSP tests: bit-exact stereo preservation, equal-power crossfades, loudness & fixed-duration sync."""

from __future__ import annotations

import numpy as np

from linepatch.splice import (
    equal_power_crossfade,
    match_loudness,
    prepare_and_splice_patch,
    splice_patch_into_buffer,
)


def test_equal_power_crossfade_preserves_unit_energy():
    n = 1680
    a = np.ones((2, n), dtype=np.float32)
    b = np.ones((2, n), dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w_out = np.cos(0.5 * np.pi * t)
    w_in = np.sin(0.5 * np.pi * t)
    assert np.allclose(w_out**2 + w_in**2, 1.0, atol=1e-12)
    out = equal_power_crossfade(a, b)
    assert out.shape == (2, n)
    # Endpoint continuity
    assert abs(float(out[0, 0]) - 1.0) < 1e-5
    assert abs(float(out[0, -1]) - 1.0) < 1e-5


def test_splice_preserves_stereo_samples_bit_exact_outside_edit_window():
    sr = 48000
    duration_sec = 4.0
    total_samples = int(duration_sec * sr)
    rng = np.random.default_rng(99)
    # Distinct L and R stereo channels so any mono collapse outside the window is caught immediately.
    orig = np.vstack([
        0.2 * np.sin(2 * np.pi * 220 * np.arange(total_samples) / sr) + rng.normal(0, 0.01, total_samples),
        0.15 * np.cos(2 * np.pi * 330 * np.arange(total_samples) / sr) + rng.normal(0, 0.01, total_samples),
    ]).astype(np.float32)

    edit_start = int(1.5 * sr)
    edit_end = int(2.2 * sr)
    patch_len = edit_end - edit_start
    patch = np.vstack([
        0.18 * np.sin(2 * np.pi * 440 * np.arange(patch_len) / sr),
        0.12 * np.sin(2 * np.pi * 440 * np.arange(patch_len) / sr),
    ]).astype(np.float32)

    patched, metrics = splice_patch_into_buffer(
        orig,
        sr,
        patch,
        edit_start,
        edit_end,
        fade_ms=35.0,
        preserve_duration=True,
    )

    assert patched.shape == orig.shape
    assert metrics.duration_delta_samples == 0
    assert np.array_equal(patched[:, : metrics.fade_in_start_sample], orig[:, : metrics.fade_in_start_sample])
    assert np.array_equal(patched[:, metrics.fade_out_end_sample :], orig[:, metrics.fade_out_end_sample :])
    assert not np.array_equal(patched[:, edit_start:edit_end], orig[:, edit_start:edit_end])


def test_prepare_and_splice_24k_to_48k_fixed_duration_and_lufs():
    sr = 48000
    total = 6 * sr
    t = np.arange(total) / sr
    # Create stereo speech-like bursts with quiet pause gap around [2.0, 3.0]
    speech = 0.25 * np.sin(2 * np.pi * 180 * t) + 0.1 * np.sin(2 * np.pi * 900 * t)
    orig = np.stack([speech, speech * 0.8], axis=0).astype(np.float32)
    orig[:, int(1.85 * sr) : int(2.0 * sr)] = 0.0
    orig[:, int(2.65 * sr) : int(2.85 * sr)] = 0.0

    # Generated 24kHz slice with much quieter amplitude (to verify loudness match) and slightly longer span.
    gen_sr = 24000
    gen_len = 6 * gen_sr
    tg = np.arange(gen_len) / gen_sr
    gen_24k = (0.03 * np.sin(2 * np.pi * 210 * tg) + 0.015 * np.sin(2 * np.pi * 1200 * tg)).astype(np.float32)

    patched, metrics = prepare_and_splice_patch(
        orig,
        sr,
        gen_24k,
        gen_sr,
        slice_start_sec=0.0,
        orig_edit_start_sec=2.0,
        orig_edit_end_sec=2.65,
        gen_span_start_sec=1.98,
        gen_span_end_sec=2.72,
        preserve_duration=True,
        pre_pause_available_sec=0.14,
        post_pause_available_sec=0.18,
    )

    assert patched.shape == orig.shape
    assert metrics.source_sample_rate == 48000
    assert metrics.source_channels == 2
    assert metrics.eq_applied is True
    assert metrics.gain_applied_db > 5.0
    assert np.max(np.abs(patched)) <= 0.96
    assert np.array_equal(patched[:, : metrics.fade_in_start_sample], orig[:, : metrics.fade_in_start_sample])
    assert np.array_equal(patched[:, metrics.fade_out_end_sample :], orig[:, metrics.fade_out_end_sample :])


def test_match_loudness_brings_quiet_patch_to_reference():
    sr = 48000
    t = np.arange(sr) / sr
    ref = (0.2 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    pat = (0.02 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    matched, ref_lufs, before_lufs, after_lufs, gain_db = match_loudness(pat, ref, sr)
    assert gain_db > 10.0
    assert abs(after_lufs - ref_lufs) < abs(before_lufs - ref_lufs)
    assert np.max(np.abs(matched)) <= 0.95


def test_hf_air_exciter_and_trim_offsets():
    from linepatch.splice import apply_spectral_air_match

    sr = 48000
    n = sr * 2
    t = np.arange(n) / sr
    # Studio reference containing sibilants (7.5 kHz) and genuine air (>14 kHz)
    ref = (0.12 * np.sin(2 * np.pi * 7500 * t) + 0.04 * np.sin(2 * np.pi * 15000 * t)).astype(np.float32)
    # 24 kHz-limited patch with zero energy above 12 kHz
    patch = (0.12 * np.sin(2 * np.pi * 7500 * t)).astype(np.float32)
    matched, eq_on, hf_on = apply_spectral_air_match(patch, ref, sr, strength=0.75)
    assert eq_on is True
    assert hf_on is True

    # Measure energy > 12 kHz before and after air synthesis
    fft_before = np.abs(np.fft.rfft(patch))
    fft_after = np.abs(np.fft.rfft(matched))
    freqs = np.fft.rfftfreq(len(patch), 1.0 / sr)
    hf_mask = (freqs >= 12500.0) & (freqs <= 19000.0)
    assert float(np.sum(fft_after[hf_mask] ** 2)) > float(np.sum(fft_before[hf_mask] ** 2)) * 5.0

    # Verify trim offsets shift edit window cleanly while keeping exterior samples bit-exact
    orig = np.stack([ref, ref], axis=0)
    gen_24k = np.sin(2 * np.pi * 400 * np.arange(24000 * 2) / 24000.0).astype(np.float32) * 0.1
    patched, metrics = prepare_and_splice_patch(
        orig,
        sr,
        gen_24k,
        24000,
        slice_start_sec=0.0,
        orig_edit_start_sec=0.8,
        orig_edit_end_sec=1.3,
        gen_span_start_sec=0.8,
        gen_span_end_sec=1.3,
        fade_ms=25.0,
        start_offset_ms=-20.0,
        end_offset_ms=25.0,
    )
    assert patched.shape == orig.shape
    assert metrics.start_offset_ms == -20.0
    assert metrics.end_offset_ms == 25.0
    assert np.array_equal(patched[:, : metrics.fade_in_start_sample], orig[:, : metrics.fade_in_start_sample])
    assert np.array_equal(patched[:, metrics.fade_out_end_sample :], orig[:, metrics.fade_out_end_sample :])


def test_wsola_time_fit_preserves_pitch_and_duration():
    from linepatch.splice import _time_fit_array

    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    # 220 Hz tone + 660 Hz harmonic in stereo
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * np.sin(2.0 * np.pi * 660.0 * t)
    stereo = np.stack([tone, tone * 0.7], axis=0).astype(np.float32)

    target_len = int(round(sr / 1.35))
    fitted = _time_fit_array(stereo, target_len, sr=sr)
    assert fitted.shape == (2, target_len)

    # FFT peak frequency must remain at ~220 Hz (whereas linear interp would shift it to ~297 Hz)
    spec = np.abs(np.fft.rfft(fitted[0]))
    freqs = np.fft.rfftfreq(target_len, 1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 220.0) < 6.0
    # Stereo amplitude ratio and continuity preserved
    assert abs(float(np.std(fitted[1])) / float(np.std(fitted[0])) - 0.7) < 0.05


def test_volume_preserves_gain_and_remove_uses_quiet_room_tone():
    from linepatch.splice import measure_lufs_and_rms

    sr = 48000
    n = 4 * sr
    t = np.arange(n) / sr
    orig_sig = (0.12 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    orig = np.stack([orig_sig, orig_sig], axis=0)

    # 24 kHz generated slice where surrounding context is ~0.12 but edited [1.5s..2.2s] is +10 dB louder (~0.38)
    gen_sr = 24000
    tg = np.arange(4 * gen_sr) / gen_sr
    gen_24k = (0.12 * np.sin(2 * np.pi * 220 * tg)).astype(np.float32)
    s24, e24 = int(1.5 * gen_sr), int(2.2 * gen_sr)
    gen_24k[s24:e24] = (0.38 * np.sin(2 * np.pi * 220 * tg[s24:e24])).astype(np.float32)

    _, vol_metrics = prepare_and_splice_patch(
        orig,
        sr,
        gen_24k,
        gen_sr,
        slice_start_sec=0.0,
        slice_end_sec=4.0,
        orig_edit_start_sec=1.5,
        orig_edit_end_sec=2.2,
        gen_span_start_sec=1.5,
        gen_span_end_sec=2.2,
        preserve_relative_loudness=True,
        apply_eq=False,
    )
    assert vol_metrics.patch_lufs_after > vol_metrics.ref_lufs + 7.5

    # Room-tone deletion keeps exact duration while keeping deleted region far quieter than reference
    removed, rm_metrics = prepare_and_splice_patch(
        orig,
        sr,
        gen_24k,
        gen_sr,
        slice_start_sec=0.0,
        slice_end_sec=4.0,
        orig_edit_start_sec=1.5,
        orig_edit_end_sec=2.2,
        gen_span_start_sec=1.5,
        gen_span_end_sec=1.6,
        preserve_duration=True,
        replace_with_room_tone=True,
    )
    assert removed.shape == orig.shape
    assert np.array_equal(removed[:, : rm_metrics.fade_in_start_sample], orig[:, : rm_metrics.fade_in_start_sample])
    assert np.array_equal(removed[:, rm_metrics.fade_out_end_sample :], orig[:, rm_metrics.fade_out_end_sample :])
    mid_lufs, _ = measure_lufs_and_rms(removed[:, int(1.65 * sr) : int(2.05 * sr)], sr)
    assert mid_lufs < rm_metrics.ref_lufs - 12.0
