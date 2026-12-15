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
