"""Tests for media loading/export (incl. MP4 -c:v copy) and Issue #23 + WER verification."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from linepatch.exceptions import ExportError, MediaLoadError, UnsupportedMediaError
from linepatch.media import export_media, find_ffmpeg_tools, load_audio_file, probe_media
from linepatch.verify import analyze_vocal_intensity, compute_wer


def test_load_missing_and_unsupported_fail_loudly(tmp_path: Path):
    with pytest.raises(MediaLoadError):
        load_audio_file(tmp_path / "does_not_exist.wav")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(UnsupportedMediaError):
        load_audio_file(bad_file)


def test_export_preserves_sample_rate_and_channels(tmp_path: Path):
    sr = 48000
    samples = np.random.default_rng(4).normal(0, 0.05, size=(2, sr * 2)).astype(np.float32)
    src = tmp_path / "src.wav"
    sf.write(str(src), samples.T, sr, format="WAV", subtype="PCM_24")

    loaded, loaded_sr, info = load_audio_file(src)
    assert loaded_sr == 48000
    assert info.channels == 2
    assert loaded.shape == (2, sr * 2)

    out_wav = export_media(loaded, loaded_sr, tmp_path / "out.wav", wav_subtype=info.subtype)
    out_info = sf.info(str(out_wav))
    assert out_info.samplerate == 48000
    assert out_info.channels == 2
    assert out_info.frames == sr * 2

    out_flac = export_media(loaded, loaded_sr, tmp_path / "out.flac")
    assert sf.info(str(out_flac)).samplerate == 48000

    out_mp3 = export_media(loaded, loaded_sr, tmp_path / "out.mp3")
    assert out_mp3.exists() and out_mp3.stat().st_size > 1000

    with pytest.raises(ExportError):
        export_media(loaded, loaded_sr, tmp_path / "no_video.mp4", source_path=src, has_video=False)


def test_video_mp4_stream_copy_remux(tmp_path: Path):
    ffmpeg_bin, _ = find_ffmpeg_tools()
    sr = 48000
    src_wav = tmp_path / "audio.wav"
    audio = (0.15 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)).astype(np.float32)
    stereo = np.stack([audio, audio], axis=0)
    sf.write(str(src_wav), stereo.T, sr, format="WAV", subtype="PCM_16")

    src_mp4 = tmp_path / "clip.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2:r=24",
            "-i",
            str(src_wav),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    loaded, loaded_sr, info = load_audio_file(src_mp4)
    assert info.has_video is True
    assert loaded_sr == 48000

    out_mp4 = export_media(
        loaded,
        loaded_sr,
        tmp_path / "patched.mp4",
        source_path=src_mp4,
        has_video=True,
    )
    out_info = probe_media(out_mp4)
    assert out_info.has_video is True
    assert out_info.video_codec == info.video_codec


def test_shouting_intensity_detection_and_wer():
    sr = 48000
    t = np.arange(sr) / sr
    calm = (0.04 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert analyze_vocal_intensity(calm, sr).shouting_advisory is False

    # High-RMS strained high-mid shouting waveform
    shout = np.clip(0.55 * np.sin(2 * np.pi * 320 * t) + 0.45 * np.sin(2 * np.pi * 2600 * t), -0.98, 0.98).astype(np.float32)
    rep = analyze_vocal_intensity(shout, sr)
    assert rep.shouting_advisory is True
    assert "Issue #23" in (rep.advisory_message or "")

    assert compute_wer("join us next thursday at noon", "Join us next Thursday at noon.") == 0.0
    assert compute_wer("thursday", "tuesday") == 1.0


def test_locate_non_content_span_uses_word_midpoint():
    from linepatch.align import ContextWindow, WordToken
    from linepatch.verify import locate_span_in_transcript

    words = [
        WordToken(0, "the", 0.56, 0.82),
        WordToken(1, "biggest", 0.82, 1.14),
        WordToken(2, "victory", 1.14, 1.62),
        WordToken(3, "is", 1.62, 2.02),
    ]
    ctx = ContextWindow(
        slice_start=0.0,
        slice_end=3.0,
        span_start=0.80,
        span_end=1.64,
        edit_start_in_slice=0.80,
        edit_end_in_slice=1.64,
        selected_words=words[1:3],
        prefix_words=words[0:1],
        suffix_words=words[3:4],
        selected_text="biggest victory",
        context_transcript="the biggest victory is",
        pre_pause_available=0.0,
        post_pause_available=0.0,
        word_count=2,
        exceeds_word_guideline=False,
        needs_phrase_split=False,
        split_suggestions=[],
    )
    _, _, extracted = locate_span_in_transcript(
        words,
        ctx,
        3.0,
        3.0,
        task="pitch",
        expected_target="biggest victory",
    )
    assert extracted == "biggest victory"


def test_locate_remove_bounds_and_non_content_anchors():
    from linepatch.align import ContextWindow, WordToken
    from linepatch.auk_bridge import CandidateTake
    from linepatch.models import separate_vocals_and_accompaniment
    from linepatch.verify import locate_span_in_transcript, verify_and_rank_candidates

    words = [
        WordToken(0, "the", 0.1, 0.35),
        WordToken(1, "quick", 0.4, 0.7),
        WordToken(2, "brown", 0.75, 1.05),
        WordToken(3, "fox", 1.1, 1.45),
    ]
    ctx_start = ContextWindow(
        slice_start=0.0,
        slice_end=2.0,
        span_start=0.1,
        span_end=0.35,
        edit_start_in_slice=0.1,
        edit_end_in_slice=0.35,
        selected_words=words[0:1],
        prefix_words=[],
        suffix_words=words[1:],
        selected_text="the",
        context_transcript="the quick brown fox",
        pre_pause_available=0.0,
        post_pause_available=0.05,
        word_count=1,
        exceeds_word_guideline=False,
        needs_phrase_split=False,
        split_suggestions=[],
    )
    gen_removed_start = [
        WordToken(0, "quick", 0.1, 0.4),
        WordToken(1, "brown", 0.45, 0.75),
        WordToken(2, "fox", 0.8, 1.15),
    ]
    _, _, extracted_start = locate_span_in_transcript(
        gen_removed_start,
        ctx_start,
        2.0,
        1.5,
        task="remove",
        expected_target="",
    )
    assert extracted_start == ""

    # Missed suffix anchor must not grab trailing surviving words during remove
    ctx_mid = ContextWindow(
        slice_start=0.0,
        slice_end=2.0,
        span_start=0.75,
        span_end=1.05,
        edit_start_in_slice=0.75,
        edit_end_in_slice=1.05,
        selected_words=words[2:3],
        prefix_words=words[0:2],
        suffix_words=[WordToken(3, "kangaroo", 1.1, 1.45)],
        selected_text="brown",
        context_transcript="the quick brown kangaroo",
        pre_pause_available=0.05,
        post_pause_available=0.05,
        word_count=1,
        exceeds_word_guideline=False,
        needs_phrase_split=False,
        split_suggestions=[],
    )
    gen_removed_mid_miss_suffix = [
        WordToken(0, "the", 0.1, 0.3),
        WordToken(1, "quick", 0.35, 0.65),
        WordToken(2, "fox", 0.75, 1.05),
        WordToken(3, "ran", 1.1, 1.4),
    ]
    _, _, extracted_mid = locate_span_in_transcript(
        gen_removed_mid_miss_suffix,
        ctx_mid,
        2.0,
        1.5,
        task="remove",
        expected_target="",
    )
    assert extracted_mid == ""

    # Duplicate word before matched prefix must not capture earlier occurrence in anchor fallback
    words_dup = [
        WordToken(0, "win", 0.1, 0.35),
        WordToken(1, "or", 0.4, 0.55),
        WordToken(2, "lose", 0.6, 0.9),
        WordToken(3, "later", 0.95, 1.3),
    ]
    ctx_dup = ContextWindow(
        slice_start=0.0,
        slice_end=2.0,
        span_start=0.6,
        span_end=0.9,
        edit_start_in_slice=0.6,
        edit_end_in_slice=0.9,
        selected_words=[words_dup[2]],
        prefix_words=words_dup[0:2],
        suffix_words=[words_dup[3]],
        selected_text="lose",
        context_transcript="win or lose later",
        pre_pause_available=0.0,
        post_pause_available=0.0,
        word_count=1,
        exceeds_word_guideline=False,
        needs_phrase_split=False,
        split_suggestions=[],
    )
    gen_dup = [
        WordToken(0, "win", 0.1, 0.3),
        WordToken(1, "extra", 0.32, 0.5),
        WordToken(2, "or", 0.52, 0.7),
        WordToken(3, "win", 0.75, 1.05),
        WordToken(4, "soon", 1.1, 1.4),
    ]
    s_dup, e_dup, ext_dup = locate_span_in_transcript(
        gen_dup,
        ctx_dup,
        2.0,
        1.6,
        task="replace",
        expected_target="win",
    )
    assert ext_dup == "win"
    assert s_dup >= 0.70

    # Verify add_nonverbal extends span onto the insertion side gap
    ctx_nv = ContextWindow(
        slice_start=0.0,
        slice_end=3.0,
        span_start=0.80,
        span_end=1.30,
        edit_start_in_slice=0.80,
        edit_end_in_slice=1.30,
        selected_words=[WordToken(1, "victory", 0.80, 1.30)],
        prefix_words=[WordToken(0, "the", 0.20, 0.45)],
        suffix_words=[WordToken(2, "is", 1.35, 1.65)],
        selected_text="victory",
        context_transcript="the victory is",
        pre_pause_available=0.1,
        post_pause_available=0.05,
        word_count=1,
        exceeds_word_guideline=False,
        needs_phrase_split=False,
        split_suggestions=[],
    )
    gen_nv = [
        WordToken(0, "the", 0.20, 0.45),
        WordToken(1, "victory", 1.10, 1.55),
        WordToken(2, "is", 1.60, 1.90),
    ]
    nv_s, nv_e, nv_txt = locate_span_in_transcript(
        gen_nv,
        ctx_nv,
        3.0,
        3.2,
        task="add_nonverbal",
        expected_target="victory",
        remove_side="before",
    )
    assert nv_txt == "victory"
    assert nv_s <= 0.55 and nv_e >= 1.55

    # Verify AuK fallback vocal subtraction uses projection scaling
    import linepatch.models as models_mod

    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    true_vox = (0.3 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
    true_inst = (0.15 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
    mix = np.stack([true_vox + true_inst, true_vox + true_inst], axis=0)
    orig_runner = models_mod.run_serialized_auk
    try:
        models_mod.run_serialized_auk = lambda *a, **kw: (true_vox * 0.5, 24000)
        vox_out, inst_out, backend = separate_vocals_and_accompaniment(mix, sr, prefer_backend="auk")
    finally:
        models_mod.run_serialized_auk = orig_runner
    assert backend == "auk:separate_vocals"
    assert np.allclose(inst_out[0], true_inst, atol=1e-3)
    assert np.allclose(vox_out[0], true_vox, atol=1e-3)
    _ = verify_and_rank_candidates, CandidateTake
