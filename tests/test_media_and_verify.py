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
