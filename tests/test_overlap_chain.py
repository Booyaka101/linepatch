"""Tests for boundary-conditioned overlap-add chaining beyond the 24s AuK cap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from linepatch import cli
from linepatch.align import PauseSpan, TranscriptResult, WordToken
from linepatch.auk_bridge import (
    CandidateTake,
    cosine_overlap_add,
    generate_chained_candidates,
    measure_and_align_seam,
    plan_overlap_chunks,
)
from linepatch.media import MediaInfo, resample_audio
from linepatch.pipeline import (
    ProjectSession,
    execute_batch_split_edit,
    execute_overlap_chained_edit,
)
from linepatch.verify import IntensityReport


def test_plan_overlap_chunks_respects_24s_cap_and_snaps_to_pauses():
    sr = 24000
    # Short clip fits in 1 chunk with zero overlap.
    short = plan_overlap_chunks(int(18.0 * sr), sr, max_chunk_sec=22.0, overlap_sec=1.5)
    assert len(short) == 1
    assert short[0].overlap_left_samples == 0
    assert short[0].overlap_right_samples == 0

    # 55-second clip tiles cleanly into <=22s chunks with 1.5s overlaps and pause snapping.
    total = int(55.0 * sr)
    pauses = [10.0, 18.5, 36.2, 48.0]
    plans = plan_overlap_chunks(total, sr, max_chunk_sec=22.0, overlap_sec=1.5, pause_centers_sec=pauses)
    assert len(plans) >= 3
    assert plans[0].start_sample == 0
    assert plans[-1].end_sample == total
    for chunk in plans:
        assert chunk.duration_sec <= 22.0 + 1e-6
        assert chunk.duration_sec <= 24.0
    for prev_c, next_c in zip(plans, plans[1:]):
        overlap = prev_c.end_sample - next_c.start_sample
        assert overlap > 0
        assert overlap == prev_c.overlap_right_samples == next_c.overlap_left_samples

    # First seam should snap near the 18.5s pause center.
    first_seam_mid = 0.5 * (plans[0].end_sec + plans[1].start_sec)
    assert abs(first_seam_mid - 18.5) < 0.05

    with pytest.raises(ValueError, match="max_chunk_sec"):
        plan_overlap_chunks(total, sr, max_chunk_sec=30.0)
    with pytest.raises(ValueError, match="overlap_sec"):
        plan_overlap_chunks(total, sr, max_chunk_sec=20.0, overlap_sec=12.0)


def test_cosine_overlap_add_preserves_coherent_wave_and_fixes_loudness_phase_and_lag():
    sr = 24000
    ov = int(1.0 * sr)
    total_len = int(4.0 * sr)
    t = np.arange(total_len, dtype=np.float64) / sr
    tone = (0.20 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    # 1. Exact coherent overlap stitches with zero amplitude dip or bump.
    split = int(2.5 * sr)
    prev_a = tone[:split]
    next_a = tone[split - ov :]
    stitched, report = cosine_overlap_add(prev_a, next_a, ov, sr, seam_index=0, seam_sec=2.0)
    assert stitched.size == total_len
    assert report.continuity_ok is True
    assert report.phase_correlation > 0.99
    assert not report.polarity_inverted
    assert abs(report.lufs_delta_db) < 0.1
    assert float(np.max(np.abs(stitched - tone))) < 1e-4

    # 2. Loudness mismatch (+4 dB hotter incoming chunk) is trimmed smoothly across the seam.
    gain_4db = float(10.0 ** (4.0 / 20.0))
    stitched_gain, rep_gain = cosine_overlap_add(prev_a, np.clip(next_a * gain_4db, -1.0, 1.0).astype(np.float32), ov, sr)
    assert rep_gain.continuity_ok is True
    assert rep_gain.lufs_delta_db < -3.0
    assert rep_gain.gain_correction_db < -3.0
    assert float(np.max(np.abs(stitched_gain - tone))) < 5e-3

    # 3. Polarity inversion on incoming chunk is detected and corrected instead of cancelling out.
    stitched_inv, rep_inv = cosine_overlap_add(prev_a, (-next_a).astype(np.float32), ov, sr)
    assert rep_inv.polarity_inverted is True
    assert rep_inv.phase_correlation > 0.99
    assert rep_inv.continuity_ok is True
    # Midpoint of crossfade must retain full tone amplitude (no null cancellation).
    mid_region = stitched_inv[split - ov : split]
    assert float(np.sqrt(np.mean(mid_region**2))) > 0.12

    # 4. Small phase lag (10 samples ~ 0.4ms) is aligned before crossfade.
    lag_shift = 10
    lagged_next = np.concatenate([np.zeros(lag_shift, dtype=np.float32), next_a[:-lag_shift]])
    _, rep_lag = cosine_overlap_add(prev_a, lagged_next, ov, sr)
    assert rep_lag.lag_samples == -lag_shift
    assert rep_lag.phase_correlation > 0.98
    assert rep_lag.continuity_ok is True

    # 5. Silent overlap seam stays numerically clean.
    sil_a = np.zeros(sr, dtype=np.float32)
    sil_b = np.zeros(sr, dtype=np.float32)
    _, _, _, rep_sil = measure_and_align_seam(sil_a, sil_b, sr)
    assert rep_sil.continuity_ok is True
    assert rep_sil.gain_correction_db == 0.0


def test_generate_chained_candidates_conditions_boundaries_beyond_24s(monkeypatch):
    sr = 48000
    dur = 36.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # Distinct 220 Hz source signal across 36 seconds (>24s AuK cap).
    src_audio = np.stack(
        [0.15 * np.sin(2.0 * np.pi * 220.0 * t), 0.15 * np.sin(2.0 * np.pi * 220.0 * t)],
        axis=0,
    ).astype(np.float32)

    seen_chunks: list[tuple[float, np.ndarray]] = []

    def fake_gen(chunk_audio, chunk_sr, instruction, gen_seconds, **kwargs):
        chunk_mono = chunk_audio[0] if chunk_audio.ndim == 2 else chunk_audio
        chunk_dur = chunk_mono.size / float(chunk_sr)
        assert chunk_dur <= 24.0
        seen_chunks.append((chunk_dur, chunk_mono.copy()))
        # Emit a clean 24 kHz phase-coherent output scaled slightly (+0.85x) so boundary
        # conditioning is visibly reflected in chunk 2's leading overlap prefix.
        out_24k = resample_audio(chunk_mono[np.newaxis, :], chunk_sr, 24000)[0] * 0.85
        seed = (kwargs.get("seeds") or [42])[0]
        return [
            CandidateTake(
                index=0,
                seed=seed,
                instruction=instruction,
                gen_seconds_requested=gen_seconds,
                audio_24k=out_24k.astype(np.float32),
                sample_rate=24000,
                actual_seconds=out_24k.size / 24000.0,
            )
        ]

    monkeypatch.setattr("linepatch.auk_bridge.generate_candidates", fake_gen)
    takes, chains = generate_chained_candidates(
        src_audio,
        sr,
        "Remove only the room reverberation, preserve everything else, and output audio of the same length.",
        num_takes=1,
        seeds=[42],
        max_chunk_sec=20.0,
        overlap_sec=1.5,
    )

    assert len(seen_chunks) >= 2
    assert all(chunk_dur <= 20.0 + 1e-4 for chunk_dur, _ in seen_chunks)
    # Chunk 2's leading prefix was boundary-conditioned from chunk 1's 0.85x generated tail.
    chunk1_rms = float(np.sqrt(np.mean(seen_chunks[0][1][: int(0.8 * sr)] ** 2)))
    chunk2_prefix_rms = float(np.sqrt(np.mean(seen_chunks[1][1][: int(0.8 * sr)] ** 2)))
    assert abs((chunk2_prefix_rms / chunk1_rms) - 0.85) < 0.08

    assert len(takes) == 1
    assert abs(takes[0].actual_seconds - dur) < 0.15
    assert chains[0].all_seams_continuous is True
    assert len(chains[0].seams) == len(seen_chunks) - 1


def test_pipeline_and_cli_overlap_chained_edit_beyond_24s_preserves_untouched_audio(tmp_path: Path, monkeypatch):
    sr = 48000
    total_sec = 36.0
    n = int(sr * total_sec)
    t = np.arange(n, dtype=np.float64) / sr
    audio = np.stack(
        [0.14 * np.sin(2.0 * np.pi * 240.0 * t), 0.11 * np.sin(2.0 * np.pi * 320.0 * t)],
        axis=0,
    ).astype(np.float32)

    # 60 words spanning 1.0s .. 34.0s (a 33-second edit span, well past AuK's 24s cap).
    words = [
        WordToken(i, f"word{i}", 1.0 + i * 0.55, 1.0 + i * 0.55 + 0.35, 0.98)
        for i in range(60)
    ]
    pauses = [
        PauseSpan(w.end, words[i + 1].start, 0.20, w.end + 0.10)
        for i, w in enumerate(words[:-1])
    ]
    transcript = TranscriptResult(
        language="en",
        language_probability=0.99,
        text=" ".join(w.text for w in words),
        words=words,
        pauses=pauses,
        backend="mock-whisper+qwen3",
    )
    info = MediaInfo(
        path=str(tmp_path / "long.wav"),
        filename="long.wav",
        format="wav",
        sample_rate=sr,
        channels=2,
        num_samples=n,
        duration_sec=total_sec,
        has_video=False,
    )
    session = ProjectSession(
        project_id="long-test",
        media_info=info,
        original_audio=audio.copy(),
        working_audio=audio.copy(),
        sample_rate=sr,
        transcript=transcript,
        intensity=IntensityReport(-15.0, -20.0, 5.0, 0.2, False, None),
    )

    def fake_gen_chunk(chunk_audio, chunk_sr, instruction, gen_seconds, **kwargs):
        chunk_mono = chunk_audio[0] if chunk_audio.ndim == 2 else chunk_audio
        assert chunk_mono.size / float(chunk_sr) <= 24.0
        out_24k = resample_audio(chunk_mono[np.newaxis, :], chunk_sr, 24000)[0] * 0.92
        seed = (kwargs.get("seeds") or [42])[0]
        return [
            CandidateTake(0, seed, instruction, gen_seconds, out_24k.astype(np.float32), 24000, out_24k.size / 24000.0)
        ]

    def fake_verify_transcribe(audio_or_path, sr=None, **kwargs):
        return transcript

    monkeypatch.setattr("linepatch.auk_bridge.generate_candidates", fake_gen_chunk)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_verify_transcribe)

    # Content replacement on >24s still raises cleanly.
    with pytest.raises(ValueError, match="phrase splits"):
        execute_overlap_chained_edit(
            session,
            start_word_idx=0,
            end_word_idx=59,
            task="replace",
            new_text="something else",
        )

    rec = execute_overlap_chained_edit(
        session,
        start_word_idx=2,
        end_word_idx=57,
        task="dereverb",
        num_takes=1,
        seeds=[42],
        max_chunk_sec=20.0,
        overlap_sec=1.5,
    )
    assert rec.overlap_chain is not None
    assert rec.overlap_chain["active_take"]["num_chunks"] >= 2
    assert rec.overlap_chain["active_take"]["all_seams_continuous"] is True

    patched = rec.active_candidate.patched_audio
    assert patched.shape == audio.shape
    # Untouched head (first 0.5s) and tail (last 0.5s) stay bit-exact.
    assert np.array_equal(patched[:, : int(0.5 * sr)], audio[:, : int(0.5 * sr)])
    assert np.array_equal(patched[:, -int(0.5 * sr) :], audio[:, -int(0.5 * sr) :])

    # execute_batch_split_edit(..., use_overlap_chain=True) commits seamlessly too.
    batch_payload = execute_batch_split_edit(
        session,
        start_word_idx=2,
        end_word_idx=57,
        task="dereverb",
        use_overlap_chain=True,
        num_takes=1,
        seeds=[42],
    )
    assert batch_payload["overlap_chain"]["active_take"]["all_seams_continuous"] is True
    assert batch_payload["undo_depth"] == 1

    # End-to-end CLI smoke with --overlap-chain and --aligner qwen3.
    wav_in = tmp_path / "long_cli.wav"
    wav_out = tmp_path / "long_cli_out.wav"
    sf.write(str(wav_in), audio.T, sr, format="WAV", subtype="PCM_16")
    seen_aligners: list[str | None] = []

    def fake_pipeline_transcribe(audio_or_path, sr=None, **kwargs):
        seen_aligners.append(kwargs.get("aligner"))
        return transcript

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_pipeline_transcribe)
    rc = cli.main(
        [
            "patch",
            str(wav_in),
            "-o",
            str(wav_out),
            "--start-word",
            "2",
            "--end-word",
            "57",
            "--task",
            "dereverb",
            "--overlap-chain",
            "--overlap-sec",
            "1.5",
            "--aligner",
            "qwen3",
            "--takes",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    assert wav_out.is_file()
    assert seen_aligners == ["qwen3"]
