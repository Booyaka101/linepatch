"""Real GPU end-to-end smoke test (runs when CUDA + cached AuK-Flash + Qwen2.5-Omni-3B exist)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from linepatch.align import transcribe_audio
from linepatch.models import inspect_cached_models, inspect_gpu
from linepatch.pipeline import execute_edit, export_session_audio, load_project, resolve_span_indices


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _gpu_ready() -> bool:
    gpu = inspect_gpu()
    models = inspect_cached_models()
    return bool(
        gpu.get("cuda_available")
        and float(gpu.get("free_vram_gb", 0.0)) >= 16.5
        and models.get("ready_for_flash")
    )


@pytest.mark.skipif(not _gpu_ready(), reason="Requires CUDA >=16.5 GiB free VRAM and cached AuK-Flash + Qwen3B weights.")
def test_real_gpu_speech_patch_and_roundtrip_asr(tmp_path: Path):
    demo_wav = EXAMPLES_DIR / "content_demo.wav"
    assert demo_wav.is_file()

    torch.cuda.reset_peak_memory_stats()
    session = load_project(demo_wav, whisper_model="small", whisper_device="cpu")
    s_idx, e_idx = resolve_span_indices(session, phrase="victory")

    record = execute_edit(
        session,
        start_word_idx=s_idx,
        end_word_idx=e_idx,
        task="replace",
        new_text="triumph",
        model_variant="flash",
        num_takes=3,
        preserve_duration=True,
        whisper_model="small",
        whisper_device="cpu",
    )

    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    assert peak_gib < 23.0, f"Peak VRAM {peak_gib:.2f} GiB too high for 24 GB 4090"

    best = record.active_candidate
    assert len(record.candidates) == 3
    assert best.patched_audio.shape == session.original_audio.shape
    assert np.array_equal(
        best.patched_audio[:, : best.metrics.fade_in_start_sample],
        session.original_audio[:, : best.metrics.fade_in_start_sample],
    )
    assert np.array_equal(
        best.patched_audio[:, best.metrics.fade_out_end_sample :],
        session.original_audio[:, best.metrics.fade_out_end_sample :],
    )

    out_wav = export_session_audio(session, tmp_path / "content_patched.wav")
    out_info = sf.info(str(out_wav))
    assert out_info.samplerate == session.media_info.sample_rate
    assert out_info.channels == session.media_info.channels
    assert out_info.frames == session.original_audio.shape[1]

    # Re-transcribe exported file end-to-end and verify replacement word is recognized.
    recheck = transcribe_audio(out_wav, model_size="small", device="cpu")
    assert "triumph" in recheck.text.lower(), f"Expected 'triumph' in round-trip ASR: {recheck.text!r}"
