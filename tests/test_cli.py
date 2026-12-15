"""CLI argument parsing and end-to-end headless dispatch tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from linepatch import align, cli
from linepatch.align import PauseSpan, TranscriptResult, WordToken
from linepatch.auk_bridge import CandidateTake


def test_cli_ui_preload_and_patch_take_override(tmp_path: Path, monkeypatch):
    wav_in = tmp_path / "clip.wav"
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    sf.write(str(wav_in), (0.12 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)

    captured_ui = {}

    def fake_serve_workbench(**kwargs):
        captured_ui.update(kwargs)

    monkeypatch.setattr("linepatch.server.serve_workbench", fake_serve_workbench)
    rc_ui = cli.main(["ui", str(wav_in), "--no-browser", "--port", "8499"])
    assert rc_ui == 0
    assert Path(captured_ui["initial_file"]) == wav_in.resolve()
    assert captured_ui["open_browser"] is False
    assert captured_ui["port"] == 8499

    words = [
        WordToken(0, "hello", 0.2, 0.5, 0.99),
        WordToken(1, "Tuesday", 0.6, 1.1, 0.99),
        WordToken(2, "friend", 1.2, 1.6, 0.99),
    ]

    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        out_words = list(words)
        if sr == 24000:
            out_words[1] = WordToken(1, "Thursday", 0.6, 1.1, 0.99)
        return TranscriptResult(
            language="en",
            language_probability=0.99,
            text=" ".join(w.text for w in out_words),
            words=out_words,
            pauses=[PauseSpan(0.5, 0.6, 0.1, 0.55), PauseSpan(1.1, 1.2, 0.1, 1.15)],
            backend="mock-whisper",
        )

    seen_seeds = []

    def fake_gen(slice_audio, sr, instruction, gen_seconds, **kwargs):
        seeds = kwargs.get("seeds") or [42, 119]
        seen_seeds.extend(seeds)
        n24 = int(round(gen_seconds * 24000))
        t24 = np.arange(n24, dtype=np.float32) / 24000.0
        return [
            CandidateTake(i, int(sd), instruction, gen_seconds, (0.1 * np.sin(2 * np.pi * (220 + i * 30) * t24)).astype(np.float32), 24000, gen_seconds)
            for i, sd in enumerate(seeds)
        ]

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_gen)

    out_wav = tmp_path / "out.wav"
    rc_patch = cli.main(
        [
            "patch",
            str(wav_in),
            "-o",
            str(out_wav),
            "--span",
            "Tuesday",
            "--replace",
            "Thursday",
            "--seeds",
            "11",
            "22",
            "--take",
            "2",
            "--start-offset-ms",
            "-10",
            "--end-offset-ms",
            "10",
            "--eq-strength",
            "0.8",
            "--json",
        ]
    )
    assert rc_patch == 0
    assert out_wav.is_file()
    assert seen_seeds == [11, 22]

    # Verify Whisper CUDA eviction helper leaves CPU cache untouched and clears CUDA keys
    align._MODEL_CACHE[("small", "cpu", "int8")] = object()
    align._MODEL_CACHE[("small", "cuda", "float16")] = object()
    try:
        released = align.release_whisper_cuda_models()
        assert released >= 1
        assert ("small", "cpu", "int8") in align._MODEL_CACHE
        assert ("small", "cuda", "float16") not in align._MODEL_CACHE
    finally:
        align._MODEL_CACHE.pop(("small", "cpu", "int8"), None)
        align._MODEL_CACHE.pop(("small", "cuda", "float16"), None)
