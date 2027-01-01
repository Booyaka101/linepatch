"""Tests for project archives (.linepatch.zip), spectrogram extraction, report export, and batch scripts."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from linepatch import cli
from linepatch.align import PauseSpan, TranscriptResult, WordToken
from linepatch.auk_bridge import CandidateTake
from linepatch.exceptions import LinePatchError
from linepatch.media import compute_spectrogram_data, resample_audio
from linepatch.pipeline import commit_pending_edit, execute_edit, load_project
from linepatch.project_io import (
    build_patch_report_markdown,
    execute_batch_script,
    load_project_archive,
    save_project_archive,
)
from linepatch.server import create_app


def _write_stereo_wav(path: Path, sr: int = 48000, sec: float = 2.5) -> Path:
    n = int(round(sr * sec))
    t = np.arange(n, dtype=np.float32) / sr
    audio = np.stack(
        [
            0.14 * np.sin(2.0 * np.pi * 240.0 * t),
            0.11 * np.sin(2.0 * np.pi * 14000.0 * t),
        ],
        axis=0,
    ).astype(np.float32)
    sf.write(str(path), audio.T, sr, format="WAV", subtype="PCM_16")
    return path


def _mock_pipeline(monkeypatch):
    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        words = [
            WordToken(0, "join", 0.1, 0.35, 0.99),
            WordToken(1, "us", 0.4, 0.65, 0.99),
            WordToken(2, "Tuesday", 0.75, 1.25, 0.98),
            WordToken(3, "noon", 1.35, 1.85, 0.99),
        ]
        if sr == 24000:
            words = list(words)
            words[2] = WordToken(2, "Thursday", 0.75, 1.25, 0.99)
        return TranscriptResult(
            language="en",
            language_probability=0.99,
            text=" ".join(w.text for w in words),
            words=words,
            pauses=[PauseSpan(0.65, 0.75, 0.1, 0.7), PauseSpan(1.25, 1.35, 0.1, 1.3)],
            backend="mock-whisper",
        )

    def fake_gen(slice_audio, sr, instruction, gen_seconds, **kwargs):
        seeds = kwargs.get("seeds") or [42, 119]
        n24 = int(round(gen_seconds * 24000))
        t24 = np.arange(n24, dtype=np.float32) / 24000.0
        return [
            CandidateTake(
                i,
                int(sd),
                instruction,
                gen_seconds,
                (0.1 * np.sin(2.0 * np.pi * (300.0 + i * 25.0) * t24)).astype(np.float32),
                24000,
                gen_seconds,
            )
            for i, sd in enumerate(seeds)
        ]

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_gen)


def test_spectrogram_frequency_resolution_and_edge_lengths():
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # Low tone (500 Hz) in first half, high air tone (18000 Hz) in second half
    sig = np.concatenate(
        [
            0.3 * np.sin(2.0 * np.pi * 500.0 * t[: sr // 2]),
            0.3 * np.sin(2.0 * np.pi * 18000.0 * t[: sr // 2]),
        ]
    )[np.newaxis, :]
    spec = compute_spectrogram_data(sig, sr, max_cols=128, n_bins=48)
    assert spec["nyquist_hz"] == 24000.0
    assert spec["cols"] > 10 and spec["bins"] == 48
    buf = np.frombuffer(base64.b64decode(spec["data_b64"]), dtype=np.uint8).reshape(spec["cols"], spec["bins"])
    first_q = buf[: spec["cols"] // 4]
    last_q = buf[-spec["cols"] // 4 :]
    assert int(np.argmax(first_q.mean(axis=0))) < 5
    assert int(np.argmax(last_q.mean(axis=0))) > 30

    # Short / empty edge cases must not warn or crash
    empty_spec = compute_spectrogram_data(np.zeros((1, 0), dtype=np.float32), sr)
    assert empty_spec["cols"] == 0 and empty_spec["data_b64"] == ""
    tiny_spec = compute_spectrogram_data(np.zeros((1, 10), dtype=np.float32), sr)
    assert tiny_spec["cols"] >= 1


def test_project_archive_roundtrip_api_and_report(tmp_path: Path, monkeypatch):
    _mock_pipeline(monkeypatch)
    wav_path = _write_stereo_wav(tmp_path / "demo.wav")
    sess = load_project(wav_path)
    execute_edit(sess, start_word_idx=2, end_word_idx=2, task="replace", new_text="Thursday")
    commit_pending_edit(sess, realign=False)

    arch_path = tmp_path / "saved.linepatch.zip"
    saved = save_project_archive(sess, arch_path)
    assert Path(saved).is_file()

    restored = load_project_archive(saved)
    assert restored.media_info.filename == "demo.wav"
    assert np.array_equal(restored.original_audio, sess.original_audio)
    assert np.array_equal(restored.working_audio, sess.working_audio)
    assert len(restored.undo_stack) == 1
    assert np.array_equal(restored.undo_stack[0][0], sess.undo_stack[0][0])
    assert len(restored.history) == 1
    assert restored.history[0]["after"].lower() == "thursday"

    report_md = build_patch_report_markdown(restored)
    assert "# LinePatch Surgery Report" in report_md
    assert "Thursday" in report_md

    with pytest.raises(LinePatchError):
        load_project_archive(b"not-a-zip")

    # REST API routes for spectrogram, save, open, upload-open, and report
    client = TestClient(create_app())
    pid = client.post("/api/load", json={"path": str(wav_path)}).json()["project_id"]

    r_spec = client.get(f"/api/spectrogram/{pid}/original?max_cols=160&n_bins=48")
    assert r_spec.status_code == 200
    assert r_spec.json()["bins"] == 48

    r_save = client.post("/api/project/save", json={"project_id": pid})
    assert r_save.status_code == 200
    assert r_save.headers["content-type"].startswith("application/zip")

    r_open_path = client.post("/api/project/open", json={"path": str(arch_path)})
    assert r_open_path.status_code == 200
    opened_pid = r_open_path.json()["project_id"]
    assert r_open_path.json()["undo_depth"] == 1

    r_open_up = client.post(
        "/api/project/open-upload",
        files={"file": ("saved.linepatch.zip", r_save.content, "application/zip")},
    )
    assert r_open_up.status_code == 200
    assert r_open_up.json()["media_info"]["filename"] == "demo.wav"

    r_rep = client.get(f"/api/project/{opened_pid}/report")
    assert r_rep.status_code == 200
    assert "Replace 'Tuesday' with 'Thursday'." in r_rep.json()["markdown"]


def test_cli_batch_script_and_ui_archive_preload(tmp_path: Path, monkeypatch, capsys):
    _mock_pipeline(monkeypatch)
    wav_in = _write_stereo_wav(tmp_path / "batch_in.wav")
    script_path = tmp_path / "edits.json"
    script_path.write_text(
        json.dumps(
            [
                {"span": "Tuesday", "task": "replace", "new_text": "Thursday", "take": 1},
                {"span": "noon", "task": "pitch", "pitch_semitones": 2, "start_offset_ms": -5.0},
            ]
        ),
        encoding="utf-8",
    )

    out_wav = tmp_path / "batch_out.wav"
    report_md = tmp_path / "batch_report.md"
    proj_zip = tmp_path / "batch_session.linepatch.zip"

    rc = cli.main(
        [
            "batch",
            str(wav_in),
            "-s",
            str(script_path),
            "-o",
            str(out_wav),
            "--report",
            str(report_md),
            "--project-out",
            str(proj_zip),
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert len(captured["edits_applied"]) == 2
    assert out_wav.is_file() and report_md.is_file() and proj_zip.is_file()

    # Re-opening saved .linepatch.zip in linepatch ui validates without rejecting .zip
    ui_args = {}
    monkeypatch.setattr("linepatch.server.serve_workbench", lambda **kw: ui_args.update(kw))
    assert cli.main(["ui", str(proj_zip), "--no-browser"]) == 0
    assert Path(ui_args["initial_file"]) == proj_zip.resolve()


def test_cli_batch_aligner_forwarding_and_overlap_chain(tmp_path: Path, monkeypatch, capsys):
    wav_in = _write_stereo_wav(tmp_path / "batch_long.wav", sr=16000, sec=36.0)
    words = [WordToken(i, f"word{i}", 0.5 + i * 0.55, 0.85 + i * 0.55, 0.98) for i in range(60)]
    pauses = [PauseSpan(w.end, words[i + 1].start, 0.2, w.end + 0.1) for i, w in enumerate(words[:-1])]
    transcript = TranscriptResult(
        language="en",
        language_probability=0.99,
        text=" ".join(w.text for w in words),
        words=words,
        pauses=pauses,
        backend="mock-whisper+qwen3",
    )
    seen_aligners: list[str | None] = []

    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        seen_aligners.append(kwargs.get("aligner"))
        return transcript

    def fake_gen_chunk(chunk_audio, chunk_sr, instruction, gen_seconds, **kwargs):
        chunk_mono = chunk_audio[0] if chunk_audio.ndim == 2 else chunk_audio
        assert chunk_mono.size / float(chunk_sr) <= 24.0
        out_24k = resample_audio(chunk_mono[np.newaxis, :], chunk_sr, 24000)[0] * 0.95
        seed = (kwargs.get("seeds") or [42])[0]
        return [
            CandidateTake(0, int(seed), instruction, gen_seconds, out_24k.astype(np.float32), 24000, out_24k.size / 24000.0)
        ]

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_gen_chunk)
    monkeypatch.setattr("linepatch.auk_bridge.generate_candidates", fake_gen_chunk)

    script_path = tmp_path / "chain_edits.json"
    script_path.write_text(
        json.dumps(
            [
                {
                    "start_word": 1,
                    "end_word": 58,
                    "task": "dereverb",
                    "overlap_chain": True,
                    "overlap_sec": 1.5,
                    "num_takes": 1,
                    "seeds": [42],
                    "realign": True,
                },
                {
                    "start_word": 2,
                    "end_word": 3,
                    "task": "pitch",
                    "pitch_semitones": 2,
                    "aligner": "whisperx",
                    "num_takes": 1,
                    "seeds": [42],
                },
            ]
        ),
        encoding="utf-8",
    )

    report_path = tmp_path / "chain_report.md"
    rc = cli.main(
        [
            "batch",
            str(wav_in),
            "-s",
            str(script_path),
            "--aligner",
            "qwen3",
            "--report",
            str(report_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["edits_applied"]) == 2
    chain_entry = payload["edits_applied"][0]["overlap_chain"]
    assert chain_entry["overlap_sec"] == 1.5
    assert chain_entry["active_take"]["num_chunks"] >= 2
    assert chain_entry["active_take"]["all_seams_continuous"] is True

    report_text = report_path.read_text(encoding="utf-8")
    assert "overlap-chained" in report_text
    assert "all seams continuous" in report_text

    # load (qwen3), step 1 verify (qwen3), step 1 realign (qwen3), step 2 verify (whisperx)
    assert seen_aligners == ["qwen3", "qwen3", "qwen3", "whisperx"]

    sess = load_project(wav_in, aligner="qwen3")
    with pytest.raises(ValueError, match="split_long"):
        execute_batch_script(
            sess,
            [{"start_word": 1, "end_word": 58, "task": "dereverb", "split_long": True, "overlap_chain": True}],
        )
    with pytest.raises(ValueError, match="unknown aligner"):
        execute_batch_script(
            sess,
            [{"start_word": 0, "end_word": 1, "task": "dereverb"}],
            default_aligner="bogus",
        )
    with pytest.raises(ValueError, match="unknown aligner"):
        execute_batch_script(
            sess,
            [{"start_word": 0, "end_word": 1, "task": "dereverb", "aligner": "bogus"}],
        )
