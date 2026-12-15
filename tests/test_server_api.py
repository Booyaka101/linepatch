"""FastAPI server integration tests covering load, slice preview, edit, audition, range audio, commit, export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from linepatch.align import PauseSpan, TranscriptResult, WordToken
from linepatch.auk_bridge import CandidateTake
from linepatch.server import create_app


def _write_test_wav(path: Path, sr: int = 48000, sec: float = 3.0) -> Path:
    n = int(sr * sec)
    t = np.arange(n) / sr
    audio = np.stack(
        [
            0.12 * np.sin(2 * np.pi * 220 * t),
            0.10 * np.sin(2 * np.pi * 330 * t),
        ],
        axis=0,
    ).astype(np.float32)
    sf.write(str(path), audio.T, sr, format="WAV", subtype="PCM_16")
    return path


def test_rest_api_full_lifecycle(tmp_path: Path, monkeypatch):
    wav_path = _write_test_wav(tmp_path / "sample.wav")

    fake_words = [
        WordToken(0, "Join", 0.1, 0.4, 0.99),
        WordToken(1, "us", 0.45, 0.7, 0.99),
        WordToken(2, "next", 0.75, 1.1, 0.98),
        WordToken(3, "Tuesday", 1.2, 1.75, 0.97),
        WordToken(4, "at", 1.85, 2.05, 0.99),
        WordToken(5, "noon.", 2.1, 2.6, 0.99),
    ]

    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        # Distinguish initial load from candidate verification by sample length/rate.
        if sr == 24000:
            words = [
                WordToken(0, "Join", 0.1, 0.4, 0.99),
                WordToken(1, "us", 0.45, 0.7, 0.99),
                WordToken(2, "next", 0.75, 1.1, 0.98),
                WordToken(3, "Thursday", 1.2, 1.75, 0.99),
                WordToken(4, "at", 1.85, 2.05, 0.99),
                WordToken(5, "noon.", 2.1, 2.6, 0.99),
            ]
            txt = "Join us next Thursday at noon."
        else:
            words = fake_words
            txt = "Join us next Tuesday at noon."
        return TranscriptResult(
            language="en",
            language_probability=0.99,
            text=txt,
            words=words,
            pauses=[PauseSpan(1.1, 1.2, 0.1, 1.15), PauseSpan(1.75, 1.85, 0.1, 1.8)],
            backend="mock-whisper",
        )

    def fake_generate_candidates(slice_audio, sr, instruction, gen_seconds, **kwargs):
        n24 = int(round(gen_seconds * 24000))
        t24 = np.arange(n24) / 24000.0
        return [
            CandidateTake(0, 42, instruction, gen_seconds, (0.12 * np.sin(2 * np.pi * 260 * t24)).astype(np.float32), 24000, gen_seconds),
            CandidateTake(1, 119, instruction, gen_seconds, (0.11 * np.sin(2 * np.pi * 280 * t24)).astype(np.float32), 24000, gen_seconds),
        ]

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_generate_candidates)

    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert "gpu" in r_health.json()

    r_bad = client.post("/api/load", json={"path": str(tmp_path / "missing.wav")})
    assert r_bad.status_code == 400
    assert r_bad.json()["code"] == "file_not_found"

    r_load = client.post("/api/load", json={"path": str(wav_path)})
    assert r_load.status_code == 200
    pid = r_load.json()["project_id"]
    assert len(r_load.json()["transcript"]["words"]) == 6

    r_prev = client.post(
        "/api/preview-slice",
        json={
            "project_id": pid,
            "start_word_idx": 3,
            "end_word_idx": 3,
            "task": "replace",
            "new_text": "Thursday",
        },
    )
    assert r_prev.status_code == 200
    assert r_prev.json()["instruction"] == "Replace 'Tuesday' with 'Thursday'."
    assert r_prev.json()["context"]["slice_duration"] <= 24.0

    r_edit = client.post(
        "/api/edit",
        json={
            "project_id": pid,
            "start_word_idx": 3,
            "end_word_idx": 3,
            "task": "replace",
            "new_text": "Thursday",
        },
    )
    assert r_edit.status_code == 200
    edit_data = r_edit.json()["edit"]
    assert len(edit_data["candidates"]) == 2
    assert edit_data["active_diff"]["after"].lower() == "thursday"

    r_aud = client.post("/api/audition", json={"project_id": pid, "candidate_index": 1})
    assert r_aud.status_code == 200
    assert r_aud.json()["edit"]["selected_candidate_index"] == 1

    # Instant CPU resplice with trim & crossfade adjustments
    r_resplice = client.post(
        "/api/resplice",
        json={
            "project_id": pid,
            "candidate_index": 1,
            "start_offset_ms": -15.0,
            "end_offset_ms": 20.0,
            "fade_ms": 50.0,
            "eq_strength": 0.9,
        },
    )
    assert r_resplice.status_code == 200
    respliced_m = r_resplice.json()["edit"]["candidates"][1]["splice_metrics"]
    assert respliced_m["fade_ms"] == 50.0
    assert respliced_m["start_offset_ms"] == -15.0
    assert respliced_m["end_offset_ms"] == 20.0

    # Range-request streaming verification
    r_rng = client.get(f"/api/audio/{pid}/patched", headers={"Range": "bytes=0-1023"})
    assert r_rng.status_code == 206
    assert len(r_rng.content) == 1024

    r_commit = client.post("/api/commit", json={"project_id": pid, "realign": False})
    assert r_commit.status_code == 200
    assert r_commit.json()["undo_depth"] == 1

    out_export = tmp_path / "exported.wav"
    r_exp = client.post("/api/export", json={"project_id": pid, "output_path": str(out_export), "format": "wav"})
    assert r_exp.status_code == 200
    assert out_export.is_file()
    assert sf.info(str(out_export)).samplerate == 48000

    r_undo = client.post(f"/api/undo/{pid}")
    assert r_undo.status_code == 200
    assert r_undo.json()["undo_depth"] == 0


def test_rest_api_anchors_redo_discard_transcript_sync_and_vocal_remix(tmp_path: Path, monkeypatch):
    wav_path = _write_test_wav(tmp_path / "sync_vocal.wav", sr=48000, sec=3.0)

    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        words = [
            WordToken(0, "Join", 0.1, 0.4, 0.99),
            WordToken(1, "us", 0.45, 0.7, 0.99),
            WordToken(2, "next", 0.75, 1.1, 0.98),
            WordToken(3, "Tuesday", 1.2, 1.75, 0.97),
            WordToken(4, "noon.", 2.1, 2.6, 0.99),
        ]
        txt = "Join us next Tuesday noon."
        if sr == 24000:
            words = list(words)
            words[3] = WordToken(3, "Thursday", 1.2, 1.75, 0.99)
            txt = "Join us next Thursday noon."
        return TranscriptResult(
            language="en",
            language_probability=0.99,
            text=txt,
            words=words,
            pauses=[PauseSpan(1.1, 1.2, 0.1, 1.15), PauseSpan(1.75, 2.1, 0.35, 1.92)],
            backend="mock-whisper",
        )

    def fake_gen(slice_audio, sr, instruction, gen_seconds, **kwargs):
        n24 = int(round(gen_seconds * 24000))
        t24 = np.arange(n24) / 24000.0
        return [
            CandidateTake(0, 42, instruction, gen_seconds, (0.08 * np.sin(2 * np.pi * 240 * t24)).astype(np.float32), 24000, gen_seconds),
            CandidateTake(1, 99, instruction, gen_seconds, (0.08 * np.sin(2 * np.pi * 260 * t24)).astype(np.float32), 24000, gen_seconds),
        ]

    def fake_sep(slice_audio, sr, **kwargs):
        # Cleanly split stereo channel 0 / residual so accompaniment stays intact around edit
        vox = slice_audio * 0.5
        inst = slice_audio - vox
        return vox, inst, "mock-roformer"

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_gen)
    monkeypatch.setattr("linepatch.pipeline.separate_vocals_and_accompaniment", fake_sep)

    app = create_app(initial_file=wav_path)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert Path(r_health.json()["initial_file"]) == wav_path.resolve()

    pid = client.post("/api/load", json={"path": str(wav_path)}).json()["project_id"]

    # insert_before without explicit anchor must use selected word ('Tuesday'), not suffix ('noon.')
    r_ins = client.post(
        "/api/preview-slice",
        json={"project_id": pid, "start_word_idx": 3, "end_word_idx": 3, "task": "insert_before", "new_text": "very"},
    )
    assert r_ins.status_code == 200
    assert r_ins.json()["instruction"] == "Add 'very' before 'Tuesday'."

    # remove at EOF with blank anchor must emit clean self-free prompt
    r_rm = client.post(
        "/api/preview-slice",
        json={"project_id": pid, "start_word_idx": 4, "end_word_idx": 4, "task": "remove"},
    )
    assert r_rm.status_code == 200
    assert r_rm.json()["instruction"] == "Remove 'noon'."

    # Run Vocal Mode edit, stream candidate-1, discard without touching undo stack, re-run, commit & test undo/redo
    r_edit = client.post(
        "/api/edit",
        json={"project_id": pid, "start_word_idx": 3, "end_word_idx": 3, "task": "lyric_edit", "new_text": "Thursday", "vocal_mode": True},
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["edit"]["separation_backend"] == "mock-roformer"

    r_cand1 = client.get(f"/api/audio/{pid}/candidate-1")
    assert r_cand1.status_code == 200 and r_cand1.content[:4] == b"RIFF"

    r_disc = client.post(f"/api/discard/{pid}")
    assert r_disc.status_code == 200
    assert r_disc.json()["has_pending_edit"] is False
    assert r_disc.json()["undo_depth"] == 0

    r_edit2 = client.post(
        "/api/edit",
        json={"project_id": pid, "start_word_idx": 3, "end_word_idx": 3, "task": "replace", "new_text": "Thursday"},
    )
    assert r_edit2.status_code == 200

    r_com = client.post("/api/commit", json={"project_id": pid, "realign": False})
    assert r_com.status_code == 200
    com_data = r_com.json()
    assert com_data["undo_depth"] == 1
    assert com_data["redo_depth"] == 0
    assert "Thursday" in com_data["transcript"]["text"]

    r_u = client.post(f"/api/undo/{pid}")
    assert r_u.status_code == 200
    assert r_u.json()["undo_depth"] == 0 and r_u.json()["redo_depth"] == 1
    assert "Tuesday" in r_u.json()["transcript"]["text"]

    r_r = client.post(f"/api/redo/{pid}")
    assert r_r.status_code == 200
    assert r_r.json()["undo_depth"] == 1 and r_r.json()["redo_depth"] == 0
    assert "Thursday" in r_r.json()["transcript"]["text"]


def test_rest_api_batch_split_over_24s(tmp_path: Path, monkeypatch):
    long_wav = _write_test_wav(tmp_path / "long_40s.wav", sr=16000, sec=40.0)
    words = [WordToken(i, f"word{i}", 0.2 + i * 0.6, 0.55 + i * 0.6, 0.98) for i in range(60)]
    pauses = [PauseSpan(w.end, words[i + 1].start, 0.25, w.end + 0.125) for i, w in enumerate(words[:-1])]

    def fake_transcribe(audio_or_path, sr=None, **kwargs):
        return TranscriptResult(
            language="en",
            language_probability=0.99,
            text=" ".join(w.text for w in words),
            words=words,
            pauses=pauses,
            backend="mock-whisper",
        )

    def fake_gen(slice_audio, sr, instruction, gen_seconds, **kwargs):
        n24 = int(round(gen_seconds * 24000))
        return [
            CandidateTake(0, 42, instruction, gen_seconds, np.zeros(n24, dtype=np.float32), 24000, gen_seconds),
        ]

    monkeypatch.setattr("linepatch.pipeline.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.verify.transcribe_audio", fake_transcribe)
    monkeypatch.setattr("linepatch.pipeline.generate_candidates", fake_gen)

    client = TestClient(create_app())
    r_load = client.post("/api/load", json={"path": str(long_wav)})
    assert r_load.status_code == 200
    pid = r_load.json()["project_id"]

    # Content replacement >24s should fail clearly rather than guessing per-chunk text.
    r_content = client.post(
        "/api/edit-split",
        json={"project_id": pid, "start_word_idx": 0, "end_word_idx": 59, "task": "replace", "new_text": "foo"},
    )
    assert r_content.status_code == 400

    # Transform task >24s splits at pauses and patches all chunks sequentially.
    r_batch = client.post(
        "/api/edit-split",
        json={"project_id": pid, "start_word_idx": 0, "end_word_idx": 59, "task": "dereverb"},
    )
    assert r_batch.status_code == 200
    payload = r_batch.json()
    assert len(payload["batch_splits"]) >= 2
    assert all(chunk["duration_sec"] <= 24.0 for chunk in payload["batch_splits"])
    assert payload["undo_depth"] == len(payload["batch_splits"])
