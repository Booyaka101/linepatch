# Changelog

## 1.0.0 - 2026-12-15

Initial release of LinePatch (`linepatch`).

- Media ingestion and export (`linepatch.media`) supporting `.wav`, `.mp3`, `.flac`, `.mp4`, and `.mkv` up to 48 kHz stereo, including lossless `-c:v copy` video remuxing.
- Word-level `faster-whisper` alignment (with optional `whisperx`), acoustic pause detection, and `<=24s` silence-padded context slicing (`linepatch.align`) with automatic phrase-split suggestions.
- Model cache manager and serialized GPU inference (`linepatch.models`) enforcing `cpu_offload=True`, `attn_backend="torch"`, explicit CUDA/VRAM guardrails, and BS-RoFormer / AuK vocal isolation.
- Exact `docs/COOKBOOK.md` ChatML instruction builder (`linepatch.auk_bridge`) covering content, lyric, pitch, speed, volume, nonverbal, dereverb, denoise, and speech enhancement edits.
- Two-take round-trip ASR verification, candidate ranking, and AuK Issue #23 shouting intensity detection (`linepatch.verify`).
- Surgical DSP splicer (`linepatch.splice`) with 24 kHz to source-rate polyphase resampling, linear-phase spectral tilt matching, LUFS/RMS loudness matching, fixed-duration pause absorption, 35 ms equal-power raised-cosine crossfade, and bit-exact untouched stereo preservation.
- FastAPI workbench server (`linepatch.server`), bundled React/Vite WebAudio A/B UI (`frontend/` -> `linepatch/static/`), and unified `linepatch` CLI (`ui`, `patch`, `download`, `doctor`).
