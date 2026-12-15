# Changelog

## 1.0.0 - 2026-12-15

Initial release of LinePatch (`linepatch`).

- Media ingestion and export (`linepatch.media`) supporting `.wav`, `.mp3`, `.flac`, `.mp4`, and `.mkv` up to 48 kHz stereo, including lossless `-c:v copy` video remuxing.
- Word-level `faster-whisper` alignment (with optional `whisperx`), acoustic pause detection, `<=24s` silence-padded context slicing (`linepatch.align`), and sequential `>24s` batch split surgery (`POST /api/edit-split`, `--split-long`).
- Model cache manager and serialized GPU inference (`linepatch.models`) enforcing `cpu_offload=True`, `attn_backend="torch"`, auto-detected `sequential_offload` for `AuK Base`, explicit CUDA/VRAM guardrails, and BS-RoFormer / AuK vocal isolation.
- Exact `docs/COOKBOOK.md` ChatML instruction builder (`linepatch.auk_bridge`) covering content, lyric, pitch, speed, volume, remove/add nonverbal, dereverb, denoise, and speech enhancement edits.
- Alignment & Verification engine (`linepatch.align`, `linepatch.verify`): `faster-whisper` (plus optional `whisperx`), CUDA Whisper cache cleanup before AuK GPU load (`release_whisper_cuda_models`), bounded anchor fallback & start/end-of-clip deletion verification, drift-bounded non-content localization, slot duration-fit candidate scoring, and Issue #23 shouting intensity detection (`linepatch.verify`).
- Surgical DSP splicer (`linepatch.splice`): 24 kHz to source-rate polyphase resampling, linear-phase spectral tilt matching, 12-19.5 kHz studio air synthesis, LUFS/RMS matching (preserving relative loudness on `volume` edits and quiet room tone on fixed-duration `remove` edits), fixed-duration pause absorption, stereo-coherent WSOLA pitch-preserving time-fit, 35 ms equal-power raised-cosine crossfade, instant CPU fine-trim re-splicing (`POST /api/resplice`), and bit-exact untouched stereo preservation.
- FastAPI workbench server & CLI (`linepatch.pipeline`, `linepatch.server`, `linepatch.cli`): shared implicit anchor resolver, chained-edit transcript sync on commit, redo & draft discard (`POST /api/redo`, `POST /api/discard`), LRU-cached WAV range streaming, `linepatch ui [FILE]` preload, and `--take`, `--seeds`, `--language`, `--eq-strength`, `--start-offset-ms`/`--end-offset-ms`, `--whisper-device` CLI options.
- Bundled React/Vite DAW frontend (`frontend/` -> `linepatch/static/`): up to `64x` zoom & pan scrollbar, time ruler, live handle-drag readout, tight `Splice (±1.5s)` loop, preloaded instant candidate switching (`1`/`2`), keyboard trim nudging (`[`/`]`), transcript search, follow-playhead scroll, patch history panel, and light/dark theme contrast support.
