# LinePatch

Local spoken-word and sung-lyric audio surgery workbench for Windows 11 and NVIDIA RTX 4090 GPUs, powered by [Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK) and `Qwen/Qwen2.5-Omni-3B`.

![LinePatch Patched Workbench](https://raw.githubusercontent.com/Booyaka101/linepatch/v1.0.0/docs/workbench_patched.png)

## What It Solves

Fixing a mispronounced name, changing a date, or rewriting a sung lyric in a finished recording normally means re-recording or regenerating the whole file and throwing away the original stereo room tone and timing.

LinePatch aligns every word with `faster-whisper`, isolates a silence-padded window up to 24 seconds around your selection, runs `AuK-Flash` with `cpu_offload=True` (~16.8 GiB peak VRAM instead of ~25 GiB OOM on a 24 GB RTX 4090), ranks two candidate takes by round-trip transcription, matches LUFS loudness and 24 kHz to source spectral tilt, and crossfades only the edited span back into the untouched stereo or video-muxed file.

## Features

- **Word-aligned waveform editor:** Load `.wav`, `.mp3`, `.flac`, `.mp4`, or `.mkv` (up to 48 kHz stereo), or open a file directly with `linepatch ui input.wav`. Click any word or Shift-click a 1-10 word span, search transcripts cleanly, and follow the playhead while auditioning.
- **Pause-bounded `<=24s` slicer, batch splits & overlap-add chaining:** Automatically snaps context edges to inter-word silence valleys, suggests pause-bounded phrase splits for `>24s` spans, and supports both sequential batch patching (`--split-long`) and boundary-conditioned overlap-add chaining with cosine crossfades and loudness/phase continuity checks (`--overlap-chain`).
- **Pluggable forced alignment (`--aligner qwen3`):** Optional Apache-2.0 `Qwen/Qwen3-ForcedAligner-0.6B` adapter (`pip install "linepatch[qwen3]"`) sharpens word/syllable boundary snapping alongside `faster-whisper` and optional `whisperx`.
- **Full AuK surgery suite:** `Replace`, `Insert before/after`, `Remove`, `Rewrite sung lyrics` (Vocal Mode), `Pitch (+/-1..3 semitones)`, `Speed`, `Volume (dB)`, `Remove breaths/coughs`, `Add nonverbal` (`breath`/`cough`/`laugh`/`sigh`), `De-reverb`, `Denoise`, and `Enhance speech`.
- **Vocal Mode stem remixing:** Separates vocals and accompaniment cleanly with `audio-separator` (BS-RoFormer, falling back to projection-scaled AuK separation), edits only the vocal stem, and preserves the original mix outside the edit window.
- **Two-take round-trip verification & instant switching:** Generates two seeds, runs `faster-whisper` (or optional `whisperx`) on the output, ranks candidates by target-span WER, context preservation, and slot duration fit, and preloads takes for instant `1`/`2` A/B/C auditioning.
- **Bit-exact stereo preservation, WSOLA time-fit & HF air extension:** Upsamples from 24 kHz mono, applies linear-phase EQ tilt, 12-19.5 kHz studio air synthesis, and LUFS matching (preserving relative loudness for `Volume` edits), performs pitch- and formant-preserving stereo WSOLA timing adjustment plus a 35 ms equal-power raised-cosine crossfade, absorbs minor word deltas in adjacent pause silence, and leaves samples outside the edit window bit-exact.
- **DAW timeline zoom, spectrogram overlay, fine-trim & edit history:** Toggle `[Wave] [Mix] [Spec]` views (`0 Hz .. Nyquist` with `4 kHz` and `12 kHz air` grid lines), zoom up to `64x` (`Zoom Span`, wheel zoom, horizontal pan scrollbar, time ruler), drag green splice edge handles with live ms readout, re-splice on CPU (`Apply Trim` or `[`/`]`), inspect committed `Patch History` with Undo (`Ctrl+Z`), Redo (`Ctrl+Shift+Z`), Draft Discard, and export Markdown patch reports.
- **Portable project sessions & multi-edit batch scripts:** Save/reload bit-exact `.linepatch.zip` workspaces (audio buffers, transcript, undo history) in the UI or via `linepatch ui session.linepatch.zip`, and run ordered JSON edit lists headless with `linepatch batch input.wav -s edits.json -o out.wav --report report.md`.
- **Instant A/B & Splice Loop playback:** Synchronized WebAudio dual-buffer player with `Space`/`B` live track flipping, `K` play/pause, `L` tight `Splice (±1.5s)` loop or full slice loop.
- **Video-safe export:** Exports lossless `.wav`, `.flac`, `.mp3`, or re-muxes `.mp4`/`.mkv` video frames untouched via `ffmpeg -c:v copy`.
- **Issue #23 shouting detector:** Measures clip RMS, crest factor, and strained upper-mid energy, surfacing an advisory banner when intense yelling approaches upstream AuK intensity limits.

## Installation

### Prerequisites

- Windows 11 (or Linux) with Python 3.10+ (3.11 recommended)
- NVIDIA GPU with >= 17 GiB free VRAM (tested on RTX 4090 24 GB) and CUDA drivers
- `ffmpeg` and `ffprobe` on `PATH` (for example `winget install Gyan.FFmpeg`)

### Install

Install the CUDA PyTorch 2.7 ABI line first so `AuK` and `torchaudio` stay matched, then install `linepatch` and upstream `auk`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install linepatch
pip install --no-deps git+https://github.com/Tencent-Hunyuan/AuK.git
```

Optional extras:

```powershell
pip install "linepatch[vocals]"   # BS-RoFormer / MDX stem separation for Vocal Mode
pip install "linepatch[desktop]"  # Native pywebview desktop window
pip install "linepatch[qwen3]"    # Optional Apache-2.0 Qwen3-ForcedAligner-0.6B alignment
pip install "linepatch[whisperx]" # Optional WhisperX forced alignment
```

To install from source for local development (including building the bundled React UI):

```powershell
git clone https://github.com/Booyaka101/linepatch.git
cd linepatch
cd frontend ; npm install ; npm run build ; cd ..
pip install -e ".[dev]" --no-deps
```

### Download Weights

`AuK-Flash` (MIT) and the mandatory `Qwen/Qwen2.5-Omni-3B` condition encoder (Qwen Research License) download from HuggingFace Hub into `HF_HOME`:

```powershell
linepatch download --variant flash
# Optional higher-quality 32-step base model:
linepatch download --variant base --include-base
```

Check your environment anytime:

```powershell
linepatch doctor
```

## Usage

### Desktop / Browser Workbench

```powershell
linepatch
# Or preload a file / customize port / native window:
linepatch ui examples/content_demo.wav
linepatch ui --port 8450 --desktop
```

1. Click **Load Media** (or launch `linepatch ui <file>`) to open a local `.wav`, `.mp3`, `.flac`, `.mp4`, or `.mkv`.
2. Click a word or Shift-click a 1-10 word span in the transcript (use **Search transcript** or **Zoom Span** as needed).
3. Choose an operation (`Replace`, `Rewrite Lyrics`, `Pitch`, `De-reverb`, etc.) and click **Patch Selected Span (2 Takes)**.
4. Toggle `L` for **Splice (±1.5s)** loop playback, press `Space` / `B` to flip between **A · Original** and **B · Patched**, `1` / `2` to compare preloaded candidate takes, `[` / `]` to nudge trim handles (`Shift` for end), `Commit Patch` (`Ctrl+Z` / `Ctrl+Shift+Z` to undo/redo), and click **Export**.

### Headless CLI (`linepatch patch`)

Replace a spoken word in a local file (add `--json` for structured output):

```powershell
linepatch patch examples/content_demo.wav --span "victory" --replace "triumph" -o content_patched.wav
```

Observed output on an RTX 4090 (`40000 Hz`, 2ch stereo, `7.014s`):

```text
Patched 'victory' -> 'triumph'
Instruction: Replace 'victory' with 'triumph'.
Slice: [0.00s - 6.93s] (6.93s <= 24s)
Winner: Take #1 (seed=42, score=1.000, target_WER=0.00, LUFS=-35.0)
Saved: content_patched.wav
```

Vocal Mode lyric surgery on a singing recording, or take/offset overrides:

```powershell
linepatch patch examples/vocal_demo.wav --span "rearview" --task lyric_edit --replace "like you" -o vocal_patched.wav
linepatch patch examples/content_demo.wav --span "victory" --replace "triumph" --take 2 --seeds 42 119 --start-offset-ms -15 --fade-ms 50 -o fine.wav --json
```

Other CLI task & batch examples:

```powershell
linepatch patch input.wav --span "join us" --task pitch --pitch 2 -o higher.wav
linepatch patch input.wav --span "Tuesday" --task dereverb -o clean.wav
linepatch patch podcast.mp4 --span "Tuesday" --replace "Thursday" -o podcast_patched.mp4
linepatch batch input.wav -s edits.json -o batch_patched.wav --report report.md --project-out session.linepatch.zip
```

## Configuration

- `HF_HOME`: HuggingFace cache location for `tencent/AuK-Flash`, `tencent/AuK`, and `Qwen/Qwen2.5-Omni-3B` (defaults to `~/.cache/huggingface`, or `D:\hf-cache` if already set in your environment).
- `LINEPATCH_MODELS_DIR`: Optional directory overriding HuggingFace hub cache layout when storing snapshots in custom local folders.

## Limitations & Licensing

- **License boundary:** LinePatch source code and `Tencent-Hunyuan/AuK` / `AuK-Flash` weights are MIT licensed. However, `AuK` requires `Qwen/Qwen2.5-Omni-3B` as a frozen condition encoder, which is licensed under the **Qwen Research License** (non-commercial personal and research use only unless you hold a separate commercial license from Alibaba Cloud).
- **24-second slice cap:** Single edits operate within a `<=24s` silence-padded window. Longer selections show pause-bounded phrase splits (and acoustic/enhancement tasks can be batch-patched sequentially across all splits via `--split-long` or the UI batch button).
- **24 kHz model core:** AuK generates 24 kHz mono latents. LinePatch applies spectral tilt compensation, >12 kHz harmonic air extension, and LUFS matching when splicing back into 40/44.1/48 kHz recordings, though extreme acoustic differences can still be audible under critical studio monitoring.
- **Shouting / screaming vocals (AuK Issue #23):** Both `AuK` and `AuK-Flash` flatten extreme shouting intensity and pitch elevation. LinePatch flags high-crest strained clips with an advisory banner so you can verify A/B output.

## Development & Testing

Run the full test suite locally (requires CUDA + cached `AuK-Flash` and `Qwen2.5-Omni-3B` weights for the GPU smoke test):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -vv
```

Run the CPU-only unit, DSP, API, archive, spectrogram, and CLI checks without GPU weights:

```bash
pytest tests/ --ignore=tests/test_gpu_e2e.py -vv
```
