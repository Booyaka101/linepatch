<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg">
  <img alt="LinePatch: Local spoken-word and sung-lyric audio surgery workbench powered by AuK." src=".github/assets/banner-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#quick-start">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg">
      <img alt="Quick Start" src=".github/assets/btn-1-dark.svg" height="34">
    </picture>
  </a>&nbsp;&nbsp;
  <a href="https://github.com/Booyaka101/linepatch/releases/tag/v1.3.0">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg">
      <img alt="Release v1.3.0" src=".github/assets/btn-2-dark.svg" height="34">
    </picture>
  </a>&nbsp;&nbsp;
  <a href="#pipeline">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg">
      <img alt="Architecture" src=".github/assets/btn-3-dark.svg" height="34">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/linepatch/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/linepatch?style=flat-square&label=pypi&labelColor=181816&color=c24d2c"></a>
  <a href="https://github.com/Booyaka101/linepatch/releases/latest"><img alt="GitHub Release" src="https://img.shields.io/github/v/release/Booyaka101/linepatch?style=flat-square&label=release&labelColor=181816&color=c24d2c"></a>
  <a href="https://github.com/Booyaka101/linepatch/actions/workflows/ci.yml"><img alt="CI Status" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/linepatch/ci.yml?branch=main&style=flat-square&label=ci&labelColor=181816&color=1f6f4a"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-5c5a54?style=flat-square&labelColor=181816">
  <a href="LICENSE"><img alt="MIT code license" src="https://img.shields.io/badge/license-MIT%20code-5c5a54?style=flat-square&labelColor=181816"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#shortcuts">Shortcuts</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>&nbsp;&middot;&nbsp;<a href="CHANGELOG.md">Changelog</a>
</p>

Fixing a mispronounced name, changing a date, or rewriting a sung lyric in a finished recording normally means re-recording or regenerating the whole file and losing original stereo room tone and timing. **LinePatch** aligns every word locally, isolates a silence-padded window up to 24 seconds, runs [Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK) (`Qwen/Qwen2.5-Omni-3B` condition encoder) with `cpu_offload=True`, ranks two candidate takes by round-trip transcription, matches spectral tilt and loudness, and crossfades only the edited span back into the untouched stereo or video-muxed file.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/workbench_loaded.png" alt="LinePatch workbench loaded with word-aligned waveform and transcript" width="100%">
      <br><sub><b>Loaded:</b> word-aligned waveform &amp; interactive transcript</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/workbench_patched.png" alt="LinePatch workbench showing patched spectrogram mix view and ranked candidates" width="100%">
      <br><sub><b>Patched:</b> zoomed spectrogram mix, splice handles &amp; ranked takes</sub>
    </td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg">
    <img alt="LinePatch terminal replay patching victory to triumph" src=".github/assets/demo-dark.svg" width="100%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Quick Start

Requires Windows 11 (or Linux), Python 3.10+ (3.11 recommended), an NVIDIA GPU with >= 17 GiB free VRAM (tested on RTX 4090 24 GB) with CUDA drivers, and `ffmpeg` / `ffprobe` on `PATH` (for example `winget install Gyan.FFmpeg`).

Install the CUDA PyTorch 2.7 ABI line first so `AuK` and `torchaudio` stay matched, then install `linepatch` and upstream `auk`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install linepatch
pip install --no-deps git+https://github.com/Tencent-Hunyuan/AuK.git
```

Download `AuK-Flash` (MIT) and the mandatory `Qwen/Qwen2.5-Omni-3B` condition encoder (Qwen Research License) into `HF_HOME`, and verify your setup:

```powershell
linepatch download --variant flash
# Optional higher-quality 32-step base model:
linepatch download --variant base --include-base

linepatch doctor
```

Launch the desktop or browser workbench:

```powershell
linepatch
# Or preload a file, customize port, or open a native pywebview window:
linepatch ui examples/content_demo.wav
linepatch ui --port 8450 --desktop
```

1. Click **Load Media** (or launch `linepatch ui <file>`) to open a local `.wav`, `.mp3`, `.flac`, `.mp4`, or `.mkv`.
2. Click a word or Shift-click a 1-10 word span in the transcript (use **Search transcript** or **Zoom Span** as needed).
3. Choose an operation (`Replace`, `Rewrite Lyrics`, `Pitch`, `De-reverb`, etc.) and click **Patch Selected Span (2 Takes)**.
4. Toggle `L` for **Splice (±1.5s)** loop playback, press `Space` / `B` to flip between **A · Original** and **B · Patched**, `1` / `2` to compare takes, `[` / `]` to nudge trim handles (`Shift` for end), **Commit Patch**, and click **Export**.

Optional extras:

```powershell
pip install "linepatch[vocals]"   # BS-RoFormer / MDX stem separation for Vocal Mode
pip install "linepatch[desktop]"  # Native pywebview desktop window
pip install "linepatch[qwen3]"    # Optional Apache-2.0 Qwen3-ForcedAligner-0.6B alignment
pip install "linepatch[whisperx]" # Optional WhisperX forced alignment
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg">
    <img alt="LinePatch 5-stage audio surgery pipeline" src=".github/assets/pipeline-dark.svg" width="100%">
  </picture>
</p>

1. **Align:** Transcribes and aligns word timestamps with `faster-whisper` (plus optional `whisperx` or Apache-2.0 `Qwen/Qwen3-ForcedAligner-0.6B` via `--aligner qwen3`).
2. **Isolate:** Snaps context edges to inter-word silence valleys (`<=24s`), supports pause-bounded batch splits (`--split-long`) and boundary-conditioned overlap-add chaining (`--overlap-chain`), and isolates vocals with BS-RoFormer in Vocal Mode.
3. **AuK Surgery:** Runs `AuK-Flash` with `cpu_offload=True` (~16.8 GiB peak VRAM instead of ~25 GiB OOM on a 24 GB RTX 4090) across two candidate seeds.
4. **Verify:** Re-transcribes candidates with `faster-whisper` (or `whisperx`), ranks them by target-span WER, context preservation, and slot duration fit, and flags strained shouting (AuK Issue #23).
5. **Splice:** Upsamples 24 kHz mono to source rate, matches linear-phase EQ tilt, synthesizes 12-19.5 kHz air, matches LUFS, performs stereo WSOLA time-fit, applies a 35 ms equal-power raised-cosine crossfade, and keeps untouched stereo samples bit-exact.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Shortcuts

Keyboard controls in the synchronized WebAudio dual-buffer workbench:

| Key | Action |
| :--- | :--- |
| <kbd>Space</kbd> / <kbd>B</kbd> | Live A/B flip between **A · Original** and **B · Patched** |
| <kbd>K</kbd> | Play / Pause |
| <kbd>L</kbd> | Toggle **Splice (±1.5s)** or full slice loop |
| <kbd>1</kbd> / <kbd>2</kbd> | Switch between preloaded candidate takes |
| <kbd>[</kbd> / <kbd>]</kbd> | Nudge start trim handle (`Shift` + `[`/`]` for end handle) |
| <kbd>Ctrl+Z</kbd> | Undo committed patch |
| <kbd>Ctrl+Shift+Z</kbd> | Redo patch |

Supported surgery tasks (`--task`): `replace`, `insert_before`, `insert_after`, `remove`, `lyric_edit`, `pitch` (+/-1..3 semitones), `speed`, `volume` (dB), `remove_nonverbal`, `add_nonverbal` (`breath`/`cough`/`laugh`/`sigh`), `dereverb`, `denoise`, and `enhance`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Telemetry

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg">
    <img alt="LinePatch RTX 4090 measured VRAM and demo telemetry" src=".github/assets/metrics-dark.svg" width="100%">
  </picture>
</p>

Observed output on an RTX 4090 (`40000 Hz`, 2ch stereo, `7.014s`) running `linepatch patch examples/content_demo.wav --span "victory" --replace "triumph" -o content_patched.wav`:

```text
Patched 'victory' -> 'triumph'
Instruction: Replace 'victory' with 'triumph'.
Slice: [0.00s - 6.93s] (6.93s <= 24s)
Winner: Take #1 (seed=42, score=1.000, target_WER=0.00, LUFS=-35.0)
Saved: content_patched.wav
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Reference

> **Licensing note:** LinePatch source code and `Tencent-Hunyuan/AuK` / `AuK-Flash` weights are MIT licensed. However, `AuK` requires `Qwen/Qwen2.5-Omni-3B` as a frozen condition encoder under the **Qwen Research License** (non-commercial personal and research use only unless separately licensed by Alibaba Cloud).

<details>
<summary><strong>Full Feature List</strong></summary>

- **Word-aligned waveform editor:** Load `.wav`, `.mp3`, `.flac`, `.mp4`, or `.mkv` (up to 48 kHz stereo), or open a file directly with `linepatch ui input.wav`. Click any word or Shift-click a 1-10 word span, search transcripts cleanly, and follow the playhead while auditioning.
- **Pause-bounded `<=24s` slicer, batch splits & overlap-add chaining:** Automatically snaps context edges to inter-word silence valleys, suggests pause-bounded phrase splits for `>24s` spans, and supports both sequential batch patching (`--split-long`, UI `Batch Split (>24s)`) and boundary-conditioned overlap-add chaining with cosine crossfades and loudness/phase continuity checks (`--overlap-chain`, `POST /api/edit-overlap-chain`, UI `Overlap-Chain (>24s)` with configurable overlap seconds).
- **Pluggable forced alignment (`--aligner qwen3`):** Optional Apache-2.0 `Qwen/Qwen3-ForcedAligner-0.6B` adapter (`pip install "linepatch[qwen3]"`) sharpens word/syllable boundary snapping alongside `faster-whisper` and optional `whisperx`. Selectable from the CLI (`patch` and `batch`), FastAPI (`/api/health` reports installed status), and the workbench UI (`None`, `Qwen3 (Apache-2.0)`, `WhisperX`).
- **Full AuK surgery suite:** `Replace`, `Insert before/after`, `Remove`, `Rewrite sung lyrics` (Vocal Mode), `Pitch (+/-1..3 semitones)`, `Speed`, `Volume (dB)`, `Remove breaths/coughs`, `Add nonverbal` (`breath`/`cough`/`laugh`/`sigh`), `De-reverb`, `Denoise`, and `Enhance speech`.
- **Vocal Mode stem remixing:** Separates vocals and accompaniment cleanly with `audio-separator` (BS-RoFormer, falling back to projection-scaled AuK separation), edits only the vocal stem, and preserves the original mix outside the edit window.
- **Two-take round-trip verification & instant switching:** Generates two seeds, runs `faster-whisper` (or optional `whisperx`) on the output, ranks candidates by target-span WER, context preservation, and slot duration fit, and preloads takes for instant `1`/`2` A/B/C auditioning.
- **Bit-exact stereo preservation, WSOLA time-fit & HF air extension:** Upsamples from 24 kHz mono, applies linear-phase EQ tilt, 12-19.5 kHz studio air synthesis, and LUFS matching (preserving relative loudness for `Volume` edits), performs pitch- and formant-preserving stereo WSOLA timing adjustment plus a 35 ms equal-power raised-cosine crossfade, absorbs minor word deltas in adjacent pause silence, and leaves samples outside the edit window bit-exact.
- **DAW timeline zoom, spectrogram overlay, fine-trim & edit history:** Toggle `[Wave] [Mix] [Spec]` views (`0 Hz .. Nyquist` with `4 kHz` and `12 kHz air` grid lines), zoom up to `64x` (`Zoom Span`, wheel zoom, horizontal pan scrollbar, time ruler), drag green splice edge handles with live ms readout, re-splice on CPU (`Apply Trim` or `[`/`]`), inspect committed `Patch History` with Undo (`Ctrl+Z`), Redo (`Ctrl+Shift+Z`), Draft Discard, and export Markdown patch reports.
- **Portable project sessions & multi-edit batch scripts:** Save/reload bit-exact `.linepatch.zip` workspaces (audio buffers, transcript, undo history) in the UI or via `linepatch ui session.linepatch.zip`, and run ordered JSON edit lists headless with `linepatch batch input.wav -s edits.json -o out.wav --aligner qwen3 --report report.md`. Batch edit specs support per-step `aligner`, `overlap_chain`, and `overlap_sec` (mutually exclusive with `split_long`).
- **Instant A/B & Splice Loop playback:** Synchronized WebAudio dual-buffer player with `Space`/`B` live track flipping, `K` play/pause, `L` tight `Splice (±1.5s)` loop or full slice loop.
- **Video-safe export:** Exports lossless `.wav`, `.flac`, `.mp3`, or re-muxes `.mp4`/`.mkv` video frames untouched via `ffmpeg -c:v copy`.
- **Issue #23 shouting detector:** Measures clip RMS, crest factor, and strained upper-mid energy, surfacing an advisory banner when intense yelling approaches upstream AuK intensity limits.

</details>

<details>
<summary><strong>Headless CLI &amp; Batch Examples</strong></summary>

Replace a spoken word (add `--json` for structured output):

```powershell
linepatch patch examples/content_demo.wav --span "victory" --replace "triumph" -o content_patched.wav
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
linepatch batch input.wav -s edits.json -o batch_patched.wav --aligner qwen3 --report report.md --project-out session.linepatch.zip
```

</details>

<details>
<summary><strong>Configuration, Limitations &amp; Source Development</strong></summary>

**Environment variables**

- `HF_HOME`: HuggingFace cache location for `tencent/AuK-Flash`, `tencent/AuK`, and `Qwen/Qwen2.5-Omni-3B` (defaults to `~/.cache/huggingface`, or `D:\hf-cache` if already set in your environment).
- `LINEPATCH_MODELS_DIR`: Optional directory overriding HuggingFace hub cache layout when storing snapshots in custom local folders.

**Limitations**

- **License boundary:** LinePatch source code and `Tencent-Hunyuan/AuK` / `AuK-Flash` weights are MIT licensed. `AuK` requires `Qwen/Qwen2.5-Omni-3B` as a frozen condition encoder, which is licensed under the **Qwen Research License** (non-commercial personal and research use only unless you hold a separate commercial license from Alibaba Cloud).
- **24-second slice cap:** Single edits operate within a `<=24s` silence-padded window. Longer selections show pause-bounded phrase splits (and acoustic/enhancement tasks can be batch-patched sequentially via `--split-long` or UI `Batch Split (>24s)`, or chained via `--overlap-chain` / `POST /api/edit-overlap-chain` / UI `Overlap-Chain (>24s)` with configurable overlap seconds).
- **24 kHz model core:** AuK generates 24 kHz mono latents. LinePatch applies spectral tilt compensation, >12 kHz harmonic air extension, and LUFS matching when splicing back into 40/44.1/48 kHz recordings, though extreme acoustic differences can still be audible under critical studio monitoring.
- **Shouting / screaming vocals (AuK Issue #23):** Both `AuK` and `AuK-Flash` flatten extreme shouting intensity and pitch elevation. LinePatch flags high-crest strained clips with an advisory banner so you can verify A/B output.

**Install from source** (including building the bundled React UI):

```powershell
git clone https://github.com/Booyaka101/linepatch.git
cd linepatch
cd frontend ; npm install ; npm run build ; cd ..
pip install -e ".[dev]" --no-deps
```

**Testing**

```powershell
# Full suite (requires CUDA + cached AuK-Flash and Qwen2.5-Omni-3B weights):
.\.venv\Scripts\python.exe -m pytest tests/ -vv

# CPU-only unit, DSP, API, archive, spectrogram, and CLI checks:
pytest tests/ --ignore=tests/test_gpu_e2e.py -vv
```

</details>
