"""Audio and video container probing, sample-accurate decoding, and lossless/video export."""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

from linepatch.exceptions import ExportError, MediaLoadError, UnsupportedMediaError


SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac"})
SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv"})
SUPPORTED_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS
MAX_SUPPORTED_SAMPLE_RATE = 48000
MAX_SUPPORTED_CHANNELS = 2


@dataclass(frozen=True)
class MediaInfo:
    path: str
    filename: str
    format: str
    sample_rate: int
    channels: int
    num_samples: int
    duration_sec: float
    has_video: bool
    video_codec: str | None = None
    audio_codec: str | None = None
    subtype: str | None = None
    resampled_from_sr: int | None = None
    downmixed_from_channels: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_ffmpeg_tools() -> tuple[str, str]:
    """Return paths to ffmpeg and ffprobe, failing loudly if missing."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise MediaLoadError(
            "ffmpeg and ffprobe are required on PATH to decode/export MP3, MP4, and MKV files.",
            code="ffmpeg_missing",
            hint="Install ffmpeg (e.g. `winget install Gyan.FFmpeg`) and restart your terminal.",
        )
    return ffmpeg_bin, ffprobe_bin


def _require_existing_file(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise MediaLoadError(f"Input file not found: {resolved}", code="file_not_found")
    if not resolved.is_file():
        raise MediaLoadError(f"Input path is not a file: {resolved}", code="not_a_file")
    return resolved


def validate_media_path(path: str | Path) -> Path:
    resolved = _require_existing_file(path)
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedMediaError(
            f"Unsupported file type '{ext or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
            hint="Convert to .wav, .flac, .mp3, .mp4, or .mkv before loading.",
        )
    return resolved


def validate_media_or_archive_path(path: str | Path) -> Path:
    """Validate a supported media file or an existing .zip project archive path."""
    resolved = _require_existing_file(path)
    if resolved.suffix.lower() == ".zip":
        return resolved.resolve()
    return validate_media_path(resolved).resolve()


def _ffprobe_json(path: Path) -> dict[str, Any]:
    _, ffprobe_bin = find_ffmpeg_tools()
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown ffprobe failure").strip()
        raise MediaLoadError(f"Failed to probe media '{path.name}': {detail}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaLoadError(f"Invalid ffprobe metadata for '{path.name}': {exc}") from exc


def probe_media(path: str | Path) -> MediaInfo:
    """Inspect container streams, sample rate, channel count, and duration."""
    resolved = validate_media_path(path)
    ext = resolved.suffix.lower()

    if ext in {".wav", ".flac"}:
        try:
            info = sf.info(str(resolved))
        except Exception as exc:
            raise MediaLoadError(f"Failed to read audio header for '{resolved.name}': {exc}") from exc
        if info.samplerate <= 0 or info.channels <= 0 or info.frames <= 0:
            raise MediaLoadError(f"Audio file '{resolved.name}' is empty or corrupt.")
        return MediaInfo(
            path=str(resolved),
            filename=resolved.name,
            format=ext.lstrip("."),
            sample_rate=int(info.samplerate),
            channels=int(info.channels),
            num_samples=int(info.frames),
            duration_sec=float(info.frames) / float(info.samplerate),
            has_video=False,
            audio_codec=info.format,
            subtype=info.subtype,
        )

    meta = _ffprobe_json(resolved)
    streams = meta.get("streams") or []
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if audio_stream is None:
        raise MediaLoadError(f"File '{resolved.name}' contains no audio stream.", code="no_audio_stream")

    sr = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 0)
    if sr <= 0 or channels <= 0:
        raise MediaLoadError(f"Invalid audio stream metadata in '{resolved.name}' (sr={sr}, ch={channels}).")

    duration = float(audio_stream.get("duration") or meta.get("format", {}).get("duration") or 0.0)
    est_samples = int(round(duration * sr)) if duration > 0 else 0
    return MediaInfo(
        path=str(resolved),
        filename=resolved.name,
        format=ext.lstrip("."),
        sample_rate=sr,
        channels=channels,
        num_samples=est_samples,
        duration_sec=duration,
        has_video=video_stream is not None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        audio_codec=audio_stream.get("codec_name"),
    )


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample (channels, samples) float32/float64 array preserving exact channel layout."""
    if orig_sr == target_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Invalid sample rates: {orig_sr} -> {target_sr}")
    frac = Fraction(int(target_sr), int(orig_sr)).limit_denominator(1024)
    up, down = frac.numerator, frac.denominator
    resampled = resample_poly(audio.astype(np.float64, copy=False), up=up, down=down, axis=-1)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _decode_via_ffmpeg(path: Path, sr: int, channels: int) -> np.ndarray:
    """Decode full lossy/container audio stream into float32 PCM (never uses input -ss seeking)."""
    ffmpeg_bin, _ = find_ffmpeg_tools()
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(sr),
            "-ac",
            str(channels),
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MediaLoadError(f"ffmpeg failed decoding '{path.name}': {detail}")
    raw = proc.stdout
    usable = len(raw) - (len(raw) % (4 * channels))
    if usable <= 0:
        raise MediaLoadError(f"Decoded audio stream for '{path.name}' is empty.")
    pcm = np.frombuffer(raw[:usable], dtype="<f4").reshape(-1, channels).T
    return np.ascontiguousarray(pcm, dtype=np.float32)


def load_audio_file(
    path: str | Path,
    *,
    max_sample_rate: int = MAX_SUPPORTED_SAMPLE_RATE,
    max_channels: int = MAX_SUPPORTED_CHANNELS,
) -> tuple[np.ndarray, int, MediaInfo]:
    """Load local media as float32 `(channels, samples)` up to 48 kHz stereo."""
    info = probe_media(path)
    resolved = Path(info.path)
    ext = resolved.suffix.lower()

    if ext in {".wav", ".flac"}:
        try:
            data, sr = sf.read(str(resolved), dtype="float32", always_2d=True)
        except Exception as exc:
            raise MediaLoadError(f"Failed reading '{resolved.name}': {exc}") from exc
        audio = np.ascontiguousarray(data.T, dtype=np.float32)
    else:
        sr = info.sample_rate
        audio = _decode_via_ffmpeg(resolved, sr, info.channels)

    if audio.size == 0 or audio.shape[-1] == 0:
        raise MediaLoadError(f"Audio file '{resolved.name}' contains zero samples.")
    if not np.isfinite(audio).all():
        raise MediaLoadError(f"Audio file '{resolved.name}' contains NaN or Inf values.")

    downmixed_from: int | None = None
    if audio.shape[0] > max_channels:
        downmixed_from = int(audio.shape[0])
        if max_channels == 2 and audio.shape[0] >= 3:
            # Preserve L/R energy and fold center/surround evenly without clipping.
            center = audio[2] * 0.70710678 if audio.shape[0] >= 3 else 0.0
            left = audio[0] + center
            right = audio[1] + center
            audio = np.stack([left, right], axis=0).astype(np.float32)
            peak = float(np.max(np.abs(audio)))
            if peak > 1.0:
                audio = audio / peak
        else:
            audio = audio[:max_channels]

    resampled_from: int | None = None
    if sr > max_sample_rate:
        resampled_from = sr
        audio = resample_audio(audio, sr, max_sample_rate)
        sr = max_sample_rate

    final_info = MediaInfo(
        path=info.path,
        filename=info.filename,
        format=info.format,
        sample_rate=int(sr),
        channels=int(audio.shape[0]),
        num_samples=int(audio.shape[1]),
        duration_sec=float(audio.shape[1]) / float(sr),
        has_video=info.has_video,
        video_codec=info.video_codec,
        audio_codec=info.audio_codec,
        subtype=info.subtype,
        resampled_from_sr=resampled_from,
        downmixed_from_channels=downmixed_from,
    )
    return audio, int(sr), final_info


def compute_waveform_peaks(audio: np.ndarray, sr: int, num_buckets: int = 1200) -> dict[str, Any]:
    """Compute downsampled min/max/rms envelopes for interactive waveform rendering."""
    total = int(audio.shape[1])
    if total == 0:
        return {"sample_rate": sr, "channels": int(audio.shape[0]), "duration_sec": 0.0, "buckets": []}
    mono = audio.mean(axis=0) if audio.shape[0] > 1 else audio[0]
    buckets = max(1, min(num_buckets, total))
    edges = np.linspace(0, total, buckets + 1, dtype=np.int64)
    mins = np.empty(buckets, dtype=np.float32)
    maxs = np.empty(buckets, dtype=np.float32)
    rmss = np.empty(buckets, dtype=np.float32)
    for i in range(buckets):
        seg = mono[edges[i] : edges[i + 1]]
        if seg.size == 0:
            mins[i] = maxs[i] = rmss[i] = 0.0
        else:
            mins[i] = float(np.min(seg))
            maxs[i] = float(np.max(seg))
            rmss[i] = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
    return {
        "sample_rate": int(sr),
        "channels": int(audio.shape[0]),
        "num_samples": total,
        "duration_sec": float(total) / float(sr),
        "mins": [round(float(v), 4) for v in mins],
        "maxs": [round(float(v), 4) for v in maxs],
        "rms": [round(float(v), 4) for v in rmss],
    }


def clamp_time_window(
    num_samples: int,
    sr: int,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[float, float, float]:
    """Clamp `(start_sec, end_sec)` to `[0, duration_sec]` and return `(start, end, duration)`."""
    total_dur = float(num_samples) / float(sr) if num_samples > 0 and sr > 0 else 0.0
    s_sec = 0.0 if not math.isfinite(start_sec) else max(0.0, min(total_dur, float(start_sec)))
    raw_end = total_dur if (end_sec is None or not math.isfinite(end_sec)) else float(end_sec)
    e_sec = max(s_sec, min(total_dur, raw_end))
    return s_sec, e_sec, total_dur


def compute_spectrogram_data(
    audio: np.ndarray,
    sr: int,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_cols: int = 480,
    n_bins: int = 72,
) -> dict[str, Any]:
    """Compute quantized dB STFT spectrogram `[cols, n_bins]` encoded as base64 uint8 bytes."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")

    max_cols = max(1, int(max_cols))
    n_bins = max(1, int(n_bins))
    total_samples = int(audio.shape[-1]) if audio.ndim > 0 else 0
    s_sec, e_sec, total_dur = clamp_time_window(total_samples, sr, start_sec, end_sec)

    start_idx = max(0, min(total_samples, int(round(s_sec * sr))))
    end_idx = max(start_idx, min(total_samples, int(round(e_sec * sr))))
    seg_len = end_idx - start_idx

    min_db = -85.0
    max_db = -5.0
    if seg_len <= 0:
        return {
            "sample_rate": int(sr),
            "nyquist_hz": float(sr) / 2.0,
            "start_sec": float(s_sec),
            "end_sec": float(e_sec),
            "duration_sec": float(total_dur),
            "cols": 0,
            "bins": int(n_bins),
            "min_db": min_db,
            "max_db": max_db,
            "data_b64": "",
        }

    # Mix down only the requested window to avoid averaging an entire long buffer on zoom requests.
    if audio.ndim == 1:
        seg = np.asarray(audio[start_idx:end_idx], dtype=np.float32)
    else:
        sliced = audio[:, start_idx:end_idx]
        seg = sliced.mean(axis=0, dtype=np.float32) if sliced.shape[0] > 1 else np.asarray(sliced[0], dtype=np.float32)

    if seg_len < 64:
        if seg_len == 1:
            seg = np.array([seg[0], 0.0], dtype=np.float32)
        nperseg = int(seg.shape[0])
        noverlap = nperseg // 2
        window = "boxcar" if nperseg < 4 else "hann"
    elif seg_len < 128:
        nperseg = 64
        noverlap = 48
        window = "hann"
    else:
        target = min(1024, max(128, seg_len // 32))
        nperseg = 1 << (target.bit_length() - 1)
        noverlap = (nperseg // 2) if seg_len > 4_000_000 else ((nperseg * 3) // 4)
        window = "hann"

    # Guarantee enough FFT bins so every vertical output bin receives at least one frequency row.
    min_nfft = max(512, 1 << (2 * n_bins - 1).bit_length())
    nfft = max(min_nfft, nperseg)

    _, _, zxx = stft(seg, fs=sr, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    mag = np.abs(zxx).astype(np.float32, copy=False)
    n_freqs, n_frames = mag.shape

    # Peak pooling across frequency and time preserves narrow harmonics and transient sibilants.
    f_starts = np.linspace(0, n_freqs, n_bins + 1, dtype=np.int64)[:-1]
    binned_f = np.maximum.reduceat(mag, f_starts, axis=0)

    cols = max(1, min(max_cols, n_frames))
    if cols < n_frames:
        c_starts = np.linspace(0, n_frames, cols + 1, dtype=np.int64)[:-1]
        binned = np.maximum.reduceat(binned_f, c_starts, axis=1)
    else:
        binned = binned_f

    db = 20.0 * np.log10(binned + 1e-6)
    norm = np.clip((db - min_db) / (max_db - min_db), 0.0, 1.0)
    quantized = np.rint(norm * 255.0).astype(np.uint8)
    raw_bytes = np.ascontiguousarray(quantized.T, dtype=np.uint8).tobytes()
    data_b64 = base64.b64encode(raw_bytes).decode("ascii")

    return {
        "sample_rate": int(sr),
        "nyquist_hz": float(sr) / 2.0,
        "start_sec": float(s_sec),
        "end_sec": float(e_sec),
        "duration_sec": float(total_dur),
        "cols": int(cols),
        "bins": int(n_bins),
        "min_db": min_db,
        "max_db": max_db,
        "data_b64": data_b64,
    }


def encode_wav_bytes(audio: np.ndarray, sr: int, subtype: str = "PCM_24") -> bytes:
    """Serialize `(channels, samples)` float audio into WAV bytes in memory."""
    buf = io.BytesIO()
    clipped = np.clip(audio, -1.0, 1.0)
    sf.write(buf, clipped.T, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def export_media(
    audio: np.ndarray,
    sr: int,
    output_path: str | Path,
    *,
    source_path: str | Path | None = None,
    has_video: bool = False,
    wav_subtype: str | None = None,
    mp3_bitrate: str = "320k",
) -> Path:
    """Export patched audio to .wav, .flac, .mp3, or re-muxed .mp4/.mkv via -c:v copy."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

    if ext == ".wav":
        subtype = wav_subtype if wav_subtype in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"} else "PCM_24"
        try:
            sf.write(str(out), clipped.T, sr, format="WAV", subtype=subtype)
        except Exception as exc:
            raise ExportError(f"Failed writing WAV '{out.name}': {exc}") from exc
        return out

    if ext == ".flac":
        try:
            sf.write(str(out), clipped.T, sr, format="FLAC", subtype="PCM_24")
        except Exception as exc:
            raise ExportError(f"Failed writing FLAC '{out.name}': {exc}") from exc
        return out

    if ext == ".mp3":
        ffmpeg_bin, _ = find_ffmpeg_tools()
        pcm_bytes = np.ascontiguousarray(clipped.T, dtype="<f4").tobytes()
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(sr),
                "-ac",
                str(clipped.shape[0]),
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                mp3_bitrate,
                str(out),
            ],
            input=pcm_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ExportError(f"ffmpeg MP3 export failed: {detail}")
        return out

    if ext in {".mp4", ".mkv"}:
        if not source_path or not has_video:
            raise ExportError(
                f"Cannot export video container '{ext}' without an input video stream.",
                hint="Choose .wav, .flac, or .mp3 for audio-only sources.",
            )
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            raise ExportError(f"Original video source missing for remux: {src}")
        ffmpeg_bin, _ = find_ffmpeg_tools()
        with tempfile.NamedTemporaryFile(prefix="linepatch_remux_", suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            sf.write(str(tmp_wav), clipped.T, sr, format="WAV", subtype="PCM_24")
            audio_codec = "aac" if ext == ".mp4" else "flac"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-i",
                str(tmp_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                audio_codec,
            ]
            if audio_codec == "aac":
                cmd.extend(["-b:a", "256k"])
            cmd.extend(["-shortest", str(out)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "unknown remux failure").strip()
                raise ExportError(f"ffmpeg video stream-copy remux failed: {detail}")
        finally:
            tmp_wav.unlink(missing_ok=True)
        return out

    raise ExportError(
        f"Unsupported export format '{ext}'. Supported: .wav, .flac, .mp3, .mp4, .mkv.",
    )


def clamp_duration_hint(seconds: float, minimum: float = 0.25, maximum: float = 29.5) -> float:
    """Keep AuK target duration strictly positive and within model sequence bounds."""
    if not math.isfinite(seconds) or seconds <= 0:
        return minimum
    return float(max(minimum, min(maximum, seconds)))
