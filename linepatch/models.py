"""Model caching, downloads, VRAM enforcement, and serialized GPU inference for AuK & stems."""

from __future__ import annotations

import inspect
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from linepatch.exceptions import (
    CudaUnavailableError,
    InsufficientVRAMError,
    LinePatchError,
    ModelNotReadyError,
)


logger = logging.getLogger(__name__)

AUK_FLASH_REPO = "tencent/AuK-Flash"
AUK_BASE_REPO = "tencent/AuK"
QWEN_ENCODER_REPO = "Qwen/Qwen2.5-Omni-3B"

AUK_FLASH_WEIGHTS = "auk_flash.safetensors"
AUK_BASE_WEIGHTS = "auk_base.safetensors"

# AuK with cpu_offload=True peaks at ~16.75-16.98 GiB on 24 GiB cards.
MIN_RECOMMENDED_FREE_VRAM_GB = 16.5

ModelVariant = Literal["flash", "base"]

_GPU_LOCK = threading.Lock()
_ENGINE_CACHE: dict[tuple[str, str], Any] = {}
_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_STATE: dict[str, Any] = {
    "status": "idle",
    "variant": None,
    "message": "",
    "error": None,
}


@dataclass(frozen=True)
class ModelPaths:
    variant: ModelVariant
    ckpt_path: Path
    config_path: Path
    vae_path: Path
    qwen_dir: Path

    def to_dict(self) -> dict[str, str]:
        return {
            "variant": self.variant,
            "ckpt_path": str(self.ckpt_path),
            "config_path": str(self.config_path),
            "vae_path": str(self.vae_path),
            "qwen_dir": str(self.qwen_dir),
        }


def get_models_root() -> Path | None:
    """Optional explicit local models dir (defaults to HuggingFace hub cache via HF_HOME)."""
    custom = os.environ.get("LINEPATCH_MODELS_DIR", "").strip()
    return Path(custom).expanduser().resolve() if custom else None


def resolve_hf_repo(repo_id: str, *, local_only: bool = True, allow_patterns: list[str] | None = None) -> Path | None:
    """Resolve a HuggingFace model repo from cache or download when local_only=False."""
    from huggingface_hub import snapshot_download

    custom_root = get_models_root()
    local_dir = (custom_root / repo_id.replace("/", "__")) if custom_root else None
    kwargs: dict[str, Any] = {"repo_id": repo_id, "local_files_only": local_only}
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    try:
        path = snapshot_download(**kwargs)
        return Path(path)
    except Exception:
        if local_only:
            return None
        raise


def _variant_spec(variant: ModelVariant) -> tuple[str, str]:
    if variant == "flash":
        return AUK_FLASH_REPO, AUK_FLASH_WEIGHTS
    if variant == "base":
        return AUK_BASE_REPO, AUK_BASE_WEIGHTS
    raise ValueError(f"Unknown AuK model variant '{variant}'. Expected 'flash' or 'base'.")


def inspect_cached_models() -> dict[str, Any]:
    """Check which AuK and Qwen2.5-Omni-3B weights are already cached locally."""
    flash_dir = resolve_hf_repo(AUK_FLASH_REPO, local_only=True)
    base_dir = resolve_hf_repo(AUK_BASE_REPO, local_only=True)
    qwen_dir = resolve_hf_repo(QWEN_ENCODER_REPO, local_only=True)

    def _has_weights(directory: Path | None, ckpt_name: str) -> bool:
        if directory is None:
            return False
        return (
            (directory / ckpt_name).is_file()
            and (directory / "config.yaml").is_file()
            and (directory / "vae.safetensors").is_file()
        )

    qwen_ready = bool(
        qwen_dir
        and (qwen_dir / "config.json").is_file()
        and (qwen_dir / "model.safetensors.index.json").is_file()
    )
    flash_ready = _has_weights(flash_dir, AUK_FLASH_WEIGHTS)
    base_ready = _has_weights(base_dir, AUK_BASE_WEIGHTS)

    auk_pkg_installed = True
    try:
        import auk.infer.infer_auk  # noqa: F401
    except Exception:
        auk_pkg_installed = False

    audio_sep_installed = True
    try:
        import audio_separator  # noqa: F401
    except Exception:
        audio_sep_installed = False

    return {
        "auk_package_installed": auk_pkg_installed,
        "audio_separator_installed": audio_sep_installed,
        "hf_home": os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"),
        "flash_ready": flash_ready,
        "base_ready": base_ready,
        "qwen_ready": qwen_ready,
        "ready_for_flash": auk_pkg_installed and flash_ready and qwen_ready,
        "ready_for_base": auk_pkg_installed and base_ready and qwen_ready,
        "paths": {
            "flash": str(flash_dir) if flash_dir else None,
            "base": str(base_dir) if base_dir else None,
            "qwen": str(qwen_dir) if qwen_dir else None,
        },
        "license_notice": (
            "Tencent-Hunyuan/AuK weights are MIT licensed. Mandatory Qwen/Qwen2.5-Omni-3B "
            "condition encoder is governed by the Qwen Research License (non-commercial personal/research use)."
        ),
    }


def download_models(variant: ModelVariant = "flash", *, include_base: bool = False) -> dict[str, str]:
    """Download AuK weights and the mandatory Qwen/Qwen2.5-Omni-3B encoder."""
    results: dict[str, str] = {}
    targets: list[str] = [QWEN_ENCODER_REPO]
    repo_id, _ = _variant_spec(variant)
    targets.append(repo_id)
    if include_base and AUK_BASE_REPO not in targets:
        targets.append(AUK_BASE_REPO)

    for repo in targets:
        logger.info("Downloading %s into HuggingFace cache...", repo)
        try:
            path = resolve_hf_repo(repo, local_only=False)
        except Exception as exc:
            msg = str(exc)
            hint = (
                "Check internet access / HuggingFace rate limits (set HF_TOKEN if throttled) "
                "and verify HF_HOME has ~19 GiB free space."
            )
            if "429" in msg or "rate limit" in msg.lower():
                hint = "HuggingFace rate limit hit; wait a minute or export HF_TOKEN and retry."
            raise ModelNotReadyError(
                f"Failed downloading '{repo}' from HuggingFace: {exc}",
                code="model_download_failed",
                hint=hint,
            ) from exc
        if path is None:
            raise ModelNotReadyError(f"Failed to download HuggingFace repo '{repo}'.")
        results[repo] = str(path)
    return results


def start_background_download(variant: ModelVariant = "flash", *, include_base: bool = False) -> dict[str, Any]:
    """Launch non-blocking model download for the UI."""
    with _DOWNLOAD_LOCK:
        if _DOWNLOAD_STATE["status"] == "downloading":
            return dict(_DOWNLOAD_STATE)
        _DOWNLOAD_STATE.update(
            {
                "status": "downloading",
                "variant": variant,
                "message": f"Downloading Qwen2.5-Omni-3B and {variant} weights...",
                "error": None,
            }
        )

    def _worker():
        try:
            paths = download_models(variant=variant, include_base=include_base)
            with _DOWNLOAD_LOCK:
                _DOWNLOAD_STATE.update(
                    {
                        "status": "completed",
                        "message": f"Downloaded weights: {', '.join(paths.keys())}",
                        "error": None,
                    }
                )
        except Exception as exc:
            with _DOWNLOAD_LOCK:
                _DOWNLOAD_STATE.update(
                    {
                        "status": "failed",
                        "message": f"Download failed: {exc}",
                        "error": str(exc),
                    }
                )

    threading.Thread(target=_worker, daemon=True).start()
    return dict(_DOWNLOAD_STATE)


def get_download_state() -> dict[str, Any]:
    with _DOWNLOAD_LOCK:
        return dict(_DOWNLOAD_STATE)


def resolve_model_paths(variant: ModelVariant = "flash", *, auto_download: bool = False) -> ModelPaths:
    """Locate cached model checkpoints or raise ModelNotReadyError with actionable setup steps."""
    repo_id, ckpt_name = _variant_spec(variant)
    model_dir = resolve_hf_repo(repo_id, local_only=True)
    qwen_dir = resolve_hf_repo(QWEN_ENCODER_REPO, local_only=True)

    if (model_dir is None or qwen_dir is None) and auto_download:
        download_models(variant=variant)
        model_dir = resolve_hf_repo(repo_id, local_only=True)
        qwen_dir = resolve_hf_repo(QWEN_ENCODER_REPO, local_only=True)

    missing: list[str] = []
    if model_dir is None or not (model_dir / ckpt_name).is_file():
        missing.append(repo_id)
    if qwen_dir is None or not (qwen_dir / "config.json").is_file():
        missing.append(QWEN_ENCODER_REPO)

    if missing:
        raise ModelNotReadyError(
            f"Required model weights not cached locally: {', '.join(missing)}.",
            hint=f"Run `linepatch download --variant {variant}` or click Download Models in the UI.",
            details={"missing_repos": missing, "variant": variant},
        )

    ckpt_path = model_dir / ckpt_name
    config_path = model_dir / "config.yaml"
    vae_path = model_dir / "vae.safetensors"
    for p in (ckpt_path, config_path, vae_path):
        if not p.is_file():
            raise ModelNotReadyError(
                f"Incomplete model snapshot in {model_dir}: missing {p.name}.",
                hint=f"Re-run `linepatch download --variant {variant}` to repair the snapshot.",
            )

    return ModelPaths(
        variant=variant,
        ckpt_path=ckpt_path,
        config_path=config_path,
        vae_path=vae_path,
        qwen_dir=qwen_dir,
    )


def inspect_gpu() -> dict[str, Any]:
    """Return CUDA availability, GPU name, and free/total VRAM in GiB."""
    try:
        import torch
    except ImportError as exc:
        return {"cuda_available": False, "reason": f"PyTorch not installed: {exc}"}

    if not torch.cuda.is_available():
        return {"cuda_available": False, "reason": "No CUDA device visible to PyTorch."}

    try:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        return {
            "cuda_available": True,
            "device_index": int(idx),
            "device_name": props.name,
            "total_vram_gb": round(total_bytes / (1024**3), 2),
            "free_vram_gb": round(free_bytes / (1024**3), 2),
            "torch_version": torch.__version__,
        }
    except Exception as exc:
        return {"cuda_available": False, "reason": f"CUDA query failed: {exc}"}


def assert_cuda_and_vram(min_free_gb: float = MIN_RECOMMENDED_FREE_VRAM_GB) -> dict[str, Any]:
    """Fail loudly with a clear message if CUDA is missing or free VRAM cannot fit offloaded AuK."""
    info = inspect_gpu()
    if not info.get("cuda_available"):
        raise CudaUnavailableError(
            f"CUDA GPU required for AuK inference ({info.get('reason', 'unavailable')}).",
            hint="Verify an NVIDIA GPU + CUDA PyTorch 2.7+ build (`python -c \"import torch; print(torch.cuda.is_available())\"`).",
        )
    free_gb = float(info.get("free_vram_gb", 0.0))
    if free_gb < min_free_gb:
        raise InsufficientVRAMError(
            (
                f"Insufficient free CUDA VRAM on {info.get('device_name')}: "
                f"{free_gb:.2f} GiB free, while AuK with cpu_offload=True needs ~16.8-17.0 GiB peak."
            ),
            hint="Close other GPU workloads or renders and retry.",
            details=info,
        )
    return info


def get_auk_engine(
    variant: ModelVariant = "flash",
    *,
    auto_download: bool = False,
    dtype: str = "bf16",
):
    """Load and cache `AukInfer` with `cpu_offload=True` and supported runtime kwargs."""
    try:
        from auk.infer.infer_auk import AukInfer
    except ImportError as exc:
        raise ModelNotReadyError(
            "Upstream `auk` package is not installed in the current environment.",
            hint="Install it with `pip install --no-deps git+https://github.com/Tencent-Hunyuan/AuK.git`.",
        ) from exc

    key = (variant, dtype)
    if key in _ENGINE_CACHE:
        return _ENGINE_CACHE[key]

    # Evict the other cached variant before loading a second ~17 GiB engine on a 24 GiB GPU.
    for old_key in list(_ENGINE_CACHE.keys()):
        if old_key != key:
            _ENGINE_CACHE.pop(old_key, None)
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Release any CUDA-resident Whisper model before checking free VRAM for AuK (~16.8 GiB).
    from linepatch.align import release_whisper_cuda_models

    release_whisper_cuda_models()
    assert_cuda_and_vram()
    paths = resolve_model_paths(variant=variant, auto_download=auto_download)
    init_params = inspect.signature(AukInfer.__init__).parameters
    extra_kwargs: dict[str, Any] = {}
    if variant == "base" and "sequential_offload" in init_params:
        extra_kwargs["sequential_offload"] = True
    if "attn_backend" in init_params:
        extra_kwargs["attn_backend"] = "torch"

    active_flags = ["cpu_offload=True", *(f"{k}={v}" for k, v in extra_kwargs.items())]
    logger.info("Loading AuK (%s) with %s...", variant, ", ".join(active_flags))
    engine = AukInfer(
        config_path=str(paths.config_path),
        ckpt_path=str(paths.ckpt_path),
        device="cuda:0",
        dtype=dtype,
        qwen_path=str(paths.qwen_dir),
        cpu_offload=True,
        **extra_kwargs,
    )
    _ENGINE_CACHE[key] = engine
    return engine


def run_serialized_auk(
    messages: list[dict[str, Any]],
    *,
    variant: ModelVariant = "flash",
    audio_path: str | None = None,
    gen_seconds: float | None = None,
    seed: int | None = None,
    nfe: int = 32,
    cfg_strength: float = 2.0,
    auto_download: bool = False,
) -> tuple[np.ndarray, int]:
    """Run AuK inference inside the global GPU serialization lock."""
    with _GPU_LOCK:
        engine = get_auk_engine(variant=variant, auto_download=auto_download)
        audio_tensor, sr = engine.generate(
            messages,
            audio=audio_path,
            gen_seconds=gen_seconds,
            nfe=nfe,
            cfg_strength=cfg_strength,
            seed=seed,
        )
        wav = audio_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        if wav.ndim == 2:
            wav = wav[0] if wav.shape[0] == 1 else wav.mean(axis=0)
        return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def separate_vocals_and_accompaniment(
    audio: np.ndarray,
    sr: int,
    *,
    model_filename: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    prefer_backend: Literal["auto", "audio-separator", "auk"] = "auto",
    variant: ModelVariant = "flash",
    auto_download: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Isolate vocals and instrumental accompaniment deterministically for Vocal/Lyric Mode.

    Returns `(vocals, accompaniment, backend_name)` matching `audio`'s shape `(channels, samples)`.
    """
    if prefer_backend in {"auto", "audio-separator"}:
        try:
            from audio_separator.separator import Separator

            with tempfile.TemporaryDirectory(prefix="linepatch_sep_") as tmpdir:
                tmp_path = Path(tmpdir)
                in_wav = tmp_path / "mix.wav"
                sf.write(str(in_wav), audio.T, sr, format="WAV", subtype="FLOAT")

                with _GPU_LOCK:
                    sep_cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "linepatch" / "audio-separator-models"
                    sep_cache.mkdir(parents=True, exist_ok=True)
                    separator = Separator(
                        model_file_dir=str(sep_cache),
                        output_dir=str(tmp_path),
                        output_format="WAV",
                        normalization_threshold=0.95,
                        mdxc_params={"segment_size": 256, "overlap": 8},
                        demucs_params={"shifts": 0},
                    )
                    separator.load_model(model_filename=model_filename)
                    outputs = separator.separate(str(in_wav))

                vocals_arr: np.ndarray | None = None
                inst_arr: np.ndarray | None = None
                for out_name in outputs:
                    out_file = Path(out_name)
                    if not out_file.is_absolute():
                        out_file = tmp_path / out_file
                    data, out_sr = sf.read(str(out_file), dtype="float32", always_2d=True)
                    arr = np.ascontiguousarray(data.T, dtype=np.float32)
                    if out_sr != sr:
                        from linepatch.media import resample_audio

                        arr = resample_audio(arr, out_sr, sr)
                    lower = out_file.name.lower()
                    if "(vocals)" in lower or "vocal" in lower:
                        vocals_arr = arr
                    elif "(instrumental)" in lower or "inst" in lower or "no_vocals" in lower:
                        inst_arr = arr

                if vocals_arr is not None:
                    target_len = audio.shape[1]
                    vocals_arr = _fit_channels_and_length(vocals_arr, audio.shape[0], target_len)
                    if inst_arr is not None:
                        inst_arr = _fit_channels_and_length(inst_arr, audio.shape[0], target_len)
                    else:
                        inst_arr = np.ascontiguousarray(audio - vocals_arr, dtype=np.float32)
                    return vocals_arr, inst_arr, f"audio-separator:{model_filename}"
        except ImportError:
            if prefer_backend == "audio-separator":
                raise LinePatchError(
                    "`audio-separator` is not installed for Vocal Mode.",
                    hint="Install with `pip install linepatch[vocals]` or use Vocal Mode fallback.",
                )
        except Exception as exc:
            logger.warning("audio-separator failed (%s); falling back to AuK vocal separation.", exc)
            if prefer_backend == "audio-separator":
                raise LinePatchError(f"audio-separator failed: {exc}") from exc

    # AuK fallback vocal extraction ("Keep only the singing voice and remove everything else.")
    from linepatch.auk_bridge import build_auk_instruction, build_chatml_messages
    from linepatch.media import resample_audio

    with tempfile.NamedTemporaryFile(prefix="linepatch_mix_", suffix=".wav", delete=False) as tmp:
        mix_wav = Path(tmp.name)
    try:
        sf.write(str(mix_wav), audio.T, sr, format="WAV", subtype="PCM_16")
        instr = build_auk_instruction("separate_vocals")
        msgs = build_chatml_messages(instr, str(mix_wav))
        vocals_24k, out_sr = run_serialized_auk(
            msgs,
            variant=variant,
            audio_path=str(mix_wav),
            gen_seconds=audio.shape[1] / float(sr),
            seed=42,
            auto_download=auto_download,
        )
    finally:
        mix_wav.unlink(missing_ok=True)

    vocals_up = resample_audio(vocals_24k[np.newaxis, :], out_sr, sr)
    vocals_fit = _fit_channels_and_length(vocals_up, audio.shape[0], audio.shape[1])
    # Scale extracted vocals by orthogonal projection onto the mix before residual subtraction.
    denom = float(np.sum(vocals_fit.astype(np.float64) ** 2))
    if denom > 1e-8:
        alpha = float(np.clip(np.sum(audio.astype(np.float64) * vocals_fit.astype(np.float64)) / denom, 0.25, 2.5))
        vocals_fit = np.ascontiguousarray(vocals_fit * alpha, dtype=np.float32)
    accompaniment = np.clip(audio - vocals_fit, -1.0, 1.0).astype(np.float32)
    return vocals_fit, np.ascontiguousarray(accompaniment, dtype=np.float32), "auk:separate_vocals"


def _fit_channels_and_length(arr: np.ndarray, channels: int, num_samples: int) -> np.ndarray:
    if arr.shape[0] == 1 and channels == 2:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > channels:
        arr = arr[:channels]
    cur = arr.shape[1]
    if cur == num_samples:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if cur > num_samples:
        return np.ascontiguousarray(arr[:, :num_samples], dtype=np.float32)
    pad = np.zeros((channels, num_samples - cur), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)
