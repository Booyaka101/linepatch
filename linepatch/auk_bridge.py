"""ChatML instruction formatting (docs/COOKBOOK.md) and AuK candidate invocation."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

from linepatch.align import ContextWindow
from linepatch.media import clamp_duration_hint
from linepatch.models import ModelVariant, run_serialized_auk


EditTask = Literal[
    "replace",
    "insert_before",
    "insert_after",
    "remove",
    "lyric_edit",
    "pitch",
    "speed",
    "volume",
    "remove_nonverbal",
    "add_nonverbal",
    "dereverb",
    "denoise",
    "enhance",
    "separate_vocals",
]

CONTENT_EDIT_TASKS = frozenset({"replace", "insert_before", "insert_after", "remove", "lyric_edit"})
EQUAL_LENGTH_TASKS = frozenset({"pitch", "volume", "dereverb", "denoise", "enhance", "separate_vocals"})

ALLOWED_SPEED_FACTORS = (0.5, 0.75, 1.25, 1.5, 2.0)
ALLOWED_VOLUME_DB = (5, 10, 15)
ALLOWED_PITCH_SEMITONES = (1, 2, 3)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


@dataclass(frozen=True)
class CandidateTake:
    index: int
    seed: int
    instruction: str
    gen_seconds_requested: float
    audio_24k: np.ndarray
    sample_rate: int
    actual_seconds: float

    def to_summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "instruction": self.instruction,
            "gen_seconds_requested": round(self.gen_seconds_requested, 4),
            "sample_rate": self.sample_rate,
            "actual_seconds": round(self.actual_seconds, 4),
        }


def snap_pitch_semitones(value: int | float) -> int:
    """Snap pitch shift to supported +/-1..3 semitones (non-zero)."""
    v = int(round(float(value)))
    if v == 0:
        raise ValueError("Pitch shift must be non-zero (+/- 1, 2, or 3 semitones).")
    sign = 1 if v > 0 else -1
    mag = min(ALLOWED_PITCH_SEMITONES, key=lambda c: abs(c - abs(v)))
    return sign * mag


def snap_speed_factor(value: float) -> float:
    """Snap speaking speed multiplier to COOKBOOK-supported discrete speeds."""
    f = float(value)
    if abs(f - 1.0) < 1e-6:
        raise ValueError("Speed factor 1.0x is a no-op; choose 0.5, 0.75, 1.25, 1.5, or 2.0.")
    return min(ALLOWED_SPEED_FACTORS, key=lambda c: abs(c - f))


def snap_volume_db(value: int | float) -> int:
    """Snap volume gain in dB to COOKBOOK-supported +/-5, 10, or 15 dB."""
    v = int(round(float(value)))
    if v == 0:
        raise ValueError("Volume adjustment 0 dB is a no-op; choose +/- 5, 10, or 15 dB.")
    sign = 1 if v > 0 else -1
    mag = min(ALLOWED_VOLUME_DB, key=lambda c: abs(c - abs(v)))
    return sign * mag


def _clean_span_for_prompt(val: str | None, field_name: str) -> str:
    txt = _require_text(val, field_name)
    cleaned = txt.strip(" \t\r\n.,!?;:\"'()[]{}")
    return cleaned or txt


def build_auk_instruction(
    task: EditTask,
    *,
    old_text: str | None = None,
    new_text: str | None = None,
    anchor: str | None = None,
    remove_side: str | None = None,
    pitch_semitones: int | None = None,
    speed_factor: float | None = None,
    volume_db: int | None = None,
    nonverbal_target: str | None = None,
) -> str:
    """Format exact `docs/COOKBOOK.md` English instruction strings for AuK."""
    if task == "replace":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        new_s = _require_text(new_text, "new_text")
        return f"Replace '{old_s}' with '{new_s}'."

    if task == "insert_before":
        new_s = _require_text(new_text, "new_text")
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        return f"Add '{new_s}' before '{anc_s}'."

    if task == "insert_after":
        new_s = _require_text(new_text, "new_text")
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        return f"Add '{new_s}' after '{anc_s}'."

    if task == "remove":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        if anchor and remove_side in {"before", "after"}:
            return f"Remove '{old_s}' {remove_side} '{_clean_span_for_prompt(anchor, 'anchor')}'."
        return f"Remove '{old_s}'."

    if task == "lyric_edit":
        old_s = _clean_span_for_prompt(old_text, "old_text")
        new_s = _require_text(new_text, "new_text")
        return f'Change "{old_s}" to "{new_s}" in the vocal recording.'

    if task == "pitch":
        if pitch_semitones is None:
            raise ValueError("pitch_semitones is required for pitch task.")
        snapped = snap_pitch_semitones(pitch_semitones)
        verb = "Raise" if snapped > 0 else "Lower"
        return f"{verb} the pitch by {abs(snapped)} semitones."

    if task == "speed":
        if speed_factor is None:
            raise ValueError("speed_factor is required for speed task.")
        snapped = snap_speed_factor(speed_factor)
        return f"Adjust the speech speed to {snapped:g}x."

    if task == "volume":
        if volume_db is None:
            raise ValueError("volume_db is required for volume task.")
        snapped = snap_volume_db(volume_db)
        verb = "Increase" if snapped > 0 else "Decrease"
        return f"{verb} the volume by {abs(snapped)} dB."

    if task == "remove_nonverbal":
        target = (nonverbal_target or "breaths").strip()
        if not target:
            target = "breaths"
        return f"Remove all {target} from the audio."

    if task == "add_nonverbal":
        target = (nonverbal_target or "breath").strip() or "breath"
        anc_s = _clean_span_for_prompt(anchor or old_text, "anchor")
        side = remove_side if remove_side in {"before", "after"} else "before"
        article = "an" if target[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
        return f"Add {article} {target} {side} '{anc_s}'"

    if task == "dereverb":
        return "Remove only the room reverberation, preserve everything else, and output audio of the same length."

    if task == "denoise":
        return "Remove only the background noise, preserve everything else, and output audio of the same length."

    if task == "enhance":
        return "Preserve all speakers, remove noise and reverberation, and output clean speech of the same length."

    if task == "separate_vocals":
        return "Keep only the singing voice and remove everything else."

    raise ValueError(f"Unsupported AuK edit task: '{task}'")


def build_chatml_messages(instruction: str, audio_path: str | None = None) -> list[dict[str, Any]]:
    """Build the exact ChatML turn list consumed by `AukInfer.generate`."""
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    if audio_path is not None:
        content.append({"type": "audio", "audio": str(audio_path)})
    return [{"role": "user", "content": content}]


def estimate_spoken_duration(text: str | None) -> float:
    """Upstream AuK spoken-duration heuristic (0.30s/EN word, 0.21s/CJK char)."""
    value = str(text or "")
    num_zh = len(_CJK_RE.findall(value))
    num_en = len(_EN_WORD_RE.findall(value))
    dur = num_zh * 0.21 + num_en * 0.30
    if dur > 0:
        return dur
    units = len(value.split())
    return units * 0.30


def estimate_target_duration(
    task: EditTask,
    slice_duration: float,
    context_transcript: str,
    *,
    old_text: str | None = None,
    new_text: str | None = None,
    speed_factor: float | None = None,
) -> float:
    """Estimate `gen_seconds` for the context slice using upstream AuK conventions."""
    if task in EQUAL_LENGTH_TASKS:
        return clamp_duration_hint(slice_duration)

    if task == "speed":
        factor = snap_speed_factor(speed_factor or 1.25)
        return clamp_duration_hint(slice_duration / factor)

    if task == "remove_nonverbal":
        return clamp_duration_hint(max(0.4, slice_duration - 0.35))

    if task == "add_nonverbal":
        return clamp_duration_hint(slice_duration + 0.45)

    orig_spoken = estimate_spoken_duration(context_transcript)
    if orig_spoken <= 0:
        return clamp_duration_hint(slice_duration)

    edited_spoken = orig_spoken
    if task in {"replace", "lyric_edit"}:
        edited_spoken = orig_spoken - estimate_spoken_duration(old_text) + estimate_spoken_duration(new_text)
    elif task in {"insert_before", "insert_after"}:
        edited_spoken = orig_spoken + estimate_spoken_duration(new_text)
    elif task == "remove":
        edited_spoken = orig_spoken - estimate_spoken_duration(old_text)

    scaled = slice_duration * max(0.05, edited_spoken) / orig_spoken
    return clamp_duration_hint(scaled)


def expected_context_transcript(
    task: EditTask,
    ctx: ContextWindow,
    *,
    new_text: str | None = None,
) -> tuple[str, str]:
    """Return `(expected_target_text, expected_full_context_text)` for round-trip verification."""
    prefix = " ".join(w.text for w in ctx.prefix_words)
    suffix = " ".join(w.text for w in ctx.suffix_words)
    selected = ctx.selected_text

    if task in {"replace", "lyric_edit"}:
        target = (new_text or "").strip()
    elif task == "insert_before":
        target = f"{(new_text or '').strip()} {selected}".strip()
    elif task == "insert_after":
        target = f"{selected} {(new_text or '').strip()}".strip()
    elif task == "remove":
        target = ""
    else:
        target = selected

    parts = [p for p in (prefix, target, suffix) if p]
    return target, " ".join(parts)


def generate_candidates(
    slice_audio: np.ndarray,
    sr: int,
    instruction: str,
    gen_seconds: float,
    *,
    variant: ModelVariant = "flash",
    num_takes: int = 2,
    seeds: list[int] | None = None,
    nfe: int = 32,
    cfg_strength: float = 2.0,
    auto_download: bool = False,
) -> list[CandidateTake]:
    """Run AuK inference for `num_takes` seeds on a <=24s mono-averaged slice."""
    mono = slice_audio.mean(axis=0) if slice_audio.ndim == 2 and slice_audio.shape[0] > 1 else (
        slice_audio[0] if slice_audio.ndim == 2 else slice_audio
    )
    mono = np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)

    use_seeds = list(seeds) if seeds else [42 + i * 77 for i in range(max(1, num_takes))]
    use_seeds = use_seeds[: max(1, num_takes)]

    with tempfile.NamedTemporaryFile(prefix="linepatch_slice_", suffix=".wav", delete=False) as tmp:
        slice_wav = Path(tmp.name)

    takes: list[CandidateTake] = []
    try:
        sf.write(str(slice_wav), mono, sr, format="WAV", subtype="FLOAT")
        messages = build_chatml_messages(instruction, str(slice_wav))
        for idx, seed in enumerate(use_seeds):
            audio_24k, out_sr = run_serialized_auk(
                messages,
                variant=variant,
                audio_path=str(slice_wav),
                gen_seconds=gen_seconds,
                seed=seed,
                nfe=nfe,
                cfg_strength=cfg_strength,
                auto_download=auto_download,
            )
            takes.append(
                CandidateTake(
                    index=idx,
                    seed=seed,
                    instruction=instruction,
                    gen_seconds_requested=float(gen_seconds),
                    audio_24k=audio_24k,
                    sample_rate=out_sr,
                    actual_seconds=float(len(audio_24k)) / float(out_sr),
                )
            )
    finally:
        slice_wav.unlink(missing_ok=True)

    return takes


def _require_text(val: str | None, field_name: str) -> str:
    txt = str(val or "").strip()
    if not txt:
        raise ValueError(f"'{field_name}' must be non-empty.")
    return txt
