"""Project archive persistence (.linepatch.zip), batch script execution, and patch reports."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from linepatch import pipeline
from linepatch.align import ALIGNER_BACKENDS, PauseSpan, TranscriptResult, WordToken
from linepatch.auk_bridge import DEFAULT_CHAIN_OVERLAP_SEC
from linepatch.exceptions import LinePatchError
from linepatch.media import MediaInfo
from linepatch.verify import IntensityReport


ARCHIVE_SCHEMA_VERSION = 1

_DEFAULT_FADE_MS = 35.0
_DEFAULT_EQ_STRENGTH = 0.65


def _invalid_archive(message: str) -> LinePatchError:
    return LinePatchError(message, code="invalid_project_archive")


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _invalid_archive(f"Archive field '{label}' must be an object.")
    return value


def _require_str(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise _invalid_archive(f"Archive field '{label}' must be a string.")
    if not allow_empty and not value.strip():
        raise _invalid_archive(f"Archive field '{label}' must be non-empty.")
    return value


def _require_optional_str(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid_archive(f"Archive field '{label}' must be a string or null.")
    return value


def _require_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid_archive(f"Archive field '{label}' must be an integer.")
    if minimum is not None and value < minimum:
        raise _invalid_archive(f"Archive field '{label}' must be >= {minimum}, got {value}.")
    return int(value)


def _require_optional_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, label)


def _require_float(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid_archive(f"Archive field '{label}' must be a number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise _invalid_archive(f"Archive field '{label}' must be finite.")
    if minimum is not None and fval < minimum:
        raise _invalid_archive(f"Archive field '{label}' must be >= {minimum}, got {fval}.")
    return fval


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise _invalid_archive(f"Archive field '{label}' must be a boolean.")
    return value


def _media_info_from_dict(data: Any) -> MediaInfo:
    obj = _require_dict(data, "media_info")
    return MediaInfo(
        path=_require_str(obj.get("path"), "media_info.path"),
        filename=_require_str(obj.get("filename"), "media_info.filename"),
        format=_require_str(obj.get("format"), "media_info.format"),
        sample_rate=_require_int(obj.get("sample_rate"), "media_info.sample_rate", minimum=1),
        channels=_require_int(obj.get("channels"), "media_info.channels", minimum=1),
        num_samples=_require_int(obj.get("num_samples"), "media_info.num_samples", minimum=0),
        duration_sec=_require_float(obj.get("duration_sec"), "media_info.duration_sec", minimum=0.0),
        has_video=_require_bool(obj.get("has_video"), "media_info.has_video"),
        video_codec=_require_optional_str(obj.get("video_codec"), "media_info.video_codec"),
        audio_codec=_require_optional_str(obj.get("audio_codec"), "media_info.audio_codec"),
        subtype=_require_optional_str(obj.get("subtype"), "media_info.subtype"),
        resampled_from_sr=_require_optional_int(obj.get("resampled_from_sr"), "media_info.resampled_from_sr"),
        downmixed_from_channels=_require_optional_int(
            obj.get("downmixed_from_channels"), "media_info.downmixed_from_channels"
        ),
    )


def _transcript_from_dict(data: Any, *, label: str = "transcript") -> TranscriptResult:
    obj = _require_dict(data, label)
    raw_words = obj.get("words")
    raw_pauses = obj.get("pauses")
    if not isinstance(raw_words, list):
        raise _invalid_archive(f"Archive field '{label}.words' must be a list.")
    if not isinstance(raw_pauses, list):
        raise _invalid_archive(f"Archive field '{label}.pauses' must be a list.")

    words: list[WordToken] = []
    for i, item in enumerate(raw_words):
        w = _require_dict(item, f"{label}.words[{i}]")
        words.append(
            WordToken(
                index=_require_int(w.get("index"), f"{label}.words[{i}].index", minimum=0),
                text=_require_str(w.get("text"), f"{label}.words[{i}].text", allow_empty=True),
                start=_require_float(w.get("start"), f"{label}.words[{i}].start", minimum=0.0),
                end=_require_float(w.get("end"), f"{label}.words[{i}].end", minimum=0.0),
                probability=_require_float(w.get("probability", 1.0), f"{label}.words[{i}].probability"),
            )
        )

    pauses: list[PauseSpan] = []
    for i, item in enumerate(raw_pauses):
        p = _require_dict(item, f"{label}.pauses[{i}]")
        pauses.append(
            PauseSpan(
                start=_require_float(p.get("start"), f"{label}.pauses[{i}].start", minimum=0.0),
                end=_require_float(p.get("end"), f"{label}.pauses[{i}].end", minimum=0.0),
                duration=_require_float(p.get("duration"), f"{label}.pauses[{i}].duration", minimum=0.0),
                center=_require_float(p.get("center"), f"{label}.pauses[{i}].center", minimum=0.0),
                rms_db=_require_float(p.get("rms_db", -60.0), f"{label}.pauses[{i}].rms_db"),
            )
        )

    return TranscriptResult(
        language=_require_str(obj.get("language"), f"{label}.language", allow_empty=True),
        language_probability=_require_float(obj.get("language_probability"), f"{label}.language_probability"),
        text=_require_str(obj.get("text"), f"{label}.text", allow_empty=True),
        words=words,
        pauses=pauses,
        backend=_require_str(obj.get("backend"), f"{label}.backend", allow_empty=True),
        fallback_reason=_require_optional_str(obj.get("fallback_reason"), f"{label}.fallback_reason"),
    )


def _intensity_from_dict(data: Any) -> IntensityReport:
    obj = _require_dict(data, "intensity")
    return IntensityReport(
        peak_dbfs=_require_float(obj.get("peak_dbfs"), "intensity.peak_dbfs"),
        rms_dbfs=_require_float(obj.get("rms_dbfs"), "intensity.rms_dbfs"),
        crest_factor_db=_require_float(obj.get("crest_factor_db"), "intensity.crest_factor_db"),
        high_mid_ratio=_require_float(obj.get("high_mid_ratio"), "intensity.high_mid_ratio"),
        shouting_advisory=_require_bool(obj.get("shouting_advisory"), "intensity.shouting_advisory"),
        advisory_message=_require_optional_str(obj.get("advisory_message"), "intensity.advisory_message"),
    )


def _history_from_list(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        raise _invalid_archive("Archive field 'history' must be a list.")
    history: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        history.append(dict(_require_dict(item, f"history[{i}]")))
    return history


def _write_npy_to_zip(zf: zipfile.ZipFile, entry_name: str, arr: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(arr, dtype=np.float32)
    with zf.open(entry_name, "w") as entry:
        np.save(entry, contiguous, allow_pickle=False)


def _read_npy_from_zip(
    zf: zipfile.ZipFile,
    entry_name: str,
    *,
    expected_channels: int | None = None,
) -> np.ndarray:
    try:
        raw = zf.read(entry_name)
    except KeyError as exc:
        raise _invalid_archive(f"Project archive missing '{entry_name}'.") from exc
    except (zipfile.BadZipFile, zlib.error, OSError, ValueError) as exc:
        raise _invalid_archive(f"Failed reading '{entry_name}' from archive: {exc}") from exc

    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise _invalid_archive(f"Corrupt NumPy array '{entry_name}' in archive: {exc}") from exc

    if not isinstance(arr, np.ndarray) or arr.dtype != np.float32:
        dtype_name = getattr(arr, "dtype", type(arr).__name__)
        raise _invalid_archive(f"Archive array '{entry_name}' must be float32, got {dtype_name}.")
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise _invalid_archive(
            f"Archive array '{entry_name}' must have shape (channels, samples) > 0, got {arr.shape}."
        )
    if expected_channels is not None and arr.shape[0] != expected_channels:
        raise _invalid_archive(
            f"Archive array '{entry_name}' channel count {arr.shape[0]} does not match {expected_channels}."
        )
    if not np.isfinite(arr).all():
        raise _invalid_archive(f"Archive array '{entry_name}' contains NaN or Inf values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _atomic_write_bytes(output_path: str | Path, payload: bytes) -> Path:
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{out.name}.",
            suffix=".tmp",
            dir=str(out.parent),
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return out


def save_project_archive(
    session: pipeline.ProjectSession,
    output_path: str | Path | None = None,
    *,
    max_undo: int = 4,
) -> bytes | Path:
    """Serialize a ProjectSession into a lossless .linepatch.zip archive (or return raw ZIP bytes)."""
    keep_undo = max(0, int(max_undo))
    with session.lock:
        project_id = str(session.project_id)
        sample_rate = int(session.sample_rate)
        media_info_dict = session.media_info.to_dict()
        transcript_dict = session.transcript.to_dict()
        intensity_dict = session.intensity.to_dict()
        history = copy.deepcopy(session.history)
        original_audio = np.array(session.original_audio, dtype=np.float32, copy=True)
        working_audio = np.array(session.working_audio, dtype=np.float32, copy=True)
        undo_slice = session.undo_stack[-keep_undo:] if keep_undo > 0 else []
        undo_items = [
            (i, np.array(arr, dtype=np.float32, copy=True), tr.to_dict())
            for i, (arr, tr) in enumerate(undo_slice)
        ]

    manifest = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "project_id": project_id,
        "sample_rate": sample_rate,
        "media_info": media_info_dict,
        "transcript": transcript_dict,
        "intensity": intensity_dict,
        "history": history,
        "undo_entries": [{"index": i, "transcript": tr_dict} for i, _, tr_dict in undo_items],
    }

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
        _write_npy_to_zip(zf, "original.npy", original_audio)
        _write_npy_to_zip(zf, "working.npy", working_audio)
        for i, undo_audio, _ in undo_items:
            _write_npy_to_zip(zf, f"undo_{i}.npy", undo_audio)

    zip_bytes = zip_buf.getvalue()
    if output_path is None:
        return zip_bytes
    return _atomic_write_bytes(output_path, zip_bytes)


def load_project_archive(source: str | Path | bytes) -> pipeline.ProjectSession:
    """Load and validate a .linepatch.zip archive from a path or raw bytes into a ProjectSession."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        if not raw_bytes:
            raise _invalid_archive("Project archive bytes are empty.")
        zip_input: io.BytesIO | Path = io.BytesIO(raw_bytes)
    elif isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.exists() or not path.is_file():
            raise _invalid_archive(f"Project archive not found: {path}")
        zip_input = path
    else:
        raise _invalid_archive(f"Unsupported project archive source type: {type(source).__name__}")

    try:
        with zipfile.ZipFile(zip_input, mode="r") as zf:
            try:
                manifest_raw = zf.read("manifest.json")
            except KeyError as exc:
                raise _invalid_archive("Project archive missing 'manifest.json'.") from exc
            except (zipfile.BadZipFile, zlib.error, OSError, ValueError) as exc:
                raise _invalid_archive(f"Failed reading 'manifest.json': {exc}") from exc

            try:
                manifest = json.loads(manifest_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _invalid_archive(f"Invalid 'manifest.json': {exc}") from exc

            manifest = _require_dict(manifest, "manifest")
            schema_version = _require_int(manifest.get("schema_version"), "schema_version")
            if schema_version != ARCHIVE_SCHEMA_VERSION:
                raise _invalid_archive(
                    f"Unsupported project archive schema_version={schema_version} (expected {ARCHIVE_SCHEMA_VERSION})."
                )

            project_id = _require_str(manifest.get("project_id"), "project_id")
            sample_rate = _require_int(manifest.get("sample_rate"), "sample_rate", minimum=1)
            media_info = _media_info_from_dict(manifest.get("media_info"))
            transcript = _transcript_from_dict(manifest.get("transcript"))
            intensity = _intensity_from_dict(manifest.get("intensity"))
            history = _history_from_list(manifest.get("history"))

            raw_undo = manifest.get("undo_entries")
            if not isinstance(raw_undo, list):
                raise _invalid_archive("Archive field 'undo_entries' must be a list.")

            original_audio = _read_npy_from_zip(zf, "original.npy")
            channels = int(original_audio.shape[0])
            working_audio = _read_npy_from_zip(zf, "working.npy", expected_channels=channels)

            undo_stack: list[tuple[np.ndarray, TranscriptResult]] = []
            for pos, entry in enumerate(raw_undo):
                undo_obj = _require_dict(entry, f"undo_entries[{pos}]")
                idx = _require_int(undo_obj.get("index"), f"undo_entries[{pos}].index", minimum=0)
                undo_tr = _transcript_from_dict(
                    undo_obj.get("transcript"),
                    label=f"undo_entries[{pos}].transcript",
                )
                undo_audio = _read_npy_from_zip(zf, f"undo_{idx}.npy", expected_channels=channels)
                undo_stack.append((undo_audio, undo_tr))
    except LinePatchError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        raise _invalid_archive(f"Invalid or corrupt project archive: {exc}") from exc

    return pipeline.ProjectSession(
        project_id=project_id,
        media_info=media_info,
        original_audio=original_audio,
        working_audio=working_audio,
        sample_rate=sample_rate,
        transcript=transcript,
        intensity=intensity,
        undo_stack=undo_stack,
        history=history,
    )


def _md_cell(value: Any) -> str:
    return str(value if value is not None else "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _format_edit_row(
    edit_num: int,
    task: Any,
    before: Any,
    after: Any,
    take: Any,
    score: float | None,
    target_wer: float | None,
    lufs_shift: float | None,
    instruction: Any,
) -> str:
    score_s = f"{float(score):.3f}" if score is not None else "n/a"
    wer_s = f"{float(target_wer):.3f}" if target_wer is not None else "n/a"
    lufs_s = f"{float(lufs_shift):+.2f} dB" if lufs_shift is not None else "n/a"
    cells = [
        str(edit_num),
        _md_cell(task),
        _md_cell(before),
        _md_cell(after),
        _md_cell(take),
        score_s,
        wer_s,
        lufs_s,
        _md_cell(instruction),
    ]
    return "| " + " | ".join(cells) + " |"


def _format_overlap_chain_line(label: str, chain: Any) -> str | None:
    if not isinstance(chain, dict):
        return None
    active = chain.get("active_take") if isinstance(chain.get("active_take"), dict) else {}
    num_chunks = active.get("num_chunks", chain.get("num_chunks"))
    all_ok = active.get("all_seams_continuous", chain.get("all_seams_continuous"))
    overlap_sec = chain.get("overlap_sec")
    parts: list[str] = []
    if num_chunks is not None:
        parts.append(f"{num_chunks} chunk(s)")
    if overlap_sec is not None:
        parts.append(f"overlap {float(overlap_sec):.2f}s")
    if all_ok is not None:
        parts.append("all seams continuous" if all_ok else "seam warning")
    if not parts:
        return None
    return f"- {label}: overlap-chained ({', '.join(parts)})"


def build_patch_report_markdown(session: pipeline.ProjectSession) -> str:
    """Render a clean Markdown summary of media specs, committed history, and any pending edit."""
    with session.lock:
        media = session.media_info
        sr = int(session.sample_rate)
        audio = session.active_patched_audio
        channels = int(audio.shape[0])
        duration_sec = audio.shape[1] / float(sr) if sr > 0 else 0.0
        language = session.transcript.language
        history = [dict(item) for item in session.history]
        current_edit = session.current_edit

    header_row = "| # | Task | Before | After | Take | Score | Target WER | LUFS Shift | Instruction |"
    sep_row = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"

    lines = [
        "# LinePatch Surgery Report",
        "",
        f"- **Media:** {_md_cell(media.filename)}",
        f"- **Sample Rate:** {sr} Hz",
        f"- **Channels:** {channels}",
        f"- **Duration:** {duration_sec:.2f}s",
        f"- **Language:** {_md_cell(language)}",
        f"- **Committed Edits:** {len(history)}",
        "",
        "## Committed Edits",
        "",
    ]

    if not history:
        lines.append("No committed edits.")
    else:
        lines.extend([header_row, sep_row])
        chain_notes: list[str] = []
        for idx, item in enumerate(history, start=1):
            cand_idx = item.get("candidate_index")
            take_s = f"#{int(cand_idx) + 1}" if isinstance(cand_idx, int) and not isinstance(cand_idx, bool) else "n/a"
            lufs_val = item.get("lufs_shift")
            if lufs_val is None:
                lufs_val = item.get("gain_applied_db")
            lines.append(
                _format_edit_row(
                    idx,
                    item.get("task"),
                    item.get("before"),
                    item.get("after"),
                    take_s,
                    item.get("score"),
                    item.get("target_wer"),
                    lufs_val,
                    item.get("instruction"),
                )
            )
            note = _format_overlap_chain_line(f"Edit #{idx} ({_md_cell(item.get('task'))})", item.get("overlap_chain"))
            if note is not None:
                chain_notes.append(note)
        if chain_notes:
            lines.extend(["", *chain_notes])

    if current_edit is not None:
        active = current_edit.active_candidate
        after_text = active.verification.transcribed_target_text or active.verification.expected_target_text
        lufs_shift = float(active.metrics.patch_lufs_after - active.metrics.patch_lufs_before)
        lines.extend(
            [
                "",
                "## Pending Edit",
                "",
                header_row,
                sep_row,
                _format_edit_row(
                    len(history) + 1,
                    str(current_edit.task),
                    current_edit.context.selected_text,
                    after_text,
                    f"#{active.index + 1}",
                    active.verification.overall_score,
                    active.verification.target_wer,
                    lufs_shift,
                    current_edit.instruction,
                ),
            ]
        )
        pending_note = _format_overlap_chain_line(
            f"Pending edit ({_md_cell(current_edit.task)})",
            current_edit.overlap_chain,
        )
        if pending_note is not None:
            lines.extend(["", pending_note])

    return "\n".join(lines) + "\n"


def _validate_batch_edits(edits: Any) -> list[dict[str, Any]]:
    if not isinstance(edits, list) or not edits:
        raise LinePatchError(
            "Batch script must be a non-empty list of edit specifications.",
            code="invalid_batch_script",
        )
    validated: list[dict[str, Any]] = []
    for i, spec in enumerate(edits):
        if not isinstance(spec, dict):
            raise LinePatchError(
                f"Batch edit #{i + 1} must be an object/dict, got {type(spec).__name__}.",
                code="invalid_batch_script",
            )
        task = spec.get("task", "replace")
        if not isinstance(task, str) or not task.strip():
            raise LinePatchError(
                f"Batch edit #{i + 1} has an invalid 'task' value.",
                code="invalid_batch_script",
            )
        take = spec.get("take")
        if take is not None:
            if isinstance(take, bool) or not isinstance(take, int) or take < 1:
                raise LinePatchError(
                    f"Batch edit #{i + 1} 'take' must be an integer >= 1.",
                    code="invalid_batch_script",
                )
        validated.append(spec)
    return validated


def _spec_value(spec: dict[str, Any], primary: str, fallback: str | None = None, default: Any = None) -> Any:
    if primary in spec:
        return spec[primary]
    if fallback is not None and fallback in spec:
        return spec[fallback]
    return default


def _normalize_batch_aligner(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} 'aligner' must be a string or null, got {type(value).__name__}.")
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized not in ALIGNER_BACKENDS:
        valid = ", ".join(ALIGNER_BACKENDS)
        raise ValueError(f"{label} has unknown aligner '{value}'. Expected one of: {valid}.")
    return normalized


def execute_batch_script(
    session: pipeline.ProjectSession,
    edits: list[dict[str, Any]],
    *,
    default_whisper_model: str = "small",
    default_whisper_device: str = "cpu",
    default_use_whisperx: bool = False,
    default_aligner: str | None = None,
    default_auto_download: bool = False,
) -> dict[str, Any]:
    """Execute a sequential list of surgical edit specifications and commit each onto the session."""
    normalized_default_aligner = _normalize_batch_aligner(default_aligner, "default_aligner")
    specs = _validate_batch_edits(edits)
    applied: list[dict[str, Any]] = []

    for i, spec in enumerate(specs):
        step_label = f"Batch edit #{i + 1}"
        split_long = bool(spec.get("split_long", False))
        overlap_chain = bool(spec.get("overlap_chain", False))
        if split_long and overlap_chain:
            raise ValueError(f"{step_label} cannot set both 'split_long' and 'overlap_chain'.")

        start_word = _spec_value(spec, "start_word", "start_word_idx")
        end_word = _spec_value(spec, "end_word", "end_word_idx")
        raw_occ = spec.get("occurrence")
        s_word, e_word = pipeline.resolve_span_indices(
            session,
            phrase=spec.get("span"),
            occurrence=0 if raw_occ is None else int(raw_occ),
            start_word=start_word,
            end_word=end_word,
        )

        raw_seeds = spec.get("seeds")
        seeds = [int(s) for s in raw_seeds] if raw_seeds is not None else None
        raw_takes = _spec_value(spec, "num_takes", "takes")
        num_takes = int(raw_takes) if raw_takes is not None else (len(seeds) if seeds else 2)

        if spec.get("preserve_duration") is not None:
            preserve_duration = bool(spec["preserve_duration"])
        elif spec.get("natural_duration") is not None:
            preserve_duration = not bool(spec["natural_duration"])
        else:
            preserve_duration = True

        fade_ms = float(_DEFAULT_FADE_MS if spec.get("fade_ms") is None else spec["fade_ms"])
        eq_strength = float(_DEFAULT_EQ_STRENGTH if spec.get("eq_strength") is None else spec["eq_strength"])
        start_offset_ms = float(0.0 if spec.get("start_offset_ms") is None else spec["start_offset_ms"])
        end_offset_ms = float(0.0 if spec.get("end_offset_ms") is None else spec["end_offset_ms"])
        whisper_model = str(spec.get("whisper_model") or default_whisper_model)
        whisper_device = str(spec.get("whisper_device") or default_whisper_device)
        use_whisperx = bool(spec.get("use_whisperx", default_use_whisperx))
        aligner = _normalize_batch_aligner(
            spec.get("aligner", normalized_default_aligner),
            step_label,
        )
        auto_download = bool(spec.get("auto_download", default_auto_download))
        task = spec.get("task", "replace")

        raw_overlap_sec = spec.get("overlap_sec", DEFAULT_CHAIN_OVERLAP_SEC)
        if isinstance(raw_overlap_sec, bool):
            raise ValueError(f"{step_label} 'overlap_sec' must be a number, got bool.")
        overlap_sec = float(DEFAULT_CHAIN_OVERLAP_SEC if raw_overlap_sec is None else raw_overlap_sec)

        shared_kwargs: dict[str, Any] = dict(
            start_word_idx=s_word,
            end_word_idx=e_word,
            task=task,
            new_text=_spec_value(spec, "new_text", "replace"),
            anchor=spec.get("anchor"),
            remove_side=spec.get("remove_side"),
            pitch_semitones=_spec_value(spec, "pitch_semitones", "pitch"),
            speed_factor=_spec_value(spec, "speed_factor", "speed"),
            volume_db=_spec_value(spec, "volume_db", "volume"),
            nonverbal_target=_spec_value(spec, "nonverbal_target", "nonverbal"),
            vocal_mode=bool(spec.get("vocal_mode", False)),
            model_variant=_spec_value(spec, "model_variant", "model") or "flash",
            num_takes=num_takes,
            seeds=seeds,
            preserve_duration=preserve_duration,
            fade_ms=fade_ms,
            eq_strength=eq_strength,
            start_offset_ms=start_offset_ms,
            end_offset_ms=end_offset_ms,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            use_whisperx=use_whisperx,
            aligner=aligner,
            auto_download=auto_download,
        )

        if split_long:
            batch_payload = pipeline.execute_batch_split_edit(session, **shared_kwargs)
            splits = list(batch_payload.get("batch_splits") or [])
            if splits and len(session.history) >= len(splits):
                for hist_item, split_info in zip(session.history[-len(splits) :], splits):
                    hist_item["score"] = split_info.get("winner_score")
            applied.append(
                {
                    "step": i,
                    "task": task,
                    "split_long": True,
                    "splits": splits,
                }
            )
            continue

        if overlap_chain:
            record = pipeline.execute_overlap_chained_edit(
                session,
                overlap_sec=overlap_sec,
                **shared_kwargs,
            )
        else:
            record = pipeline.execute_edit(session, **shared_kwargs)
        if spec.get("take") is not None:
            record = pipeline.select_candidate(session, int(spec["take"]) - 1)

        if (
            abs(start_offset_ms) > 1e-6
            or abs(end_offset_ms) > 1e-6
            or abs(fade_ms - _DEFAULT_FADE_MS) > 1e-6
            or abs(eq_strength - _DEFAULT_EQ_STRENGTH) > 1e-6
        ):
            record = pipeline.resplice_pending_edit(
                session,
                candidate_index=record.selected_candidate_index,
                start_offset_ms=start_offset_ms,
                end_offset_ms=end_offset_ms,
                fade_ms=fade_ms,
                eq_strength=eq_strength,
            )

        active = record.active_candidate
        lufs_shift = round(float(active.metrics.patch_lufs_after - active.metrics.patch_lufs_before), 2)
        entry: dict[str, Any] = {
            "step": i,
            "edit_id": record.edit_id,
            "task": record.task,
            "instruction": record.instruction,
            "before": record.context.selected_text,
            "after": active.verification.transcribed_target_text or active.verification.expected_target_text,
            "candidate_index": active.index,
            "take": active.index + 1,
            "score": round(float(active.verification.overall_score), 4),
            "target_wer": round(float(active.verification.target_wer), 4),
            "lufs_shift": lufs_shift,
            "gain_applied_db": round(float(active.metrics.gain_applied_db), 2),
            "split_long": False,
        }
        if record.overlap_chain is not None:
            entry["overlap_chain"] = copy.deepcopy(record.overlap_chain)
        pipeline.commit_pending_edit(
            session,
            realign=bool(spec.get("realign", False)),
            whisper_model=whisper_model,
            use_whisperx=use_whisperx,
            aligner=aligner,
        )
        if session.history:
            updates: dict[str, Any] = {
                "score": entry["score"],
                "target_wer": entry["target_wer"],
                "lufs_shift": entry["lufs_shift"],
            }
            if record.overlap_chain is not None:
                updates["overlap_chain"] = copy.deepcopy(record.overlap_chain)
            session.history[-1].update(updates)
        applied.append(entry)

    return {
        "edits_applied": applied,
        "history": session.history,
        "report_markdown": build_patch_report_markdown(session),
    }
