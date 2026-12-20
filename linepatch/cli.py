"""CLI entrypoint (`linepatch`) for launching the desktop UI, headless surgery, and model setup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from linepatch import __version__
from linepatch.exceptions import LinePatchError, MediaLoadError


class _ExplicitStoreAction(argparse.Action):
    """Track whether an argument with a default was explicitly supplied on the command line."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def _add_common_runtime_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--whisper-model", default="small", help="faster-whisper model size (tiny/small/large-v3)")
    subparser.add_argument(
        "--whisper-device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Whisper device for initial load alignment (default: auto)",
    )
    subparser.add_argument("--language", default=None, help="Optional ISO language code for Whisper alignment (e.g. en)")
    subparser.add_argument("--whisperx", action="store_true", help="Refine timestamps with optional whisperx")
    subparser.add_argument(
        "--aligner",
        choices=["none", "whisperx", "qwen3"],
        default=None,
        help="Optional forced-aligner backend for tighter word boundary snapping: qwen3 (Apache-2.0) or whisperx",
    )
    subparser.add_argument("--auto-download", action="store_true", help="Download missing AuK/Qwen weights automatically")
    subparser.add_argument("--json", action="store_true", help="Print structured JSON summary")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linepatch",
        description="LinePatch: local-first spoken-word & sung-lyric audio surgery workbench powered by AuK.",
    )
    parser.add_argument("--version", action="version", version=f"linepatch {__version__}")

    sub = parser.add_subparsers(dest="command")

    # UI launcher (`linepatch` or `linepatch ui`)
    ui_p = sub.add_parser("ui", help="Launch the LinePatch workbench server and UI (default).")
    ui_p.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Optional media file or .linepatch.zip archive to pre-load in the workbench",
    )
    ui_p.add_argument(
        "--file",
        dest="file_flag",
        default=None,
        help="Optional media file or .linepatch.zip archive path (alias for positional file)",
    )
    ui_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ui_p.add_argument("--port", type=int, default=8450, help="Port number (default: 8450)")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    ui_p.add_argument("--desktop", action="store_true", help="Open inside native pywebview desktop window")

    # Headless batch/CLI patcher
    patch_p = sub.add_parser("patch", help="Run headless word/lyric surgery on a local audio/video file.")
    patch_p.add_argument("input", help="Input .wav, .mp3, .flac, .mp4, or .mkv path")
    patch_p.add_argument("-o", "--output", required=True, help="Output file (.wav, .flac, .mp3, .mp4, .mkv)")
    patch_p.add_argument("--span", default=None, help="Target phrase in transcript (e.g. 'Tuesday')")
    patch_p.add_argument("--occurrence", type=int, default=0, help="0-based match occurrence if phrase repeats")
    patch_p.add_argument("--start-word", type=int, default=None, help="0-based start word index (alternative to --span)")
    patch_p.add_argument("--end-word", type=int, default=None, help="0-based end word index (inclusive)")
    patch_p.add_argument(
        "--task",
        default="replace",
        choices=[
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
        ],
        help="Surgery task to execute",
    )
    patch_p.add_argument("--replace", dest="new_text", default=None, help="Replacement or inserted text")
    patch_p.add_argument("--new-text", dest="new_text_alt", default=None, help="Alias for --replace")
    patch_p.add_argument("--anchor", default=None, help="Anchor word/phrase for insert/remove tasks")
    patch_p.add_argument("--remove-side", choices=["before", "after"], default=None, help="Side relative to --anchor")
    patch_p.add_argument("--pitch", type=int, default=None, help="Pitch shift (+/-1..3 semitones)")
    patch_p.add_argument("--speed", type=float, default=None, help="Speed multiplier (0.5, 0.75, 1.25, 1.5, 2.0)")
    patch_p.add_argument("--volume", type=int, default=None, help="Volume delta (+/-5, 10, 15 dB)")
    patch_p.add_argument("--nonverbal", default="breaths", help="Nonverbal sound (breaths, coughs, laughs, sigh)")
    patch_p.add_argument("--split-long", action="store_true", help="Auto-split spans >24s at pauses and patch sequentially")
    patch_p.add_argument(
        "--overlap-chain",
        action="store_true",
        help="Chain >24s non-content spans with boundary-conditioned overlap-add cosine crossfades",
    )
    patch_p.add_argument(
        "--overlap-sec",
        type=float,
        default=1.5,
        help="Overlap conditioning window in seconds for --overlap-chain (default: 1.5)",
    )
    patch_p.add_argument("--vocal-mode", action="store_true", help="Isolate vocals and remix with original accompaniment")
    patch_p.add_argument("--model", choices=["flash", "base"], default="flash", help="AuK model variant")
    patch_p.add_argument("--takes", type=int, default=2, action=_ExplicitStoreAction, help="Number of candidate seeds to generate & rank")
    patch_p.add_argument("--take", type=int, default=None, help="1-based candidate index override (`#1`, `#2`, ...) before export (default: top-ranked winner)")
    patch_p.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit RNG seeds for candidate takes")
    patch_p.add_argument(
        "--natural-duration",
        action="store_true",
        help="Allow output duration to ripple instead of preserving exact original timeline duration",
    )
    patch_p.add_argument("--fade-ms", type=float, default=35.0, help="Equal-power crossfade duration in ms")
    patch_p.add_argument("--eq-strength", type=float, default=0.65, help="Spectral/air EQ match strength 0.0..1.0 (default: 0.65)")
    patch_p.add_argument("--start-offset-ms", type=float, default=0.0, help="Trim offset at patch start in ms (default: 0.0)")
    patch_p.add_argument("--end-offset-ms", type=float, default=0.0, help="Trim offset at patch end in ms (default: 0.0)")
    _add_common_runtime_flags(patch_p)

    # Multi-edit JSON batch script runner
    batch_p = sub.add_parser("batch", help="Run a JSON batch script of sequential edits on a media file or archive.")
    batch_p.add_argument("input", help="Input .wav, .mp3, .flac, .mp4, .mkv, or .linepatch.zip path")
    batch_p.add_argument("-s", "--script", required=True, help="JSON file containing a list of edit specs")
    batch_p.add_argument("-o", "--output", default=None, help="Optional output file (.wav, .flac, .mp3, .mp4, .mkv)")
    batch_p.add_argument("--report", default=None, help="Optional Markdown surgery report output path (.md)")
    batch_p.add_argument("--project-out", default=None, help="Optional saved project archive output path (.linepatch.zip)")
    _add_common_runtime_flags(batch_p)

    # Model downloader
    dl_p = sub.add_parser("download", help="Download tencent/AuK-Flash (or AuK Base) and Qwen2.5-Omni-3B.")
    dl_p.add_argument("--variant", choices=["flash", "base"], default="flash", help="AuK variant to cache")
    dl_p.add_argument("--include-base", action="store_true", help="Also download AuK Base alongside Flash")

    # Diagnostics
    sub.add_parser("doctor", help="Check GPU, VRAM, ffmpeg, cached weights, and package health.")
    return parser


def _cmd_patch(args: argparse.Namespace) -> int:
    from linepatch.pipeline import (
        execute_batch_split_edit,
        execute_edit,
        execute_overlap_chained_edit,
        export_session_audio,
        load_project,
        resolve_span_indices,
        select_candidate,
    )

    if args.take is not None and args.take < 1:
        raise ValueError("--take must be >= 1.")

    new_text = args.new_text if args.new_text is not None else args.new_text_alt
    num_takes = (
        args.takes
        if getattr(args, "_takes_explicit", False)
        else (len(args.seeds) if args.seeds else args.takes)
    )
    session = load_project(
        args.input,
        whisper_model=args.whisper_model,
        whisper_device=args.whisper_device,
        language=args.language,
        use_whisperx=args.whisperx,
        aligner=args.aligner,
    )
    s_word, e_word = resolve_span_indices(
        session,
        phrase=args.span,
        occurrence=args.occurrence,
        start_word=args.start_word,
        end_word=args.end_word,
    )
    shared_kwargs = dict(
        start_word_idx=s_word,
        end_word_idx=e_word,
        task=args.task,
        new_text=new_text,
        anchor=args.anchor,
        remove_side=args.remove_side,
        pitch_semitones=args.pitch,
        speed_factor=args.speed,
        volume_db=args.volume,
        nonverbal_target=args.nonverbal,
        vocal_mode=args.vocal_mode,
        model_variant=args.model,
        num_takes=num_takes,
        seeds=args.seeds,
        preserve_duration=not args.natural_duration,
        fade_ms=args.fade_ms,
        eq_strength=args.eq_strength,
        start_offset_ms=args.start_offset_ms,
        end_offset_ms=args.end_offset_ms,
        whisper_model=args.whisper_model,
        use_whisperx=args.whisperx,
        aligner=args.aligner,
        auto_download=args.auto_download,
    )
    if args.overlap_chain:
        record = execute_overlap_chained_edit(
            session,
            overlap_sec=args.overlap_sec,
            **shared_kwargs,
        )
        if args.take is not None:
            record = select_candidate(session, args.take - 1)
        out_path = export_session_audio(session, args.output)
        payload = {
            "output": str(out_path),
            "media_info": session.media_info.to_dict(),
            "edit": record.to_dict(),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            chain_info = (record.overlap_chain or {}).get("active_take", {})
            print(
                f"Overlap-chained {chain_info.get('num_chunks', 1)} chunk(s) "
                f"(all_seams_continuous={chain_info.get('all_seams_continuous', True)}) -> {out_path}"
            )
        return 0
    if args.split_long:
        batch_payload = execute_batch_split_edit(session, **shared_kwargs)
        out_path = export_session_audio(session, args.output)
        payload = {"output": str(out_path), "batch_splits": batch_payload["batch_splits"], "media_info": session.media_info.to_dict()}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Batch-patched {len(batch_payload['batch_splits'])} pause-bounded chunks -> {out_path}")
        return 0

    record = execute_edit(session, **shared_kwargs)
    if args.take is not None:
        record = select_candidate(session, args.take - 1)
    out_path = export_session_audio(session, args.output)
    payload = {
        "output": str(out_path),
        "media_info": session.media_info.to_dict(),
        "edit": record.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        best = record.active_candidate
        print(f"Patched '{record.context.selected_text}' -> '{best.verification.transcribed_target_text}'")
        print(f"Instruction: {record.instruction}")
        print(
            f"Slice: [{record.context.slice_start:.2f}s - {record.context.slice_end:.2f}s] "
            f"({record.context.slice_duration:.2f}s <= 24s)"
        )
        print(
            f"Winner: Take #{best.index + 1} (seed={best.seed}, score={best.verification.overall_score:.3f}, "
            f"target_WER={best.verification.target_wer:.2f}, LUFS={best.metrics.patch_lufs_after:.1f})"
        )
        if record.intensity.shouting_advisory:
            print(f"ADVISORY: {record.intensity.advisory_message}")
        print(f"Saved: {out_path}")
    return 0


def _load_batch_script_json(script_path: str) -> list[dict[str, Any]]:
    path = Path(script_path).expanduser()
    if not path.exists() or not path.is_file():
        raise LinePatchError(f"Batch script file not found: {path}", code="invalid_batch_script")
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise LinePatchError(f"Failed reading batch script '{path}': {exc}", code="invalid_batch_script") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LinePatchError(f"Invalid JSON in batch script '{path}': {exc}", code="invalid_batch_script") from exc
    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        raise LinePatchError(
            "Batch script JSON must be a non-empty array of edit specification objects.",
            code="invalid_batch_script",
        )
    return data


def _cmd_batch(args: argparse.Namespace) -> int:
    from linepatch.pipeline import export_session_audio, load_project
    from linepatch.project_io import execute_batch_script, load_project_archive, save_project_archive

    edits = _load_batch_script_json(args.script)

    input_path = Path(args.input).expanduser()
    if str(input_path).lower().endswith(".zip"):
        session = load_project_archive(input_path)
    else:
        session = load_project(
            args.input,
            whisper_model=args.whisper_model,
            whisper_device=args.whisper_device,
            language=args.language,
            use_whisperx=args.whisperx,
            aligner=args.aligner,
        )

    result = execute_batch_script(
        session,
        edits,
        default_whisper_model=args.whisper_model,
        default_use_whisperx=args.whisperx,
        default_auto_download=args.auto_download,
    )

    out_path = export_session_audio(session, args.output) if args.output else None

    report_path: Path | None = None
    if args.report:
        report_path = Path(args.report).expanduser()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(result["report_markdown"], encoding="utf-8")
        report_path = report_path.resolve()

    project_out_path: Path | None = None
    if args.project_out:
        project_out_path = Path(save_project_archive(session, args.project_out)).resolve()

    payload = {
        "output": str(out_path) if out_path is not None else None,
        "report": str(report_path) if report_path is not None else None,
        "project_out": str(project_out_path) if project_out_path is not None else None,
        "edits_applied": result["edits_applied"],
        "history": result["history"],
        "media_info": session.media_info.to_dict(),
        "report_markdown": result["report_markdown"],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Applied {len(result['edits_applied'])} batch edit(s) to '{session.media_info.filename}'.")
        if out_path is not None:
            print(f"Saved audio: {out_path}")
        if report_path is not None:
            print(f"Saved report: {report_path}")
        if project_out_path is not None:
            print(f"Saved project: {project_out_path}")
    return 0


def _resolve_ui_initial_file(path_value: str) -> Path:
    candidate = Path(path_value).expanduser()
    if str(candidate).lower().endswith(".zip"):
        if not candidate.exists():
            raise MediaLoadError(f"Input file not found: {candidate}", code="file_not_found")
        if not candidate.is_file():
            raise MediaLoadError(f"Input path is not a file: {candidate}", code="not_a_file")
        return candidate.resolve()
    from linepatch.media import validate_media_path

    return validate_media_path(path_value).resolve()


def _cmd_doctor() -> int:
    from linepatch.media import find_ffmpeg_tools
    from linepatch.models import inspect_cached_models, inspect_gpu

    ffmpeg_ok = True
    ffmpeg_err = None
    try:
        ffmpeg_bin, ffprobe_bin = find_ffmpeg_tools()
        ffmpeg_info = {"ok": True, "ffmpeg": ffmpeg_bin, "ffprobe": ffprobe_bin}
    except LinePatchError as exc:
        ffmpeg_ok = False
        ffmpeg_err = str(exc)
        ffmpeg_info = {"ok": False, "error": ffmpeg_err}

    report = {
        "version": __version__,
        "python": sys.version.split()[0],
        "gpu": inspect_gpu(),
        "models": inspect_cached_models(),
        "ffmpeg": ffmpeg_info,
    }
    print(json.dumps(report, indent=2))
    return 0 if ffmpeg_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command in {None, "ui"}:
            from linepatch.server import serve_workbench

            host = getattr(args, "host", "127.0.0.1")
            port = getattr(args, "port", 8450)
            no_browser = getattr(args, "no_browser", False)
            desktop = getattr(args, "desktop", False)
            initial_file = getattr(args, "file", None) or getattr(args, "file_flag", None)
            if initial_file:
                initial_file = _resolve_ui_initial_file(initial_file)
            serve_workbench(
                host=host,
                port=port,
                open_browser=not no_browser,
                desktop_window=desktop,
                initial_file=initial_file,
            )
            return 0
        if args.command == "patch":
            return _cmd_patch(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "download":
            from linepatch.models import download_models

            paths = download_models(variant=args.variant, include_base=args.include_base)
            print(json.dumps({"downloaded": paths}, indent=2))
            return 0
        if args.command == "doctor":
            return _cmd_doctor()
    except LinePatchError as exc:
        print(f"Error [{exc.code}]: {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Hint: {exc.hint}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
