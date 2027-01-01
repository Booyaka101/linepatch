"""FastAPI REST server and static React workbench host."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from linepatch import __version__
from linepatch.align import inspect_aligners
from linepatch.auk_bridge import DEFAULT_CHAIN_OVERLAP_SEC, EditTask
from linepatch.exceptions import LinePatchError
from linepatch.media import (
    clamp_time_window,
    compute_spectrogram_data,
    find_ffmpeg_tools,
    validate_media_or_archive_path,
)
from linepatch.models import (
    ModelVariant,
    get_download_state,
    inspect_cached_models,
    inspect_gpu,
    start_background_download,
)
from linepatch.pipeline import (
    ProjectSession,
    ProjectStore,
    commit_pending_edit,
    discard_pending_edit,
    execute_batch_split_edit,
    execute_edit,
    execute_overlap_chained_edit,
    export_session_audio,
    load_project,
    preview_edit_plan,
    redo_last_edit,
    resplice_pending_edit,
    select_candidate,
    undo_last_commit,
)
from linepatch.project_io import (
    build_patch_report_markdown,
    load_project_archive,
    save_project_archive,
)


logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
LOOPBACK_ORIGIN_REGEX = r"^http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"


class LoadPathRequest(BaseModel):
    path: str
    whisper_model: str = "small"
    whisper_device: str = "auto"
    language: str | None = None
    use_whisperx: bool = False
    aligner: str | None = None


class EditRequest(BaseModel):
    project_id: str
    start_word_idx: int = Field(ge=0)
    end_word_idx: int = Field(ge=0)
    task: EditTask
    new_text: str | None = None
    anchor: str | None = None
    remove_side: str | None = None
    pitch_semitones: int | None = None
    speed_factor: float | None = None
    volume_db: int | None = None
    nonverbal_target: str | None = None
    vocal_mode: bool = False
    model_variant: ModelVariant = "flash"
    num_takes: int = Field(default=2, ge=1, le=4)
    seeds: list[int] | None = None
    preserve_duration: bool = True
    fade_ms: float = Field(default=35.0, ge=5.0, le=200.0)
    eq_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    start_offset_ms: float = Field(default=0.0, ge=-80.0, le=80.0)
    end_offset_ms: float = Field(default=0.0, ge=-80.0, le=80.0)
    whisper_model: str = "small"
    use_whisperx: bool = False
    aligner: str | None = None
    overlap_sec: float = Field(default=DEFAULT_CHAIN_OVERLAP_SEC, ge=0.25, le=8.0)


class AuditionRequest(BaseModel):
    project_id: str
    candidate_index: int = Field(ge=0)


class RespliceRequest(BaseModel):
    project_id: str
    candidate_index: int | None = Field(default=None, ge=0)
    start_offset_ms: float = Field(default=0.0, ge=-80.0, le=80.0)
    end_offset_ms: float = Field(default=0.0, ge=-80.0, le=80.0)
    fade_ms: float = Field(default=35.0, ge=5.0, le=200.0)
    eq_strength: float = Field(default=0.65, ge=0.0, le=1.0)


class CommitRequest(BaseModel):
    project_id: str
    realign: bool = False
    whisper_model: str = "small"
    use_whisperx: bool = False
    aligner: str | None = None
    overlap_sec: float = Field(default=DEFAULT_CHAIN_OVERLAP_SEC, ge=0.25, le=8.0)


class ExportRequest(BaseModel):
    project_id: str
    output_path: str | None = None
    format: Literal["wav", "flac", "mp3", "mp4", "mkv"] = "wav"


class DownloadRequest(BaseModel):
    variant: ModelVariant = "flash"
    include_base: bool = False


class SaveProjectRequest(BaseModel):
    project_id: str
    output_path: str | None = None


class OpenProjectRequest(BaseModel):
    path: str


def _resolve_audio_variant(session: ProjectSession, variant: str) -> np.ndarray:
    """Resolve an audio variant identifier (`original`, `working`, `patched`, `candidate-N`)."""
    if variant == "original":
        return session.original_audio
    if variant == "working":
        return session.working_audio
    if variant == "patched":
        return session.active_patched_audio
    if variant.startswith("candidate-"):
        try:
            idx = int(variant.split("-", 1)[1])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid candidate variant '{variant}'.") from exc
        if session.current_edit is None:
            raise HTTPException(status_code=404, detail="No active edit candidates.")
        cand = next((c for c in session.current_edit.candidates if c.index == idx), None)
        if cand is None:
            raise HTTPException(status_code=404, detail=f"Candidate {idx} not found.")
        return cand.patched_audio
    raise HTTPException(status_code=400, detail=f"Unknown audio variant '{variant}'.")


def _register_session(store: ProjectStore, session: ProjectSession) -> dict[str, Any]:
    """Store a session and return its initial load payload."""
    store.create_session(session)
    return session.to_load_payload()


def _project_stem(session: ProjectSession) -> str:
    stem = Path(session.media_info.filename).stem.replace('"', "").strip()
    return stem or "project"


def _edit_request_kwargs(
    req: EditRequest,
    *,
    include_execution: bool = False,
    include_overlap: bool = False,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "start_word_idx": req.start_word_idx,
        "end_word_idx": req.end_word_idx,
        "task": req.task,
        "new_text": req.new_text,
        "anchor": req.anchor,
        "remove_side": req.remove_side,
        "pitch_semitones": req.pitch_semitones,
        "speed_factor": req.speed_factor,
        "volume_db": req.volume_db,
        "nonverbal_target": req.nonverbal_target,
    }
    if include_execution:
        base.update(
            {
                "vocal_mode": req.vocal_mode,
                "model_variant": req.model_variant,
                "num_takes": req.num_takes,
                "seeds": req.seeds,
                "preserve_duration": req.preserve_duration,
                "fade_ms": req.fade_ms,
                "eq_strength": req.eq_strength,
                "start_offset_ms": req.start_offset_ms,
                "end_offset_ms": req.end_offset_ms,
                "whisper_model": req.whisper_model,
                "use_whisperx": req.use_whisperx,
                "aligner": req.aligner,
            }
        )
    if include_overlap:
        base["overlap_sec"] = req.overlap_sec
    return base


def _edit_response(record: Any) -> dict[str, Any]:
    return {
        "edit": record.to_dict(),
        "patched_peaks": record.active_candidate.peaks,
    }


def create_app(
    store: ProjectStore | None = None,
    initial_file: str | Path | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(fastapi_app: FastAPI):
        try:
            yield
        finally:
            for tmp_path in list(getattr(fastapi_app.state, "temp_uploads", [])):
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass
            fastapi_app.state.temp_uploads.clear()

    app = FastAPI(title="LinePatch", version=__version__, lifespan=_lifespan)
    app.state.store = store or ProjectStore()
    app.state.temp_uploads = []
    app.state.initial_file = str(Path(initial_file).expanduser().resolve()) if initial_file else None

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOOPBACK_ORIGIN_REGEX,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(LinePatchError)
    async def _linepatch_exc_handler(_req: Request, exc: LinePatchError):
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(KeyError)
    async def _key_exc_handler(_req: Request, exc: KeyError):
        return JSONResponse(status_code=404, content={"error": str(exc), "code": "not_found"})

    @app.exception_handler(ValueError)
    async def _value_exc_handler(_req: Request, exc: ValueError):
        return JSONResponse(status_code=400, content={"error": str(exc), "code": "invalid_input"})

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        ffmpeg_ok = True
        ffmpeg_msg = "ok"
        try:
            find_ffmpeg_tools()
        except LinePatchError as exc:
            ffmpeg_ok = False
            ffmpeg_msg = str(exc)

        return {
            "version": __version__,
            "gpu": inspect_gpu(),
            "models": inspect_cached_models(),
            "aligners": inspect_aligners(),
            "download": get_download_state(),
            "ffmpeg_ok": ffmpeg_ok,
            "ffmpeg_message": ffmpeg_msg,
            "initial_file": app.state.initial_file,
        }

    @app.post("/api/models/download")
    def models_download(req: DownloadRequest) -> dict[str, Any]:
        return start_background_download(variant=req.variant, include_base=req.include_base)

    @app.get("/api/models/status")
    def models_status() -> dict[str, Any]:
        return {"models": inspect_cached_models(), "download": get_download_state()}

    @app.post("/api/load")
    def load_from_path(req: LoadPathRequest) -> dict[str, Any]:
        session = load_project(
            req.path,
            whisper_model=req.whisper_model,
            whisper_device=req.whisper_device,
            language=req.language,
            use_whisperx=req.use_whisperx,
            aligner=req.aligner,
        )
        return _register_session(app.state.store, session)

    @app.post("/api/load-upload")
    async def load_from_upload(
        file: UploadFile = File(...),
        whisper_model: str = Form("small"),
        whisper_device: str = Form("auto"),
        language: str | None = Form(None),
        use_whisperx: bool = Form(False),
        aligner: str | None = Form(None),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.wav").name
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(prefix="linepatch_up_", suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                tmp.write(chunk)
        app.state.temp_uploads.append(tmp_path)
        session = load_project(
            tmp_path,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            language=language or None,
            use_whisperx=use_whisperx,
            aligner=aligner or None,
        )
        return _register_session(app.state.store, session)

    @app.post("/api/preview-slice")
    def preview_slice(req: EditRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        return preview_edit_plan(session, **_edit_request_kwargs(req))

    @app.post("/api/edit")
    def run_edit(req: EditRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        record = execute_edit(session, **_edit_request_kwargs(req, include_execution=True))
        return _edit_response(record)

    @app.post("/api/edit-split")
    def run_edit_split(req: EditRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        return execute_batch_split_edit(session, **_edit_request_kwargs(req, include_execution=True))

    @app.post("/api/edit-overlap-chain")
    def run_edit_overlap_chain(req: EditRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        record = execute_overlap_chained_edit(
            session,
            **_edit_request_kwargs(req, include_execution=True, include_overlap=True),
        )
        return _edit_response(record)

    @app.post("/api/resplice")
    def resplice(req: RespliceRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        record = resplice_pending_edit(
            session,
            candidate_index=req.candidate_index,
            start_offset_ms=req.start_offset_ms,
            end_offset_ms=req.end_offset_ms,
            fade_ms=req.fade_ms,
            eq_strength=req.eq_strength,
        )
        return {
            "edit": record.to_dict(),
            "patched_peaks": record.active_candidate.peaks,
        }

    @app.post("/api/audition")
    def audition(req: AuditionRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        record = select_candidate(session, req.candidate_index)
        return {
            "edit": record.to_dict(),
            "patched_peaks": record.active_candidate.peaks,
        }

    @app.post("/api/commit")
    def commit(req: CommitRequest) -> dict[str, Any]:
        session = app.state.store.get(req.project_id)
        return commit_pending_edit(
            session,
            realign=req.realign,
            whisper_model=req.whisper_model,
            use_whisperx=req.use_whisperx,
            aligner=req.aligner,
        )

    @app.post("/api/undo/{project_id}")
    def undo(project_id: str) -> dict[str, Any]:
        session = app.state.store.get(project_id)
        return undo_last_commit(session)

    @app.post("/api/redo/{project_id}")
    def redo(project_id: str) -> dict[str, Any]:
        session = app.state.store.get(project_id)
        return redo_last_edit(session)

    @app.post("/api/discard/{project_id}")
    def discard(project_id: str) -> dict[str, Any]:
        session = app.state.store.get(project_id)
        return discard_pending_edit(session)

    @app.get("/api/audio/{project_id}/{variant}")
    def stream_audio(project_id: str, variant: str, request: Request):
        session = app.state.store.get(project_id)
        audio = _resolve_audio_variant(session, variant)

        wav_bytes = session.get_cached_wav(variant, audio, session.sample_rate)
        total_len = len(wav_bytes)
        range_header = request.headers.get("range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header.split("=", 1)[1].split(",")[0].strip()
            start_s, end_s = spec.split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total_len - 1
            start = max(0, min(start, total_len - 1))
            end = max(start, min(end, total_len - 1))
            chunk = wav_bytes[start : end + 1]
            return Response(
                content=chunk,
                status_code=206,
                media_type="audio/wav",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{total_len}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(len(chunk)),
                },
            )
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total_len)},
        )

    @app.get("/api/spectrogram/{project_id}/{variant}")
    def get_spectrogram(
        project_id: str,
        variant: str,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        max_cols: int = 480,
        n_bins: int = 72,
    ):
        session = app.state.store.get(project_id)
        audio = _resolve_audio_variant(session, variant)
        num_samples = int(audio.shape[-1]) if audio.ndim > 0 else 0
        s, e, _ = clamp_time_window(num_samples, session.sample_rate, start_sec, end_sec)
        cols_clamped = max(64, min(1024, int(max_cols)))
        bins_clamped = max(24, min(128, int(n_bins)))
        cache_key = (f"spec:{s:.4f}:{e:.4f}:{cols_clamped}:{bins_clamped}:{variant}", id(audio))

        def _build_spectrogram() -> bytes:
            spec = compute_spectrogram_data(
                audio,
                session.sample_rate,
                start_sec=s,
                end_sec=e,
                max_cols=cols_clamped,
                n_bins=bins_clamped,
            )
            return json.dumps(spec, separators=(",", ":")).encode("utf-8")

        payload_bytes = session.get_cached_spectrogram(cache_key, _build_spectrogram)
        return Response(content=payload_bytes, media_type="application/json")

    @app.post("/api/project/save")
    def save_project(req: SaveProjectRequest):
        session = app.state.store.get(req.project_id)
        output_path = req.output_path if (req.output_path and req.output_path.strip()) else None
        result = save_project_archive(session, output_path)
        if output_path is not None:
            saved = Path(result)
            return {"saved_path": str(saved), "size_bytes": saved.stat().st_size}
        stem = _project_stem(session)
        return Response(
            content=result,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}.linepatch.zip"'},
        )

    @app.post("/api/project/open")
    def open_project(req: OpenProjectRequest) -> dict[str, Any]:
        return _register_session(app.state.store, load_project_archive(req.path))

    @app.post("/api/project/open-upload")
    async def open_project_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise ValueError("Uploaded project archive is empty.")
        return _register_session(app.state.store, load_project_archive(raw))

    @app.get("/api/project/{project_id}/report")
    def project_report(project_id: str) -> dict[str, Any]:
        session = app.state.store.get(project_id)
        stem = _project_stem(session)
        return {
            "filename": f"{stem}_patch_report.md",
            "markdown": build_patch_report_markdown(session),
            "history": session.history,
        }

    @app.post("/api/export")
    def export_audio(req: ExportRequest):
        session = app.state.store.get(req.project_id)
        if req.output_path:
            out_path = export_session_audio(session, req.output_path)
            return {
                "exported_path": str(out_path),
                "size_bytes": out_path.stat().st_size,
                "format": out_path.suffix.lstrip("."),
            }

        stem = _project_stem(session)
        ext = f".{req.format}"
        with tempfile.NamedTemporaryFile(prefix=f"{stem}_patched_", suffix=ext, delete=False) as tmp:
            tmp_out = Path(tmp.name)
        try:
            export_session_audio(session, tmp_out)
        except Exception:
            tmp_out.unlink(missing_ok=True)
            raise
        return FileResponse(
            path=str(tmp_out),
            filename=f"{stem}_patched{ext}",
            media_type="application/octet-stream",
            background=BackgroundTask(tmp_out.unlink, missing_ok=True),
        )

    static_root = STATIC_DIR.resolve()
    if static_root.is_dir() and (static_root / "index.html").is_file():
        assets_dir = static_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            if full_path:
                candidate = (static_root / full_path).resolve()
                if not candidate.is_relative_to(static_root):
                    raise HTTPException(status_code=404, detail="Not found.")
                if candidate.is_file():
                    return FileResponse(str(candidate))
            return FileResponse(str(static_root / "index.html"))

    return app


def _install_windows_loop_noise_filter() -> None:
    """Suppress Windows ProactorEventLoop ConnectionResetError tracebacks on cancelled range seeks."""
    if sys.platform != "win32":
        return
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass


def serve_workbench(
    *,
    host: str = "127.0.0.1",
    port: int = 8450,
    open_browser: bool = True,
    desktop_window: bool = False,
    initial_file: str | Path | None = None,
) -> None:
    """Start the FastAPI workbench server and open the browser or pywebview window."""
    import threading
    import webbrowser
    import uvicorn

    if initial_file is not None:
        initial_file = validate_media_or_archive_path(initial_file)

    _install_windows_loop_noise_filter()
    url = f"http://{host}:{port}"
    app = create_app(initial_file=initial_file)

    if desktop_window:
        try:
            import webview

            def _run_server():
                uvicorn.run(app, host=host, port=port, log_level="info")

            threading.Thread(target=_run_server, daemon=True).start()
            webview.create_window("LinePatch Audio Surgery Workbench", url, width=1400, height=900)
            webview.start()
            return
        except ImportError:
            logger.warning("pywebview not installed; falling back to default browser.")

    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=host, port=port, log_level="info")
