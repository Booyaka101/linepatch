"""Typed domain errors so CLI and REST endpoints fail loudly without raw tracebacks."""

from __future__ import annotations

from typing import Any


class LinePatchError(Exception):
    """Base error carrying a machine-readable code and user-facing hint."""

    code: str = "linepatch_error"
    status_code: int = 400

    def __init__(self, message: str, *, code: str | None = None, hint: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        self.hint = hint
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": str(self),
            "code": self.code,
        }
        if self.hint:
            payload["hint"] = self.hint
        if self.details:
            payload["details"] = self.details
        return payload


class UnsupportedMediaError(LinePatchError):
    code = "unsupported_media"


class MediaLoadError(LinePatchError):
    code = "media_load_failed"


class TranscriptionError(LinePatchError):
    code = "transcription_failed"
    status_code = 500


class SpanTooLongError(LinePatchError):
    code = "span_too_long"

    def __init__(
        self,
        message: str,
        *,
        span_duration: float,
        max_seconds: float,
        split_suggestions: list[dict[str, Any]],
    ):
        super().__init__(
            message,
            hint="Select a shorter phrase or apply one of the suggested pause-bounded phrase splits.",
            details={
                "span_duration_sec": round(span_duration, 3),
                "max_seconds": max_seconds,
                "split_suggestions": split_suggestions,
            },
        )


class CudaUnavailableError(LinePatchError):
    code = "cuda_unavailable"
    status_code = 503


class InsufficientVRAMError(LinePatchError):
    code = "insufficient_vram"
    status_code = 503


class ModelNotReadyError(LinePatchError):
    code = "model_not_ready"
    status_code = 503


class ExportError(LinePatchError):
    code = "export_failed"
    status_code = 500
