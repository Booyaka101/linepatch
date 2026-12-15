"""LinePatch: local-first spoken-word and sung-lyric audio surgery workbench."""

__version__ = "1.0.0"

from linepatch.exceptions import (
    CudaUnavailableError,
    ExportError,
    InsufficientVRAMError,
    LinePatchError,
    MediaLoadError,
    ModelNotReadyError,
    SpanTooLongError,
    TranscriptionError,
    UnsupportedMediaError,
)

__all__ = [
    "__version__",
    "LinePatchError",
    "UnsupportedMediaError",
    "MediaLoadError",
    "TranscriptionError",
    "SpanTooLongError",
    "CudaUnavailableError",
    "InsufficientVRAMError",
    "ModelNotReadyError",
    "ExportError",
]
