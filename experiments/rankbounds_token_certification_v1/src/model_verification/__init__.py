"""Read-only authoritative-model verification utilities."""

from .gguf_model_verifier import (
    EXPECTED_MODEL_SHA256,
    GGUFError,
    GeometryExpectations,
    build_verification_report,
    parse_gguf_index,
    stream_sha256,
    verify_model_geometry,
)

__all__ = [
    "EXPECTED_MODEL_SHA256",
    "GGUFError",
    "GeometryExpectations",
    "build_verification_report",
    "parse_gguf_index",
    "stream_sha256",
    "verify_model_geometry",
]
