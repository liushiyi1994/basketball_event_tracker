from __future__ import annotations


class DetectorError(RuntimeError):
    """Base exception for detector failures."""


class DetectorInitError(DetectorError):
    """Raised when a configured backend cannot be initialized."""


class DetectorRuntimeError(DetectorError):
    """Raised when a backend fails while running inference or decoding."""


class DetectorSelectionError(DetectorError):
    """Raised when detector configuration is inconsistent or incomplete."""
