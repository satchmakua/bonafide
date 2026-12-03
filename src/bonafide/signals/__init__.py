"""Signal adapters — the plug-in detectors behind the ``Signal`` port (DESIGN.md §5, §6.1).

Each adapter turns one kind of observation into ``Evidence``: C2PA provenance
(``provenance``), the zero-shot text detectors Binoculars and Fast-DetectGPT (``zeroshot``),
and the SynthID-Text watermark reader (``synthid``). Adapters that need an optional extra
import it lazily, so this package imports with the core dependencies alone.
"""

from __future__ import annotations

from .base import Signal, SignalRegistry, not_applicable

__all__ = ["Signal", "SignalRegistry", "not_applicable"]
