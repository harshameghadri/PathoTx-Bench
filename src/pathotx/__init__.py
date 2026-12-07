"""
PathoTx-Bench: Modular, tissue-agnostic histopathology-to-transcriptomics benchmarking package.
"""

from __future__ import annotations

from typing import Any

__version__ = "1.0.0"
__author__ = "Sri Harsha Meghadri"

_CONFIG_EXPORTS = frozenset(
    {
        "BenchmarkConfig",
        "PanelConfig",
        "QCConfig",
        "TrainConfig",
        "load_benchmark_config",
        "load_panel_presets",
        "load_qc_presets",
        "resolve_qc_config",
    }
)

__all__ = [*sorted(_CONFIG_EXPORTS), "__version__", "__author__"]


def __getattr__(name: str) -> Any:
    """Lazily load configuration helpers so lightweight CLI invocations remain dependency-free."""
    if name in _CONFIG_EXPORTS:
        from pathotx import config

        return getattr(config, name)
    raise AttributeError(f"module 'pathotx' has no attribute {name!r}")
