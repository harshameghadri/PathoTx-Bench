"""
Pure-stdlib constants shared across PathoTx-Bench CLI and pipeline modules.
"""

from __future__ import annotations

from typing import Tuple

DEEP_MODEL_NAMES: Tuple[str, ...] = (
    "gated_attention_mil",
    "foundation_lora_adapter",
    "patch_gcn_network",
    "edge_aware_transformer",
    "m2ost_transformer",
    "cross_modal_transformer",
)
