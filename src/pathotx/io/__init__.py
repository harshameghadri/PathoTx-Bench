"""
Input/output modules for PathoTx-Bench (samplesheet, expression, WSI, HDF5 bags, importers).
"""

from __future__ import annotations

from pathotx.io.bags import BagData, read_bag, resolve_bag_path, write_bag
from pathotx.io.expression import (
    apply_expression_transform,
    filter_by_biotype,
    load_combined_expression_matrix,
    load_expression_for_samplesheet,
    select_top_variable_genes,
)
from pathotx.io.samplesheet import SamplesheetReport, load_and_validate_samplesheet
from pathotx.io.wsi import (
    WSIReader,
    compute_tissue_mask,
    extract_candidate_coords,
    is_patch_valid,
    resolve_mpp,
    spatial_grid_subsample,
)

__all__ = [
    "BagData",
    "SamplesheetReport",
    "WSIReader",
    "apply_expression_transform",
    "compute_tissue_mask",
    "extract_candidate_coords",
    "filter_by_biotype",
    "is_patch_valid",
    "load_and_validate_samplesheet",
    "load_combined_expression_matrix",
    "load_expression_for_samplesheet",
    "read_bag",
    "resolve_bag_path",
    "resolve_mpp",
    "select_top_variable_genes",
    "spatial_grid_subsample",
    "write_bag",
]
