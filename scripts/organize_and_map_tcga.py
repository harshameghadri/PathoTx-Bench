#!/usr/bin/env python3
"""
Organize downloaded TCGA whole-slide images and RNA-seq counts.
Creates symlinks into data/wsi and data/expression without duplicating disk space,
and generates structured mapping CSVs.
"""

import os
import re
import json
import pandas as pd
from pathlib import Path

def main():
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = Path(os.environ.get("PATHOTX_DATA_ROOT", "./data/raw")) / "tcga_coad_raw"
    base_dir = project_root / "data"
    wsi_dest = base_dir / "wsi"
    expr_dest = base_dir / "expression"
    map_dest = base_dir / "mappings"

    wsi_dest.mkdir(parents=True, exist_ok=True)
    expr_dest.mkdir(parents=True, exist_ok=True)
    map_dest.mkdir(parents=True, exist_ok=True)

    print("🔍 Scanning raw files in:", raw_dir)
    svs_files = list(raw_dir.glob("*/*.svs"))
    tsv_files = list(raw_dir.glob("*/*.rna_seq.*.tsv"))
    print(f"Found {len(svs_files)} WSIs and {len(tsv_files)} RNA-seq count files on disk.")

    # Link WSIs
    wsi_records = []
    for svs in svs_files:
        fname = svs.name
        uuid = svs.parent.name
        link_path = wsi_dest / fname
        if not link_path.exists() and not link_path.is_symlink():
            os.symlink(str(svs.resolve()), str(link_path))
        
        # TCGA barcode extraction: TCGA-XX-XXXX-YY...
        match = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-([0-9]{2}[A-Z])", fname)
        if match:
            patient = match.group(1)
            sample_type = match.group(2)
        else:
            patient = "UNKNOWN"
            sample_type = "UNKNOWN"
            
        wsi_records.append({
            "uuid": uuid,
            "filename": fname,
            "patient_barcode": patient,
            "sample_type": sample_type,
            "file_size": svs.stat().st_size,
            "file_type": "wsi",
            "path": str(link_path.relative_to(project_root))
        })

    # Link Expression
    expr_records = []
    for tsv in tsv_files:
        fname = tsv.name
        uuid = tsv.parent.name
        link_path = expr_dest / fname
        if not link_path.exists() and not link_path.is_symlink():
            os.symlink(str(tsv.resolve()), str(link_path))
        
        expr_records.append({
            "uuid": uuid,
            "filename": fname,
            "file_size": tsv.stat().st_size,
            "file_type": "expression",
            "path": str(link_path.relative_to(project_root))
        })

    df_wsi = pd.DataFrame(wsi_records)
    df_expr = pd.DataFrame(expr_records)

    df_wsi.to_csv(map_dest / "all_downloaded_wsi.csv", index=False)
    df_expr.to_csv(map_dest / "all_downloaded_expression.csv", index=False)

    print(f"✅ Created symlinks:")
    print(f"   WSI directory: {len(list(wsi_dest.glob('*.svs')))} slides")
    print(f"   Expression directory: {len(list(expr_dest.glob('*.tsv')))} files")
    print(f"   Unique patient barcodes for WSIs: {df_wsi['patient_barcode'].nunique()}")

if __name__ == "__main__":
    main()
