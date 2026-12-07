#!/usr/bin/env python3
"""
Build paginated, zero-contamination GDC manifests for multi-tissue validation
(TCGA-LUAD and TCGA-BRCA), pairing Primary Tumor STAR RNA-seq counts with both
Frozen Tissue Slides (TS/BS) and FFPE Diagnostic Slides (DX) for the exact same
patients.
"""

import argparse
import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
MANIFEST_COLUMNS = ["id", "filename", "md5", "size", "state"]
DEFAULT_FIELDS = (
    "file_id,file_name,file_size,md5sum,state,experimental_strategy,"
    "cases.submitter_id,cases.samples.submitter_id,cases.samples.sample_type"
)


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-ManifestBuilder")


def post_gdc_files_query(payload: Dict, timeout: int = 30) -> Dict:
    """Execute a single POST request against the GDC files API."""
    req = urllib.request.Request(
        GDC_FILES_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_all_gdc_hits(
    project_id: str,
    data_type: str,
    experimental_strategy: str,
    page_size: int = 2000,
    query_fn: Callable[[Dict], Dict] = post_gdc_files_query,
) -> List[Dict]:
    """Paginate through GDC data.hits until all open-access records are retrieved."""
    all_hits: List[Dict] = []
    offset = 0
    total: Optional[int] = None

    while total is None or offset < total:
        payload = {
            "filters": {
                "op": "and",
                "content": [
                    {"op": "=", "content": {"field": "cases.project.project_id", "value": project_id}},
                    {"op": "=", "content": {"field": "data_type", "value": data_type}},
                    {"op": "=", "content": {"field": "experimental_strategy", "value": experimental_strategy}},
                    {"op": "=", "content": {"field": "access", "value": "open"}},
                ],
            },
            "fields": DEFAULT_FIELDS,
            "format": "JSON",
            "from": offset,
            "size": page_size,
        }
        resp = query_fn(payload)
        data = resp.get("data", {})
        hits = data.get("hits", [])
        pagination = data.get("pagination", {})
        if total is None:
            total = int(pagination.get("total", len(hits)))
        if not hits:
            break
        all_hits.extend(hits)
        offset += len(hits)
        if len(hits) < page_size and offset >= total:
            break

    return all_hits


def _extract_sample_prefix_from_filename(file_name: str) -> Optional[str]:
    match = re.match(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-[0-9]{2}[A-Z])", str(file_name).upper())
    return match.group(1) if match else None


def extract_gdc_file_records(
    hits: Sequence[Dict],
    expected_strategy: str,
    required_suffix: str,
    target_sample_type: str = "Primary Tumor",
) -> List[Dict]:
    """Parse authentic GDC data.hits into validated per-file records for target_sample_type."""
    records: List[Dict] = []
    seen_file_ids = set()

    for hit in hits:
        if hit.get("experimental_strategy") != expected_strategy:
            continue
        file_id = str(hit.get("file_id") or hit.get("id") or "").strip()
        file_name = str(hit.get("file_name") or "").strip()
        md5sum = str(hit.get("md5sum") or "").strip()
        file_size = hit.get("file_size")
        state = str(hit.get("state") or "released").strip()

        if not file_id or not file_name or not md5sum or file_size is None:
            continue
        if not file_name.endswith(required_suffix):
            continue
        if file_id in seen_file_ids:
            continue

        cases = hit.get("cases") or []
        if not cases:
            continue
        case = cases[0]
        patient_barcode = str(case.get("submitter_id") or "").strip().upper()
        if not patient_barcode.startswith("TCGA-"):
            continue

        samples = case.get("samples") or []
        matching_samples = [
            s for s in samples if s.get("sample_type") == target_sample_type
        ]
        if not matching_samples:
            continue

        fn_sample_prefix = _extract_sample_prefix_from_filename(file_name)
        chosen_sample = matching_samples[0]
        if fn_sample_prefix is not None:
            exact = [
                s for s in matching_samples
                if str(s.get("submitter_id") or "").upper() == fn_sample_prefix
            ]
            if not exact:
                # Reject slides whose filename barcode disagrees with Primary Tumor sample tags
                continue
            chosen_sample = exact[0]
        elif len(matching_samples) != len(samples):
            # File has no sample barcode in filename (e.g. RNA TSV) and mixed sample types
            continue

        sample_barcode = str(chosen_sample.get("submitter_id") or fn_sample_prefix or patient_barcode).upper()
        parts = patient_barcode.split("-")
        tss_code = parts[1] if len(parts) >= 2 else "UNKNOWN"

        seen_file_ids.add(file_id)
        records.append({
            "file_id": file_id,
            "file_name": file_name,
            "md5": md5sum,
            "size": int(file_size),
            "state": state,
            "patient_barcode": patient_barcode,
            "tss_code": tss_code,
            "sample_barcode": sample_barcode,
            "sample_type": target_sample_type,
        })

    return records


def _allocate_stratified_counts(group_sizes: Dict[str, int], n_total: int) -> Dict[str, int]:
    """Proportional largest-remainder allocation across TSS strata summing to n_total."""
    total_avail = sum(group_sizes.values())
    if n_total >= total_avail:
        return dict(group_sizes)

    raw = {k: (v * n_total) / total_avail for k, v in group_sizes.items()}
    alloc = {k: int(np.floor(val)) for k, val in raw.items()}
    remainder = n_total - sum(alloc.values())
    if remainder > 0:
        ranked = sorted(
            group_sizes.keys(),
            key=lambda k: (-(raw[k] - alloc[k]), -group_sizes[k], k),
        )
        for k in ranked[:remainder]:
            if alloc[k] < group_sizes[k]:
                alloc[k] += 1
    return alloc


def select_matched_cohort_records(
    rna_records: Sequence[Dict],
    frozen_records: Sequence[Dict],
    ffpe_records: Sequence[Dict],
    n_patients: int = 200,
    seed: int = 42,
) -> List[Dict]:
    """
    Pair patients having all 3 modalities (RNA-Seq + Frozen TS/BS + FFPE DX)
    for the target sample type and deterministically sample n_patients stratified by TSS.
    """
    def _group_by_patient(recs: Sequence[Dict]) -> Dict[str, List[Dict]]:
        grouped: Dict[str, List[Dict]] = {}
        for r in recs:
            grouped.setdefault(r["patient_barcode"], []).append(r)
        return grouped

    rna_by_pt = _group_by_patient(rna_records)
    frozen_by_pt = _group_by_patient(frozen_records)
    ffpe_by_pt = _group_by_patient(ffpe_records)

    eligible_pts = sorted(set(rna_by_pt) & set(frozen_by_pt) & set(ffpe_by_pt))
    paired_all: List[Dict] = []
    for pt in eligible_pts:
        rna_chosen = sorted(rna_by_pt[pt], key=lambda r: (r["sample_barcode"], r["file_name"]))[0]
        frozen_chosen = sorted(
            frozen_by_pt[pt],
            key=lambda r: (
                0 if r["sample_barcode"] == rna_chosen["sample_barcode"] else 1,
                r["file_name"],
            ),
        )[0]
        ffpe_chosen = sorted(
            ffpe_by_pt[pt],
            key=lambda r: (0 if "-DX1." in r["file_name"].upper() else 1, r["file_name"]),
        )[0]

        paired_all.append({
            "patient_barcode": pt,
            "tss_code": rna_chosen["tss_code"],
            "sample_type": rna_chosen["sample_type"],
            "rna_uuid": rna_chosen["file_id"],
            "rna_filename": rna_chosen["file_name"],
            "rna_md5": rna_chosen["md5"],
            "rna_size": int(rna_chosen["size"]),
            "rna_state": rna_chosen["state"],
            "rna_sample_barcode": rna_chosen["sample_barcode"],
            "frozen_wsi_uuid": frozen_chosen["file_id"],
            "frozen_wsi_filename": frozen_chosen["file_name"],
            "frozen_wsi_md5": frozen_chosen["md5"],
            "frozen_wsi_size": int(frozen_chosen["size"]),
            "frozen_wsi_state": frozen_chosen["state"],
            "frozen_sample_barcode": frozen_chosen["sample_barcode"],
            "ffpe_wsi_uuid": ffpe_chosen["file_id"],
            "ffpe_wsi_filename": ffpe_chosen["file_name"],
            "ffpe_wsi_md5": ffpe_chosen["md5"],
            "ffpe_wsi_size": int(ffpe_chosen["size"]),
            "ffpe_wsi_state": ffpe_chosen["state"],
            "ffpe_sample_barcode": ffpe_chosen["sample_barcode"],
        })

    if len(paired_all) <= n_patients:
        return paired_all

    by_tss: Dict[str, List[Dict]] = {}
    for rec in paired_all:
        by_tss.setdefault(rec["tss_code"], []).append(rec)

    alloc = _allocate_stratified_counts({k: len(v) for k, v in by_tss.items()}, n_patients)
    rng = np.random.default_rng(seed)
    sampled: List[Dict] = []
    for tss in sorted(by_tss.keys()):
        k_take = alloc[tss]
        if k_take == 0:
            continue
        items = by_tss[tss]
        chosen_idx = sorted(rng.choice(len(items), size=k_take, replace=False).tolist())
        for idx in chosen_idx:
            sampled.append(items[idx])

    return sorted(sampled, key=lambda r: r["patient_barcode"])


def write_gdc_manifest(records: Sequence[Dict], out_path: Path) -> None:
    """Write a standard 5-column gdc-client manifest TSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    df.to_csv(out_path, sep="\t", index=False)


def build_project_manifests(
    project_id: str,
    out_dir: Path,
    n_patients: int = 200,
    seed: int = 42,
    logger: Optional[logging.Logger] = None,
) -> Dict:
    """Query GDC, select matched Primary Tumor cohort, and write manifests + paired CSV."""
    slug = project_id.lower().replace("-", "_")
    if logger:
        logger.info(f"Querying GDC open-access files for {project_id}...")

    rna_hits = fetch_all_gdc_hits(project_id, "Gene Expression Quantification", "RNA-Seq")
    frozen_hits = fetch_all_gdc_hits(project_id, "Slide Image", "Tissue Slide")
    ffpe_hits = fetch_all_gdc_hits(project_id, "Slide Image", "Diagnostic Slide")

    rna_recs = extract_gdc_file_records(
        rna_hits, "RNA-Seq", ".rna_seq.augmented_star_gene_counts.tsv", "Primary Tumor"
    )
    frozen_recs = extract_gdc_file_records(frozen_hits, "Tissue Slide", ".svs", "Primary Tumor")
    ffpe_recs = extract_gdc_file_records(ffpe_hits, "Diagnostic Slide", ".svs", "Primary Tumor")

    selected = select_matched_cohort_records(
        rna_recs, frozen_recs, ffpe_recs, n_patients=n_patients, seed=seed
    )

    frozen_rna_manifest_rows: List[Dict] = []
    ffpe_manifest_rows: List[Dict] = []
    for rec in selected:
        frozen_rna_manifest_rows.append({
            "id": rec["rna_uuid"],
            "filename": rec["rna_filename"],
            "md5": rec["rna_md5"],
            "size": rec["rna_size"],
            "state": rec["rna_state"],
        })
        frozen_rna_manifest_rows.append({
            "id": rec["frozen_wsi_uuid"],
            "filename": rec["frozen_wsi_filename"],
            "md5": rec["frozen_wsi_md5"],
            "size": rec["frozen_wsi_size"],
            "state": rec["frozen_wsi_state"],
        })
        ffpe_manifest_rows.append({
            "id": rec["ffpe_wsi_uuid"],
            "filename": rec["ffpe_wsi_filename"],
            "md5": rec["ffpe_wsi_md5"],
            "size": rec["ffpe_wsi_size"],
            "state": rec["ffpe_wsi_state"],
        })

    frozen_manifest_path = out_dir / f"{slug}_frozen_rna_{len(selected)}pt.txt"
    ffpe_manifest_path = out_dir / f"{slug}_ffpe_dx_{len(selected)}pt.txt"
    paired_csv_path = out_dir / f"{slug}_paired_{len(selected)}pt.csv"

    write_gdc_manifest(frozen_rna_manifest_rows, frozen_manifest_path)
    write_gdc_manifest(ffpe_manifest_rows, ffpe_manifest_path)
    pd.DataFrame(selected).to_csv(paired_csv_path, index=False)

    frozen_gb = sum(r["size"] for r in frozen_rna_manifest_rows) / 1e9
    ffpe_gb = sum(r["size"] for r in ffpe_manifest_rows) / 1e9
    summary = {
        "project_id": project_id,
        "sample_type": "Primary Tumor",
        "n_eligible_patients_all_3_modalities": len(
            set(r["patient_barcode"] for r in rna_recs)
            & set(r["patient_barcode"] for r in frozen_recs)
            & set(r["patient_barcode"] for r in ffpe_recs)
        ),
        "n_selected_patients": len(selected),
        "n_unique_tss": len(set(r["tss_code"] for r in selected)),
        "frozen_rna_manifest": str(frozen_manifest_path),
        "frozen_rna_file_count": len(frozen_rna_manifest_rows),
        "frozen_rna_total_gb": round(frozen_gb, 2),
        "ffpe_dx_manifest": str(ffpe_manifest_path),
        "ffpe_dx_file_count": len(ffpe_manifest_rows),
        "ffpe_dx_total_gb": round(ffpe_gb, 2),
        "paired_metadata_csv": str(paired_csv_path),
    }
    if logger:
        logger.info(
            f"{project_id}: selected {summary['n_selected_patients']}/"
            f"{summary['n_eligible_patients_all_3_modalities']} eligible patients "
            f"({summary['n_unique_tss']} TSS sites) | "
            f"Frozen+RNA={summary['frozen_rna_file_count']} files ({summary['frozen_rna_total_gb']:.2f} GB) | "
            f"FFPE-DX={summary['ffpe_dx_file_count']} files ({summary['ffpe_dx_total_gb']:.2f} GB)"
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build GDC manifests for TCGA-LUAD and TCGA-BRCA")
    parser.add_argument("--projects", nargs="+", default=["TCGA-LUAD", "TCGA-BRCA"])
    parser.add_argument("--n-patients", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "manifests"),
        help="Output directory for manifests and paired metadata CSVs",
    )
    args = parser.parse_args()

    logger = setup_logging()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for proj in args.projects:
        summaries[proj] = build_project_manifests(
            proj, out_dir=out_dir, n_patients=args.n_patients, seed=args.seed, logger=logger
        )

    summary_path = out_dir / "multitissue_manifest_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summaries, f, indent=2)
    logger.info(f"Saved multi-tissue manifest summary to {summary_path}")


if __name__ == "__main__":
    main()
