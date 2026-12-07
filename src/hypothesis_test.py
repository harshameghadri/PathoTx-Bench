#!/usr/bin/env python3
"""
Test biological hypotheses (Hypotheses A-E + Checkpoint panel) and curated
pathway subset enrichment (standardized Mann-Whitney U z-statistic) with
trained PathoTx-Bench models.

Supports loading either legacy `predictions.json` directories or Cohort v3
`results/full_cohort_v3/` outputs (`test_predictions.npz` + `*_gene_evaluations.csv`).

Usage:
  python src/hypothesis_test.py --eval-dir results/full_cohort_v3/ --hypothesis all
"""

import argparse
import glob
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, t as student_t

# Add src directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(current_dir.parent) not in sys.path:
    sys.path.insert(0, str(current_dir.parent))

try:
    from utils import benjamini_hochberg_correction, load_config, save_json
except ImportError:
    try:
        from src.utils import benjamini_hochberg_correction, load_config, save_json
    except ImportError:
        print("Error: Could not import required modules. Please run from project root or install package.")
        sys.exit(1)


# Canonical biological hypothesis definitions (Domains A-E + Checkpoint)
BIOLOGICAL_HYPOTHESES: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "Immune Infiltration",
        "config_key": "immune",
        "description": "Immune genes should correlate with lymphocyte-rich regions",
        "genes": ["CD8A", "CD3D", "CD3E", "PTPRC", "CD68", "CD163", "IGKC"],
        "expected_correlation": 0.25,
        "rationale": "Tumors with higher immune infiltration show morphological TILs, plasma cells, and tertiary lymphoid structures",
    },
    "B": {
        "name": "Tumor Proliferation",
        "config_key": "proliferation",
        "description": "Proliferation genes should correlate with mitotic regions",
        "genes": ["MKI67", "PCNA", "TOP2A"],
        "expected_correlation": 0.25,
        "rationale": "MKI67, PCNA, and TOP2A expression tracks nuclear hyperchromasia and mitotic activity",
    },
    "C": {
        "name": "Desmoplastic Stroma",
        "config_key": "stromal",
        "description": "Stromal genes should correlate with desmoplastic regions",
        "genes": ["COL1A1", "ACTA2", "FAP", "VIM"],
        "expected_correlation": 0.20,
        "rationale": "Stromal genes reflect CAFs and dense collagenous extracellular matrix",
    },
    "D": {
        "name": "Angiogenesis / Vasculature",
        "config_key": "angiogenesis",
        "description": "Angiogenesis markers should correlate with microvascular density",
        "genes": ["VEGFA", "CD34", "PECAM1"],
        "expected_correlation": 0.20,
        "rationale": "Endothelial proliferation and perivascular niches are morphologically distinct in H&E",
    },
    "E": {
        "name": "Apoptosis / Cell Death",
        "config_key": "apoptosis",
        "description": "Apoptosis regulators should correlate with pyknosis and necrosis",
        "genes": ["TP53", "BAX", "BCL2"],
        "expected_correlation": 0.15,
        "rationale": "Apoptotic bodies, karyorrhexis, and necrotic tumor cores reflect cell-death pathway activity",
    },
    "Checkpoint": {
        "name": "Immune Checkpoint & Immunotherapy",
        "config_key": "checkpoint",
        "description": "Checkpoint regulators should correlate with immune-evasive tumor margins",
        "genes": ["PDCD1", "CTLA4", "CD274"],
        "expected_correlation": 0.20,
        "rationale": "Exhausted T-cells and PD-L1+ tumor margins localize at inflamed invasive fronts",
    },
}

GENE_CORRELATES: Dict[str, Dict[str, str]] = {
    "CD8A": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "Cytotoxic tumor-infiltrating lymphocytes (TILs)"},
    "CD3D": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "T-cell receptor complexes & tertiary lymphoid structures"},
    "CD3E": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "Peritumoral T-cell aggregates"},
    "PTPRC": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "Pan-leukocyte (CD45) infiltration"},
    "CD68": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "Tumor-associated macrophage clusters"},
    "CD163": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "M2-polarized stromal macrophages"},
    "IGKC": {"domain": "Immune Infiltration", "hypothesis": "A", "correlate": "Plasma cell infiltration & humoral B-cell aggregates"},
    "MKI67": {"domain": "Tumor Proliferation", "hypothesis": "B", "correlate": "Mitotic figures & nuclear hyperchromasia"},
    "PCNA": {"domain": "Tumor Proliferation", "hypothesis": "B", "correlate": "S-phase proliferating epithelial nests"},
    "TOP2A": {"domain": "Tumor Proliferation", "hypothesis": "B", "correlate": "High mitotic index at invasive fronts"},
    "COL1A1": {"domain": "Desmoplastic Stroma", "hypothesis": "C", "correlate": "Dense fibrillar collagen matrix & fibrosis"},
    "ACTA2": {"domain": "Desmoplastic Stroma", "hypothesis": "C", "correlate": "Cancer-associated myofibroblasts (alpha-SMA+)"},
    "FAP": {"domain": "Desmoplastic Stroma", "hypothesis": "C", "correlate": "Reactive cancer-associated fibroblast stroma"},
    "VIM": {"domain": "Desmoplastic Stroma", "hypothesis": "C", "correlate": "Mesenchymal & stromal cell density"},
    "VEGFA": {"domain": "Angiogenesis / Vasculature", "hypothesis": "D", "correlate": "Hypoxic & perivascular angiogenic niches"},
    "CD34": {"domain": "Angiogenesis / Vasculature", "hypothesis": "D", "correlate": "Capillary endothelial branching"},
    "PECAM1": {"domain": "Angiogenesis / Vasculature", "hypothesis": "D", "correlate": "Endothelial (CD31) blood vessel lumen density"},
    "TP53": {"domain": "Apoptosis / Cell Death", "hypothesis": "E", "correlate": "Nuclear atypia & apoptotic tumor regions"},
    "BAX": {"domain": "Apoptosis / Cell Death", "hypothesis": "E", "correlate": "Necrotic cores & pro-apoptotic foci"},
    "BCL2": {"domain": "Apoptosis / Cell Death", "hypothesis": "E", "correlate": "Cell-survival clusters & lymphoid follicles"},
    "PDCD1": {"domain": "Immune Checkpoint", "hypothesis": "Checkpoint", "correlate": "Exhausted PD-1+ TILs at tumor margin"},
    "CTLA4": {"domain": "Immune Checkpoint", "hypothesis": "Checkpoint", "correlate": "Regulatory T-cell suppression niches"},
    "CD274": {"domain": "Immune Checkpoint", "hypothesis": "Checkpoint", "correlate": "PD-L1+ immune-evasive tumor fronts"},
}

# Curated 6-8 gene pathway subsets (evaluated via standardized Mann-Whitney U
# z-statistic against background panel genes, NOT full MSigDB GSEA).
HALLMARK_PATHWAYS: List[Dict[str, Any]] = [
    {
        "pathway": "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION",
        "domain": "Stroma",
        "genes": ["COL1A1", "ACTA2", "VIM", "FAP", "FN1", "SNAI1", "ZEB1", "MMP2"],
    },
    {
        "pathway": "HALLMARK_INFLAMMATORY_RESPONSE",
        "domain": "Immune",
        "genes": ["CD8A", "CD3D", "CD3E", "PTPRC", "IFNG", "IL2RA", "TNF", "CXCL9"],
    },
    {
        "pathway": "HALLMARK_G2M_CHECKPOINT",
        "domain": "Proliferation",
        "genes": ["MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "AURKA", "PLK1"],
    },
    {
        "pathway": "HALLMARK_E2F_TARGETS",
        "domain": "Proliferation",
        "genes": ["MKI67", "PCNA", "E2F1", "MCM2", "MCM6", "TYMS", "CDC6"],
    },
    {
        "pathway": "HALLMARK_ALLOGRAFT_REJECTION",
        "domain": "Immune",
        "genes": ["CD8A", "CD3D", "PTPRC", "GZMB", "PRF1", "STAT1", "FASLG"],
    },
    {
        "pathway": "HALLMARK_ANGIOGENESIS",
        "domain": "Vasculature",
        "genes": ["VEGFA", "CD34", "PECAM1", "FLT1", "KDR", "ANGPT2", "VWF"],
    },
    {
        "pathway": "HALLMARK_INTERFERON_GAMMA_RESPONSE",
        "domain": "Immune",
        "genes": ["IFNG", "STAT1", "IRF1", "CXCL10", "SOCS1", "CD274"],
    },
    {
        "pathway": "HALLMARK_APOPTOSIS",
        "domain": "Cell Death",
        "genes": ["TP53", "BAX", "BCL2", "CASP3", "CASP8", "FAS", "BID"],
    },
    {
        "pathway": "HALLMARK_HYPOXIA",
        "domain": "Microenvironment",
        "genes": ["HIF1A", "VEGFA", "SLC2A1", "LDHA", "ENO1", "CA9"],
    },
    {
        "pathway": "HALLMARK_MYC_TARGETS_V1",
        "domain": "Proliferation",
        "genes": ["MYC", "NPM1", "ODC1", "CAD", "LDHA", "HNRNPD"],
    },
]


def setup_logging() -> logging.Logger:
    """Configure module logger."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def compute_bh_q_values(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted p-values (q-values)."""
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    if n == 0:
        return np.array([], dtype=float)
    p_clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 1.0)
    sorted_indices = np.argsort(p_clean)
    sorted_p = p_clean[sorted_indices]
    q_values = np.zeros(n, dtype=float)
    cummin = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        q = min(cummin, sorted_p[i] * n / rank)
        cummin = q
        q_values[sorted_indices[i]] = min(1.0, max(0.0, q))
    return q_values


def _strip_ensembl_version(gene_id: str) -> str:
    """Strip GENCODE version suffix (e.g. ENSG00000153563.16 -> ENSG00000153563)."""
    text = str(gene_id).strip()
    if text.upper().startswith("ENSG") and "." in text:
        return text.split(".", 1)[0]
    return text


def _one_sided_pearsonr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Pearson correlation and p-value safely."""
    if len(x) < 3 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
        return 0.0, 1.0
    try:
        r, p = pearsonr(x, y, alternative="greater")
    except TypeError:
        r, p_two = pearsonr(x, y)
        if not np.isfinite(r) or not np.isfinite(p_two):
            return 0.0, 1.0
        p = p_two / 2.0 if r >= 0 else 1.0 - p_two / 2.0
    r_val = 0.0 if not np.isfinite(r) else float(r)
    p_val = 1.0 if not np.isfinite(p) else float(np.clip(p, 0.0, 1.0))
    return r_val, p_val


def _one_sided_spearmanr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute one-sided (alternative='greater') Spearman correlation and p-value safely."""
    n = len(x)
    if n < 3 or np.std(x) <= 1e-8 or np.std(y) <= 1e-8:
        return 0.0, 1.0
    try:
        rho, p = spearmanr(x, y, alternative="greater")
    except TypeError:
        rho, _ = spearmanr(x, y)
        if not np.isfinite(rho):
            return 0.0, 1.0
        if rho >= 1.0 - 1e-12:
            p = 0.0
        elif rho <= -1.0 + 1e-12:
            p = 1.0
        else:
            t_stat = float(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - float(rho) ** 2))
            p = float(student_t.sf(t_stat, df=n - 2))
    rho_val = 0.0 if not np.isfinite(rho) else float(rho)
    p_val = 1.0 if not np.isfinite(p) else float(np.clip(p, 0.0, 1.0))
    return rho_val, p_val


class HypothesisTester:
    """Test biological hypotheses (A-E + Checkpoint) and Hallmark enrichment using model predictions."""

    def __init__(self, eval_dir: str, config: Optional[Dict[str, Any]] = None, model_name: Optional[str] = None):
        self.eval_dir = str(eval_dir)
        self.config = config or {}
        self.model_name = model_name
        self.logger = logging.getLogger(__name__)

        self.target_genes: List[str] = [str(g) for g in self.config.get("target_genes", [])]
        self.gene_names: List[str] = [str(g) for g in self.config.get("gene_names", [])]
        self.gene_types: List[str] = [str(g) for g in self.config.get("gene_types", [])]

        self.all_model_predictions: Dict[str, np.ndarray] = {}
        self.available_models: List[str] = []
        self.gene_eval_df: Optional[pd.DataFrame] = None
        self.metrics: Dict[str, Any] = {}
        self._panel_eval_cache: Dict[str, pd.DataFrame] = {}

        self.load_evaluation_data()
        self.define_hypotheses()

    def load_evaluation_data(self) -> None:
        """Load evaluation predictions from either Cohort v3 NPZ/CSVs or legacy predictions.json."""
        npz_path = os.path.join(self.eval_dir, "test_predictions.npz")
        predictions_path = os.path.join(self.eval_dir, "predictions.json")

        if os.path.exists(npz_path):
            self._load_cohort_v3_data(npz_path)
        elif os.path.exists(predictions_path):
            self._load_legacy_predictions_json(predictions_path)
        else:
            raise FileNotFoundError(
                f"Neither test_predictions.npz nor predictions.json found in: {self.eval_dir}"
            )

        self.logger.info(
            "Loaded evaluation data for model=%s: %s (%d target genes)",
            self.model_name or "legacy",
            self.predictions.shape,
            len(self.target_genes) or self.predictions.shape[1],
        )

    def _load_legacy_predictions_json(self, predictions_path: str) -> None:
        """Load legacy predictions.json and optional metrics.json."""
        with open(predictions_path, "r") as f:
            pred_data = json.load(f)

        self.predictions = np.asarray(pred_data["predictions"], dtype=float)
        self.targets = np.asarray(pred_data["targets"], dtype=float)
        self.slide_ids = list(pred_data.get("slide_ids", []))
        self.barcodes = list(pred_data.get("barcodes", []))

        if not self.target_genes and "genes" in pred_data:
            self.target_genes = [str(g) for g in pred_data["genes"]]
        if not self.gene_names and "gene_names" in pred_data:
            self.gene_names = [str(g) for g in pred_data["gene_names"]]

        metrics_path = os.path.join(self.eval_dir, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                self.metrics = json.load(f)
            gene_metrics = self.metrics.get("gene_metrics", [])
            if gene_metrics and not self.target_genes:
                sorted_gm = sorted(gene_metrics, key=lambda x: x.get("gene_idx", 0))
                self.target_genes = [str(g.get("gene_id", g.get("gene_name", f"gene_{i}"))) for i, g in enumerate(sorted_gm)]
                if not self.gene_names:
                    self.gene_names = [str(g.get("gene_name", "")) for g in sorted_gm]

        if not self.gene_names and self.target_genes:
            self.gene_names = list(self.target_genes)

    def _load_cohort_v3_data(self, npz_path: str) -> None:
        """Load Cohort v3 test_predictions.npz and *_gene_evaluations.csv files."""
        with np.load(npz_path, allow_pickle=True) as npz:
            self.targets = np.asarray(npz["targets"], dtype=float)
            self.barcodes = npz["patients"].astype(str).tolist() if "patients" in npz.files else []
            self.slide_ids = npz["slide_stems"].astype(str).tolist() if "slide_stems" in npz.files else list(self.barcodes)

            if "genes" in npz.files:
                self.target_genes = npz["genes"].astype(str).tolist()
            if "gene_names" in npz.files:
                self.gene_names = npz["gene_names"].astype(str).tolist()

            for key in npz.files:
                if key.endswith("_preds"):
                    model_key = key[:-len("_preds")]
                    self.all_model_predictions[model_key] = np.asarray(npz[key], dtype=float)

        self.available_models = sorted(self.all_model_predictions.keys())
        if not self.available_models:
            raise ValueError(f"No '<model>_preds' arrays found in {npz_path}")

        report_path = os.path.join(self.eval_dir, "final_benchmark_report.json")
        if os.path.exists(report_path):
            with open(report_path, "r") as f:
                self.metrics = json.load(f)

        chosen_model = self._resolve_default_model_name()
        self.select_model(chosen_model)

    def _resolve_default_model_name(self) -> str:
        """Choose requested model or best non-trivial model by median Pearson r."""
        if self.model_name:
            clean_req = self.model_name[:-len("_preds")] if self.model_name.endswith("_preds") else self.model_name
            if clean_req in self.all_model_predictions:
                return clean_req
            raise ValueError(f"Requested model '{self.model_name}' not found in {self.available_models}")

        best_name = None
        best_r = -float("inf")
        for section in ("deep_architectures", "linear_baselines"):
            for m_name, m_stats in self.metrics.get(section, {}).items():
                if m_name in self.all_model_predictions and m_name != "mean_predictor":
                    med_r = float(m_stats.get("median_pearson_r", -1.0))
                    if med_r > best_r:
                        best_r = med_r
                        best_name = m_name
        if best_name:
            return best_name

        # Fallback: compute median pearson r directly from CSVs or arrays
        for m_name in self.available_models:
            if m_name == "mean_predictor":
                continue
            csv_path = os.path.join(self.eval_dir, f"{m_name}_gene_evaluations.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                if "pearson_r" in df.columns:
                    med_r = float(df["pearson_r"].median())
                    if med_r > best_r:
                        best_r = med_r
                        best_name = m_name
        return best_name or self.available_models[0]

    def select_model(self, model_name: str) -> None:
        """Switch active model predictions and load its *_gene_evaluations.csv metadata."""
        if model_name not in self.all_model_predictions:
            raise ValueError(f"Model '{model_name}' not in available models: {self.available_models}")

        self.model_name = model_name
        self.predictions = self.all_model_predictions[model_name]

        csv_path = os.path.join(self.eval_dir, f"{model_name}_gene_evaluations.csv")
        if not os.path.exists(csv_path):
            csv_candidates = sorted(glob.glob(os.path.join(self.eval_dir, "*_gene_evaluations.csv")))
            csv_path = csv_candidates[0] if csv_candidates else ""

        if csv_path and os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            self.gene_eval_df = df
            if not self.target_genes and "gene" in df.columns:
                self.target_genes = df["gene"].astype(str).tolist()
            if (not self.gene_names or len(self.gene_names) != len(df)) and "gene_name" in df.columns:
                self.gene_names = df["gene_name"].fillna("").astype(str).tolist()
            if "gene_type" in df.columns:
                self.gene_types = df["gene_type"].fillna("").astype(str).tolist()

        if not self.gene_names and self.target_genes:
            self.gene_names = list(self.target_genes)

    def define_hypotheses(self) -> None:
        """Define all 5 biological hypotheses (A-E) plus Checkpoint panel."""
        hyp_config = self.config.get("hypotheses", {})
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        for key, spec in BIOLOGICAL_HYPOTHESES.items():
            cfg_entry = hyp_config.get(spec["config_key"], {})
            genes = list(cfg_entry.get("genes", spec["genes"]))
            self.hypotheses[key] = {
                "name": spec["name"],
                "description": spec["description"],
                "genes": genes,
                "expected_correlation": float(cfg_entry.get("expected_correlation", spec["expected_correlation"])),
                "rationale": spec["rationale"],
            }

    def _build_gene_lookup(
        self,
        target_genes: Optional[List[str]] = None,
        gene_names: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[str], Dict[str, int]]:
        """Build case-insensitive lookup mapping HGNC symbols and Ensembl IDs to matrix column indices."""
        t_genes = list(target_genes) if target_genes is not None else list(self.target_genes)
        g_names = list(gene_names) if gene_names is not None else list(self.gene_names)
        if not g_names and t_genes:
            g_names = list(t_genes)

        lookup: Dict[str, int] = {}
        for idx, g_id in enumerate(t_genes):
            g_id_upper = str(g_id).strip().upper()
            if g_id_upper and g_id_upper not in lookup:
                lookup[g_id_upper] = idx
            base_id = _strip_ensembl_version(g_id_upper)
            if base_id and base_id not in lookup:
                lookup[base_id] = idx

        for idx, g_sym in enumerate(g_names):
            g_sym_upper = str(g_sym).strip().upper()
            if g_sym_upper and g_sym_upper not in lookup:
                lookup[g_sym_upper] = idx

        return t_genes, g_names, lookup

    def resolve_gene_mapping(
        self,
        query_genes: List[str],
        target_genes: Optional[List[str]] = None,
        gene_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Resolve query HGNC symbols or Ensembl IDs to column index, Ensembl ID, and HGNC symbol."""
        t_genes, g_names, lookup = self._build_gene_lookup(target_genes, gene_names)
        resolved: List[Dict[str, Any]] = []

        for q in query_genes:
            q_str = str(q).strip()
            q_upper = q_str.upper()
            q_base = _strip_ensembl_version(q_upper)
            idx = lookup.get(q_upper)
            if idx is None:
                idx = lookup.get(q_base)

            if idx is None:
                # Fallback substring/prefix check on combined identifiers (e.g., ENSG_CD8A)
                for candidate_idx in range(max(len(t_genes), len(g_names))):
                    g_sym = str(g_names[candidate_idx]).upper() if candidate_idx < len(g_names) else ""
                    g_id = str(t_genes[candidate_idx]).upper() if candidate_idx < len(t_genes) else ""
                    if (
                        g_sym.startswith(q_upper + "_")
                        or f"_{q_upper}" in g_sym
                        or g_id.startswith(q_upper + "_")
                        or f"_{q_upper}" in g_id
                    ):
                        idx = candidate_idx
                        break

            if idx is None:
                self.logger.warning("Gene %s not found in target gene list.", q_str)
                continue

            gene_id = str(t_genes[idx]) if idx < len(t_genes) else q_str
            gene_sym = str(g_names[idx]) if idx < len(g_names) and g_names[idx] else q_str
            gene_type = str(self.gene_types[idx]) if idx < len(self.gene_types) else ""
            resolved.append({
                "query": q_str,
                "gene_idx": int(idx),
                "gene_id": gene_id,
                "gene_name": gene_sym,
                "gene_type": gene_type,
            })

        return resolved

    def map_gene_names_to_indices(self, gene_names: List[str], target_genes: Optional[List[str]] = None) -> List[int]:
        """Map biological gene symbols or Ensembl IDs to column indices in the prediction matrix."""
        resolved = self.resolve_gene_mapping(gene_names, target_genes=target_genes)
        return [item["gene_idx"] for item in resolved]

    def get_panel_evaluations(self, model_name: Optional[str] = None) -> pd.DataFrame:
        """Return full per-gene evaluation DataFrame (empirical from test_predictions or CSV) with BH-FDR."""
        active_model = model_name or self.model_name or "__legacy__"
        if active_model in self._panel_eval_cache:
            return self._panel_eval_cache[active_model]

        if model_name and model_name != self.model_name and model_name in self.all_model_predictions:
            preds = self.all_model_predictions[model_name]
            csv_path = os.path.join(self.eval_dir, f"{model_name}_gene_evaluations.csv")
            eval_csv = pd.read_csv(csv_path) if os.path.exists(csv_path) else None
        else:
            preds = self.predictions
            eval_csv = self.gene_eval_df

        n_genes = self.targets.shape[1]
        rows: List[Dict[str, Any]] = []

        for idx in range(n_genes):
            y_true = self.targets[:, idx]
            y_pred = preds[:, idx]
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            n_samples = int(mask.sum())

            if n_samples >= 3 and np.std(y_true[mask]) > 1e-8 and np.std(y_pred[mask]) > 1e-8:
                pr, pp = _one_sided_pearsonr(y_true[mask], y_pred[mask])
                sr, sp = _one_sided_spearmanr(y_true[mask], y_pred[mask])
            else:
                pr, pp, sr, sp = 0.0, 1.0, 0.0, 1.0

            mse = float(np.mean((y_true[mask] - y_pred[mask]) ** 2)) if n_samples > 0 else float("nan")
            mae = float(np.mean(np.abs(y_true[mask] - y_pred[mask]))) if n_samples > 0 else float("nan")

            gene_id = str(self.target_genes[idx]) if idx < len(self.target_genes) else f"GENE_{idx:04d}"
            gene_sym = str(self.gene_names[idx]) if idx < len(self.gene_names) and self.gene_names[idx] else gene_id
            gene_type = str(self.gene_types[idx]) if idx < len(self.gene_types) else ""

            if eval_csv is not None and idx < len(eval_csv):
                if not gene_sym or gene_sym == gene_id:
                    if "gene_name" in eval_csv.columns and pd.notna(eval_csv.loc[idx, "gene_name"]):
                        gene_sym = str(eval_csv.loc[idx, "gene_name"])
                if not gene_type and "gene_type" in eval_csv.columns and pd.notna(eval_csv.loc[idx, "gene_type"]):
                    gene_type = str(eval_csv.loc[idx, "gene_type"])

            rows.append({
                "gene": gene_id,
                "gene_name": gene_sym,
                "gene_type": gene_type,
                "gene_idx": int(idx),
                "pearson_r": pr,
                "pearson_p": pp,
                "spearman_rho": sr,
                "spearman_p": sp,
                "mse": mse,
                "mae": mae,
                "n_samples": n_samples,
            })

        panel_df = pd.DataFrame(rows)
        if not panel_df.empty:
            panel_df["pearson_q"] = compute_bh_q_values(panel_df["pearson_p"].values)
            panel_df["spearman_q"] = compute_bh_q_values(panel_df["spearman_p"].values)
            panel_df["spearman_significant_fdr"] = panel_df["spearman_q"] < 0.05
            panel_df["pearson_significant_fdr"] = panel_df["pearson_q"] < 0.05
            panel_df["significant_fdr"] = panel_df["spearman_significant_fdr"]

        self._panel_eval_cache[active_model] = panel_df
        return panel_df

    def test_single_gene_hypothesis(
        self,
        gene_name: str,
        gene_idx: int,
        expected_corr: float = 0.25,
        gene_id: Optional[str] = None,
        pearson_q: Optional[float] = None,
        spearman_q: Optional[float] = None,
        gene_type: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Test hypothesis for a single gene using empirical test predictions."""
        y_true = self.targets[:, gene_idx]
        y_pred = self.predictions[:, gene_idx]

        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]

        if len(y_true_clean) < 3:
            return None

        pearson_r, pearson_p = _one_sided_pearsonr(y_true_clean, y_pred_clean)
        spearman_r, spearman_p = _one_sided_spearmanr(y_true_clean, y_pred_clean)

        meets_threshold = bool(max(pearson_r, spearman_r) >= expected_corr)
        mse = float(np.mean((y_true_clean - y_pred_clean) ** 2))
        mae = float(np.mean(np.abs(y_true_clean - y_pred_clean)))

        resolved_id = gene_id or (str(self.target_genes[gene_idx]) if gene_idx < len(self.target_genes) else gene_name)
        correlate_info = GENE_CORRELATES.get(gene_name.upper(), {})

        effective_pearson_q = float(pearson_q) if pearson_q is not None else pearson_p
        effective_spearman_q = float(spearman_q) if spearman_q is not None else spearman_p
        spearman_sig_fdr = bool(effective_spearman_q < 0.05)
        pearson_sig_fdr = bool(effective_pearson_q < 0.05)

        result = {
            "gene_name": str(gene_name),
            "gene_id": str(resolved_id),
            "gene_type": str(gene_type),
            "gene_idx": int(gene_idx),
            "domain": correlate_info.get("domain", ""),
            "correlate": correlate_info.get("correlate", ""),
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "pearson_q": effective_pearson_q,
            "spearman_r": spearman_r,
            "spearman_rho": spearman_r,
            "spearman_p": spearman_p,
            "spearman_q": effective_spearman_q,
            "expected_correlation": float(expected_corr),
            "meets_threshold": meets_threshold,
            "significant_fdr": spearman_sig_fdr,
            "spearman_significant_fdr": spearman_sig_fdr,
            "pearson_significant_fdr": pearson_sig_fdr,
            "mse": mse,
            "mae": mae,
            "n_samples": int(len(y_true_clean)),
        }
        return result

    def _compute_composite_signature(self, gene_indices: List[int]) -> Dict[str, float]:
        """Compute patient-level z-scored composite signature correlation (one-sided greater)."""
        unique_indices = list(dict.fromkeys(int(i) for i in gene_indices))
        if not unique_indices or self.targets.shape[0] < 3:
            return {
                "composite_pearson_r": 0.0,
                "composite_p_value": 1.0,
                "composite_spearman_rho": 0.0,
                "composite_spearman_p": 1.0,
            }

        t_sub = np.asarray(self.targets[:, unique_indices], dtype=float)
        p_sub = np.asarray(self.predictions[:, unique_indices], dtype=float)

        def _zscore_matrix(mat: np.ndarray) -> np.ndarray:
            z = np.full_like(mat, np.nan, dtype=float)
            for col in range(mat.shape[1]):
                vals = mat[:, col]
                finite = np.isfinite(vals)
                if finite.sum() == 0:
                    continue
                v_clean = vals[finite]
                mean_v = float(np.mean(v_clean))
                std_v = float(np.std(v_clean))
                if std_v > 1e-8:
                    z[finite, col] = (v_clean - mean_v) / std_v
                else:
                    z[finite, col] = 0.0
            return z

        z_t = _zscore_matrix(t_sub)
        z_p = _zscore_matrix(p_sub)

        valid_t_rows = np.any(np.isfinite(z_t), axis=1)
        valid_p_rows = np.any(np.isfinite(z_p), axis=1)
        z_true_domain = np.full(t_sub.shape[0], np.nan, dtype=float)
        z_pred_domain = np.full(p_sub.shape[0], np.nan, dtype=float)
        if np.any(valid_t_rows):
            z_true_domain[valid_t_rows] = np.nanmean(z_t[valid_t_rows], axis=1)
        if np.any(valid_p_rows):
            z_pred_domain[valid_p_rows] = np.nanmean(z_p[valid_p_rows], axis=1)

        mask = np.isfinite(z_true_domain) & np.isfinite(z_pred_domain)
        if int(mask.sum()) < 3:
            return {
                "composite_pearson_r": 0.0,
                "composite_p_value": 1.0,
                "composite_spearman_rho": 0.0,
                "composite_spearman_p": 1.0,
            }

        zt_clean = z_true_domain[mask]
        zp_clean = z_pred_domain[mask]
        if np.std(zt_clean) <= 1e-8 or np.std(zp_clean) <= 1e-8:
            return {
                "composite_pearson_r": 0.0,
                "composite_p_value": 1.0,
                "composite_spearman_rho": 0.0,
                "composite_spearman_p": 1.0,
            }

        comp_r, comp_p = _one_sided_pearsonr(zt_clean, zp_clean)
        comp_rho, comp_sp_p = _one_sided_spearmanr(zt_clean, zp_clean)
        return {
            "composite_pearson_r": float(comp_r),
            "composite_p_value": float(comp_p),
            "composite_spearman_rho": float(comp_rho),
            "composite_spearman_p": float(comp_sp_p),
        }

    def test_gene_set_hypothesis(
        self,
        hypothesis_name: str,
        gene_names: Optional[List[str]] = None,
        expected_corr: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Test hypothesis for a set of signature genes."""
        hypothesis = self.hypotheses[hypothesis_name]
        query_genes = gene_names if gene_names is not None else hypothesis["genes"]
        exp_corr = float(expected_corr if expected_corr is not None else hypothesis["expected_correlation"])

        self.logger.info("Testing Hypothesis %s: %s", hypothesis_name, hypothesis["name"])

        panel_df = self.get_panel_evaluations()
        resolved = self.resolve_gene_mapping(query_genes)

        gene_results: List[Dict[str, Any]] = []
        for item in resolved:
            idx = item["gene_idx"]
            row = panel_df.iloc[idx]
            result = self.test_single_gene_hypothesis(
                gene_name=item["gene_name"] or item["query"],
                gene_idx=idx,
                expected_corr=exp_corr,
                gene_id=item["gene_id"],
                pearson_q=float(row["pearson_q"]),
                spearman_q=float(row["spearman_q"]),
                gene_type=item["gene_type"] or str(row.get("gene_type", "")),
            )
            if result:
                gene_results.append(result)

        if not gene_results:
            return None

        pearson_correlations = [r["pearson_r"] for r in gene_results]
        spearman_correlations = [r["spearman_r"] for r in gene_results]
        spearman_pvals = [r["spearman_p"] for r in gene_results]

        alpha = 0.05
        within_set_sig = benjamini_hochberg_correction(spearman_pvals, alpha)

        median_pearson = float(np.median(pearson_correlations))
        mean_pearson = float(np.mean(pearson_correlations))
        median_spearman = float(np.median(spearman_correlations))
        mean_spearman = float(np.mean(spearman_correlations))
        n_significant_panel_fdr = int(sum(1 for r in gene_results if r["significant_fdr"]))
        n_significant_within_fdr = int(np.sum(within_set_sig))
        n_above_threshold = int(sum(1 for r in gene_results if r["meets_threshold"]))

        # Patient-level composite signature test (covariance-valid across co-expressed genes)
        gene_indices = [r["gene_idx"] for r in gene_results]
        comp_stats = self._compute_composite_signature(gene_indices)
        p_val = float(comp_stats["composite_p_value"])
        overall_significant = bool(p_val < alpha and median_pearson > 0)

        # Competitive Mann-Whitney U enrichment test vs. background panel genes
        domain_idx_set = set(gene_indices)
        bg_indices = [i for i in range(len(panel_df)) if i not in domain_idx_set]
        if domain_idx_set and bg_indices:
            r_domain = panel_df["pearson_r"].values[sorted(domain_idx_set)].astype(float)
            r_bg = panel_df["pearson_r"].values[bg_indices].astype(float)
            _, enrich_p = mannwhitneyu(r_domain, r_bg, alternative="greater")
            enrichment_p_value = float(enrich_p) if np.isfinite(enrich_p) else 1.0
        else:
            enrichment_p_value = 1.0

        return {
            "hypothesis_name": str(hypothesis_name),
            "hypothesis_description": str(hypothesis["name"]),
            "rationale": str(hypothesis["rationale"]),
            "genes_tested": [r["gene_name"] for r in gene_results],
            "genes_requested": list(query_genes),
            "n_genes": int(len(gene_results)),
            "median_pearson": median_pearson,
            "mean_pearson": mean_pearson,
            "median_spearman": median_spearman,
            "mean_spearman": mean_spearman,
            "expected_correlation": float(exp_corr),
            "n_above_threshold": n_above_threshold,
            "n_significant_fdr": n_significant_panel_fdr,
            "n_significant_within_fdr": n_significant_within_fdr,
            "overall_test_method": "composite_signature_pearson_greater",
            "overall_significant": overall_significant,
            "overall_p_value": p_val,
            "composite_pearson_r": comp_stats["composite_pearson_r"],
            "composite_p_value": comp_stats["composite_p_value"],
            "composite_q_value": p_val,
            "composite_spearman_rho": comp_stats["composite_spearman_rho"],
            "composite_spearman_p": comp_stats["composite_spearman_p"],
            "enrichment_p_value": enrichment_p_value,
            "gene_results": gene_results,
        }

    def test_all_hypotheses(
        self,
        hypotheses: Optional[List[str]] = None,
        alpha: float = 0.05,
    ) -> Dict[str, Dict[str, Any]]:
        """Run hypothesis validation across Domains A-E and Checkpoint with BH-FDR across domains."""
        keys = hypotheses or list(self.hypotheses.keys())
        results: Dict[str, Dict[str, Any]] = {}
        for key in keys:
            if key not in self.hypotheses:
                continue
            res = self.test_gene_set_hypothesis(key)
            if res:
                results[key] = res

        if results:
            domain_keys = list(results.keys())
            comp_pvals = np.array(
                [float(results[k].get("composite_p_value", 1.0)) for k in domain_keys],
                dtype=float,
            )
            comp_qvals = compute_bh_q_values(comp_pvals)
            for key, q_val in zip(domain_keys, comp_qvals):
                q_float = float(q_val)
                sig_fdr = bool(q_float < alpha and results[key]["median_pearson"] > 0)
                results[key]["composite_q_value"] = q_float
                results[key]["overall_significant_fdr"] = sig_fdr
                results[key]["overall_significant"] = sig_fdr

        return results

    def compute_hallmark_enrichment(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Compute curated 6-8 gene pathway subset enrichment against the panel background.

        Uses one-sided Mann-Whitney U test comparing curated subset gene Pearson correlations vs.
        background genes, reporting the standardized Mann-Whitney U z-statistic (`mannwhitney_z`,
        aliased as `nes` for backward compatibility, NOT full MSigDB GSEA), rank-biserial effect
        size, and Benjamini-Hochberg FDR q-values across the 10 curated pathway subsets.
        """
        panel_df = self.get_panel_evaluations()
        all_r = panel_df["pearson_r"].values.astype(float)
        all_rho = panel_df["spearman_rho"].values.astype(float)
        all_indices = set(range(len(panel_df)))

        records: List[Dict[str, Any]] = []
        raw_pvals: List[float] = []

        for spec in HALLMARK_PATHWAYS:
            resolved = self.resolve_gene_mapping(spec["genes"])
            pw_indices = sorted({item["gene_idx"] for item in resolved})
            pw_gene_names = [item["gene_name"] for item in resolved]
            bg_indices = sorted(all_indices - set(pw_indices))

            if len(pw_indices) == 0 or len(bg_indices) == 0:
                records.append({
                    "pathway": spec["pathway"],
                    "domain": spec["domain"],
                    "gene_set_source": "curated_hallmark_subset",
                    "method": "curated_subset_mannwhitney_z_not_msigdb_gsea",
                    "n_genes_present": len(pw_indices),
                    "n_genes_total": len(spec["genes"]),
                    "genes_present": ", ".join(pw_gene_names),
                    "median_r": 0.0,
                    "mean_r": 0.0,
                    "background_median_r": float(np.median(all_r)) if len(all_r) else 0.0,
                    "median_rho": 0.0,
                    "mannwhitney_u": 0.0,
                    "mannwhitney_z": 0.0,
                    "nes": 0.0,
                    "rank_biserial_r": 0.0,
                    "p_val": 1.0,
                })
                raw_pvals.append(1.0)
                continue

            r_pw = all_r[pw_indices]
            r_bg = all_r[bg_indices]
            rho_pw = all_rho[pw_indices]

            u_stat, p_val = mannwhitneyu(r_pw, r_bg, alternative="greater")
            n1 = len(r_pw)
            n2 = len(r_bg)
            mu_u = (n1 * n2) / 2.0
            sigma_u = math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12.0)
            mwu_z = float((u_stat - mu_u) / max(sigma_u, 1e-12))
            rank_biserial = float((2.0 * u_stat) / (n1 * n2) - 1.0)

            records.append({
                "pathway": spec["pathway"],
                "domain": spec["domain"],
                "gene_set_source": "curated_hallmark_subset",
                "method": "curated_subset_mannwhitney_z_not_msigdb_gsea",
                "n_genes_present": int(n1),
                "n_genes_total": int(len(spec["genes"])),
                "genes_present": ", ".join(pw_gene_names),
                "median_r": float(np.median(r_pw)),
                "mean_r": float(np.mean(r_pw)),
                "background_median_r": float(np.median(r_bg)),
                "median_rho": float(np.median(rho_pw)),
                "mannwhitney_u": float(u_stat),
                "mannwhitney_z": mwu_z,
                "nes": mwu_z,
                "rank_biserial_r": rank_biserial,
                "p_val": float(p_val),
            })
            raw_pvals.append(float(p_val))

        q_vals = compute_bh_q_values(np.asarray(raw_pvals, dtype=float))
        for rec, q_val in zip(records, q_vals):
            rec["fdr_q"] = float(q_val)
            rec["significant_fdr"] = bool(q_val < alpha)

        df = pd.DataFrame(records).sort_values(by=["mannwhitney_z", "median_r"], ascending=False).reset_index(drop=True)
        return df

    def get_top_bottom_protein_coding_genes(self, n: int = 10) -> Dict[str, List[Dict[str, Any]]]:
        """Extract Top-N most predictable and Bottom-N least predictable protein-coding genes."""
        panel_df = self.get_panel_evaluations().copy()
        if "gene_type" in panel_df.columns and (panel_df["gene_type"] == "protein_coding").any():
            coding_df = panel_df[panel_df["gene_type"] == "protein_coding"].copy()
        else:
            coding_df = panel_df.copy()

        def _format_rows(sub_df: pd.DataFrame) -> List[Dict[str, Any]]:
            formatted: List[Dict[str, Any]] = []
            for rank_idx, (_, r) in enumerate(sub_df.iterrows(), start=1):
                sym = str(r["gene_name"]) if r["gene_name"] else str(r["gene"])
                corr_info = GENE_CORRELATES.get(sym.upper(), {})
                formatted.append({
                    "rank": int(rank_idx),
                    "gene": sym,
                    "gene_id": str(r["gene"]),
                    "gene_type": str(r.get("gene_type", "")),
                    "domain": corr_info.get("domain", "Protein-Coding"),
                    "correlate": corr_info.get("correlate", "Empirically ranked from test cohort"),
                    "pearson_r": float(r["pearson_r"]),
                    "pearson_p": float(r["pearson_p"]),
                    "pearson_q": float(r["pearson_q"]),
                    "spearman_rho": float(r["spearman_rho"]),
                    "spearman_p": float(r["spearman_p"]),
                    "spearman_q": float(r["spearman_q"]),
                    "mse": float(r["mse"]),
                    "mae": float(r["mae"]),
                    "significant_fdr": bool(r["significant_fdr"]),
                    "status": "Significant (FDR < 0.05)" if bool(r["significant_fdr"]) else "Not Significant",
                })
            return formatted

        top_df = coding_df.sort_values(by="pearson_r", ascending=False).head(n)
        bottom_df = coding_df.sort_values(by="pearson_r", ascending=True).head(n)
        return {
            "top_10": _format_rows(top_df),
            "bottom_10": _format_rows(bottom_df),
        }

    def create_hypothesis_visualization(self, hypothesis_result: Dict[str, Any], output_dir: str) -> None:
        """Create bar and scatter visualizations for hypothesis testing."""
        if not hypothesis_result:
            return

        hypothesis_name = hypothesis_result["hypothesis_name"]
        gene_results = hypothesis_result["gene_results"]

        fig_dir = os.path.join(output_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)

        # 1. Gene correlation bar plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(12, 2.2 * len(gene_results)), 6))

        gene_names = [r["gene_name"] for r in gene_results]
        spearman_corrs = [r["spearman_r"] for r in gene_results]
        pearson_corrs = [r["pearson_r"] for r in gene_results]
        colors = ["#2A9D8F" if r["meets_threshold"] else "#E76F51" for r in gene_results]

        bars1 = ax1.bar(gene_names, spearman_corrs, color=colors, alpha=0.85)
        ax1.axhline(
            y=hypothesis_result["expected_correlation"],
            color="black",
            linestyle="--",
            label=f"Expected ({hypothesis_result['expected_correlation']:.2f})",
        )
        ax1.set_xlabel("Genes")
        ax1.set_ylabel("Spearman Correlation (rho)")
        ax1.set_title(f"Hypothesis {hypothesis_name}: {hypothesis_result['hypothesis_description']}\nSpearman Correlations")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        for bar, corr in zip(bars1, spearman_corrs):
            y_pos = bar.get_height() + (0.01 if corr >= 0 else -0.03)
            ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{corr:.3f}", ha="center", va="bottom")

        bars2 = ax2.bar(gene_names, pearson_corrs, color=colors, alpha=0.85)
        ax2.axhline(y=hypothesis_result["expected_correlation"], color="black", linestyle="--")
        ax2.set_xlabel("Genes")
        ax2.set_ylabel("Pearson Correlation (r)")
        ax2.set_title("Pearson Correlations")
        ax2.grid(True, alpha=0.3)

        for bar, corr in zip(bars2, pearson_corrs):
            y_pos = bar.get_height() + (0.01 if corr >= 0 else -0.03)
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{corr:.3f}", ha="center", va="bottom")

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"hypothesis_{hypothesis_name}_correlations.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 2. Individual gene scatter plots (dynamically sized grid for all signature genes)
        n_genes = len(gene_results)
        ncols = min(4, max(1, n_genes))
        nrows = math.ceil(n_genes / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.2 * nrows))
        axes_arr = np.atleast_1d(axes).flatten()

        for i, gene_result in enumerate(gene_results):
            gene_idx = gene_result["gene_idx"]
            gene_name = gene_result["gene_name"]

            y_true = self.targets[:, gene_idx]
            y_pred = self.predictions[:, gene_idx]
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]

            axes_arr[i].scatter(y_true_clean, y_pred_clean, alpha=0.65, s=28, color="#264653")
            axes_arr[i].plot(
                [y_true_clean.min(), y_true_clean.max()],
                [y_true_clean.min(), y_true_clean.max()],
                "r--",
                alpha=0.8,
            )
            axes_arr[i].set_xlabel("True Expression [log2(TPM+1)]")
            axes_arr[i].set_ylabel("Predicted Expression")
            axes_arr[i].set_title(f"{gene_name}\n(r={gene_result['pearson_r']:.3f}, q={gene_result['pearson_q']:.2e})")
            axes_arr[i].grid(True, alpha=0.3)

        for i in range(n_genes, len(axes_arr)):
            axes_arr[i].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"hypothesis_{hypothesis_name}_scatter.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

        self.logger.info("Created visualizations for Hypothesis %s", hypothesis_name)

    def generate_hypothesis_report(self, hypothesis_result: Dict[str, Any], output_dir: str) -> None:
        """Generate detailed markdown hypothesis testing report."""
        if not hypothesis_result:
            return

        hypothesis_name = hypothesis_result["hypothesis_name"]
        os.makedirs(output_dir, exist_ok=True)

        report: List[str] = [
            f"# Hypothesis {hypothesis_name}: {hypothesis_result['hypothesis_description']}",
            "",
            f"**Rationale**: {hypothesis_result['rationale']}",
            "",
            f"**Genes Tested**: {', '.join(hypothesis_result['genes_tested'])}",
            f"**Expected Correlation**: {hypothesis_result['expected_correlation']:.3f}",
            "",
            "## Summary Results",
            f"- **Median Pearson Correlation**: {hypothesis_result['median_pearson']:.4f}",
            f"- **Median Spearman Correlation**: {hypothesis_result['median_spearman']:.4f}",
            f"- **Genes Above Threshold**: {hypothesis_result['n_above_threshold']}/{hypothesis_result['n_genes']}",
            f"- **Significant Genes (FDR < 0.05)**: {hypothesis_result['n_significant_fdr']}/{hypothesis_result['n_genes']}",
            f"- **Overall Significance**: {hypothesis_result['overall_significant']} (p = {hypothesis_result['overall_p_value']:.4e})",
            "",
            "## Individual Gene Results",
            "| Gene | Ensembl ID | Pearson r | Pearson q | Spearman rho | Spearman q | Significant (FDR<0.05) | Meets Threshold | N Samples |",
            "|------|------------|-----------|-----------|--------------|------------|------------------------|-----------------|-----------|",
        ]

        for gene_result in hypothesis_result["gene_results"]:
            spearman_val = gene_result.get("spearman_rho", gene_result["spearman_r"])
            report.append(
                f"| {gene_result['gene_name']} | {gene_result['gene_id']} | "
                f"{gene_result['pearson_r']:.4f} | {gene_result['pearson_q']:.2e} | "
                f"{spearman_val:.4f} | {gene_result['spearman_q']:.2e} | "
                f"{gene_result['significant_fdr']} | {gene_result['meets_threshold']} | {gene_result['n_samples']} |"
            )

        report.append("")
        report.append("## Interpretation")
        if hypothesis_result["overall_significant"]:
            report.append(f"**SUPPORTED**: Hypothesis {hypothesis_name} is statistically supported.")
        else:
            report.append(f"**NOT SUPPORTED**: Hypothesis {hypothesis_name} is not statistically supported.")

        report_path = os.path.join(output_dir, f"hypothesis_{hypothesis_name}_report.md")
        with open(report_path, "w") as f:
            f.write("\n".join(report))

        self.logger.info("Generated report: %s", report_path)


def main() -> int:
    """CLI entrypoint for biological hypothesis validation."""
    parser = argparse.ArgumentParser(description="Test biological hypotheses (A-E + Checkpoint)")
    parser.add_argument("--eval-dir", required=True, help="Evaluation results directory")
    parser.add_argument(
        "--hypothesis",
        required=True,
        choices=["A", "B", "C", "D", "E", "Checkpoint", "all"],
        help="Which hypothesis to test",
    )
    parser.add_argument("--model", default=None, help="Specific model name in test_predictions.npz")
    parser.add_argument("--config", help="Configuration YAML file")
    parser.add_argument("--out", help="Output directory (default: eval-dir)")

    args = parser.parse_args()
    logger = setup_logging()

    config = load_config(args.config) if args.config else {}
    output_dir = args.out or args.eval_dir
    os.makedirs(output_dir, exist_ok=True)

    try:
        tester = HypothesisTester(args.eval_dir, config, model_name=args.model)
    except Exception as e:
        logger.error("Error initializing hypothesis tester: %s", e)
        return 1

    hypotheses_to_test = ["A", "B", "C", "D", "E", "Checkpoint"] if args.hypothesis == "all" else [args.hypothesis]
    all_results: Dict[str, Any] = tester.test_all_hypotheses(hypotheses=hypotheses_to_test)

    for hyp_name, result in all_results.items():
        try:
            tester.create_hypothesis_visualization(result, output_dir)
            tester.generate_hypothesis_report(result, output_dir)
            logger.info(
                "Hypothesis %s: median_r=%.4f, median_rho=%.4f, FDR_sig=%d/%d, composite_q=%.4e",
                hyp_name,
                result["median_pearson"],
                result["median_spearman"],
                result["n_significant_fdr"],
                result["n_genes"],
                result.get("composite_q_value", result["overall_p_value"]),
            )
        except Exception as e:
            logger.error("Error generating artifacts for hypothesis %s: %s", hyp_name, e)
            continue

    if all_results:
        results_path = os.path.join(output_dir, "hypothesis_test_results.json")
        save_json(all_results, results_path)
        logger.info("Saved all results to: %s", results_path)

        hallmark_df = tester.compute_hallmark_enrichment(alpha=0.05)
        domain_validation_summary = {
            hk: {
                "domain": hv.get("hypothesis_description", ""),
                "overall_test_method": hv.get("overall_test_method", "composite_signature_pearson_greater"),
                "overall_p_value": hv.get("overall_p_value"),
                "composite_p_value": hv.get("composite_p_value"),
                "composite_q_value": hv.get("composite_q_value"),
                "composite_pearson_r": hv.get("composite_pearson_r"),
                "composite_spearman_rho": hv.get("composite_spearman_rho"),
                "n_significant_fdr": hv.get("n_significant_fdr"),
                "n_significant_within_fdr": hv.get("n_significant_within_fdr"),
                "n_genes": hv.get("n_genes"),
                "overall_significant": hv.get("overall_significant"),
            }
            for hk, hv in all_results.items()
        }
        summary_payload = {
            "primary_model": tester.model_name,
            "fdr_test_sidedness": "one_sided_greater",
            "domain_validation_summary": domain_validation_summary,
            "hypotheses": all_results,
            "hallmark_enrichment": hallmark_df.to_dict(orient="records"),
        }
        summary_path = os.path.join(output_dir, "hypothesis_summary.json")
        save_json(summary_payload, summary_path)
        logger.info("Saved hypothesis summary JSON to: %s", summary_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
