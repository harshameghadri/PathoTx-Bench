#!/usr/bin/env python3
"""
Utility functions for the pathotx-bench pipeline.
"""

import os
import json
import logging
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import yaml

def set_random_seeds(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # For MPS
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def get_device(device='auto'):
    """Get the best available device."""
    if device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA: {torch.cuda.get_device_name()}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("Using Apple Metal Performance Shaders (MPS)")
        else:
            device = torch.device('cpu')
            print("Using CPU")
    else:
        device = torch.device(device)
    
    return device

def load_config(config_path):
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logging.error(f"Error loading config from {config_path}: {e}")
        return {}

def save_json(data, filepath):
    """Save data as JSON file."""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        logging.error(f"Error saving JSON to {filepath}: {e}")
        return False

def load_json(filepath):
    """Load data from JSON file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Error loading JSON from {filepath}: {e}")
        return None

def ensure_dir(directory):
    """Ensure directory exists."""
    os.makedirs(directory, exist_ok=True)
    return directory

def get_tcga_barcode(identifier, allow_opaque_ids: bool = False):
    """Extract standardized TCGA barcode, or preserve opaque IDs when allow_opaque_ids=True."""
    import re
    
    if identifier is None:
        return None
    if isinstance(identifier, float) and np.isnan(identifier):
        return None

    raw = str(identifier).strip()
    if not raw or raw.lower() in {'nan', 'none', 'null'}:
        return None

    upper_id = raw.upper()
    
    # Full TCGA barcode pattern: TCGA-XX-XXXX-XXX-XX-XXXX-XX
    # We want the patient barcode: TCGA-XX-XXXX
    tcga_pattern = r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})'
    match = re.search(tcga_pattern, upper_id)
    
    if match:
        return match.group(1)
    
    # Fallback for non-standard formats
    if upper_id.startswith('TCGA'):
        # Try to extract first 12 characters if it looks like TCGA format
        clean_id = upper_id.replace('_', '-').replace('.', '-')
        parts = clean_id.split('-')
        if len(parts) >= 3 and parts[1] and parts[2]:
            return f"TCGA-{parts[1]}-{parts[2]}"
    
    # Accept bare sample/patient strings without the TCGA- prefix (e.g. A6-2671-01A or A6-2671)
    bare_match = re.match(r'^([A-Z0-9]{2}-[A-Z0-9]{4})(?:-[0-9]{2}[A-Z])?(?=$|[^A-Z0-9])', upper_id)
    if bare_match:
        return f"TCGA-{bare_match.group(1)}"
    
    if allow_opaque_ids:
        return raw

    return None


def resolve_patient_identifier(identifier, allow_opaque_ids: bool = True):
    """Resolve patient identifier to TCGA 12-char barcode or opaque cohort ID."""
    return get_tcga_barcode(identifier, allow_opaque_ids=allow_opaque_ids)

def filter_star_header_rows(expr_df):
    """
    Filter out non-gene STAR count header/metadata rows.
    Removes rows where gene ID or index starts with 'N_' (e.g. N_unmapped, N_multimapping, N_noFeature, N_ambiguous).
    """
    if expr_df is None or expr_df.empty:
        return expr_df
    
    # Filter by index
    if expr_df.index is not None:
        mask = ~expr_df.index.astype(str).str.startswith('N_')
        expr_df = expr_df[mask]
    
    # Filter by gene_id column if present
    if 'gene_id' in expr_df.columns:
        mask = ~expr_df['gene_id'].astype(str).str.startswith('N_')
        expr_df = expr_df[mask]
        
    return expr_df

def load_gencode_gene_map(tsv_path):
    """Parse gene_id -> {'gene_name', 'gene_type'} from a STAR .tsv file, stripping N_* rows."""
    df = pd.read_csv(
        tsv_path,
        sep='\t',
        comment='#',
        usecols=lambda col: col in {'gene_id', 'gene_name', 'gene_type'},
        dtype=str,
    )
    df = filter_star_header_rows(df)
    if df is None or df.empty or 'gene_id' not in df.columns:
        return {}

    gene_ids = df['gene_id'].fillna('').astype(str).str.strip()
    gene_names = (
        df['gene_name'].fillna('').astype(str).str.strip()
        if 'gene_name' in df.columns
        else [''] * len(df)
    )
    gene_types = (
        df['gene_type'].fillna('').astype(str).str.strip()
        if 'gene_type' in df.columns
        else [''] * len(df)
    )

    return {
        gid: {'gene_name': gname, 'gene_type': gtype}
        for gid, gname, gtype in zip(gene_ids, gene_names, gene_types)
        if gid and not gid.startswith('N_')
    }

def load_expression_data(expr_file_path, transform='log2_tpm_plus1', count_col='tpm_unstranded'):
    """Load and process gene expression data with STAR count header filtering."""
    try:
        # Load expression data
        if expr_file_path.endswith('.csv'):
            expr_df = pd.read_csv(expr_file_path, comment='#')
        elif expr_file_path.endswith('.tsv'):
            expr_df = pd.read_csv(expr_file_path, sep='\t', comment='#')
        elif expr_file_path.endswith('.txt') or expr_file_path.endswith('.txt.gz'):
            expr_df = pd.read_csv(expr_file_path, sep='\t', comment='#', compression='gzip' if expr_file_path.endswith('.gz') else None)
        else:
            raise ValueError(f"Unsupported file format: {expr_file_path}")
        
        # Universal filtering of non-gene STAR count header rows (N_unmapped, N_multimapping, etc.)
        expr_df = filter_star_header_rows(expr_df)
        
        if len(expr_df.columns) > 1 and expr_df.index.name != expr_df.columns[0]:
            first_col = expr_df.columns[0]
            if not pd.api.types.is_numeric_dtype(expr_df[first_col]):
                expr_df = expr_df.set_index(first_col)
        
        # Filter non-gene header rows from index
        expr_df = filter_star_header_rows(expr_df)
        
        # Explicitly select count_col (e.g. tpm_unstranded in GDC STAR TSVs) when present
        if count_col and count_col in expr_df.columns:
            expr_df = expr_df[[count_col]].apply(pd.to_numeric, errors='coerce')
        else:
            # Keep numeric columns if unstranded or TPM is present
            numeric_cols = expr_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                expr_df = expr_df[numeric_cols]
        
        # Apply transformation
        if transform == 'log2_tpm_plus1':
            expr_df = np.log2(expr_df + 1)
        elif transform == 'log_tpm_plus1':
            expr_df = np.log(expr_df + 1)
        elif transform == 'zscore':
            expr_df = (expr_df - expr_df.mean()) / expr_df.std()
        elif transform != 'none':
            logging.warning(f"Unknown transform: {transform}, using raw data")
        
        return expr_df
        
    except Exception as e:
        logging.error(f"Error loading expression data from {expr_file_path}: {e}")
        return None

def filter_top_variable_genes(expr_df, n_genes=1000):
    """Filter to top N most variable genes."""
    try:
        # Calculate variance across samples
        gene_var = expr_df.var(axis=1)
        
        # Sort by variance and take top N
        top_genes = gene_var.nlargest(n_genes).index
        
        return expr_df.loc[top_genes]
        
    except Exception as e:
        logging.error(f"Error filtering genes: {e}")
        return expr_df

def _get_patient_column(paired_df):
    """Return patient identifier column ('patient_barcode', falling back to 'standard_barcode')."""
    if 'patient_barcode' in paired_df.columns:
        return 'patient_barcode'
    if 'standard_barcode' in paired_df.columns:
        return 'standard_barcode'
    raise KeyError("paired_df must contain 'patient_barcode' or 'standard_barcode'")

def create_patient_splits(paired_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                         stratify_col=None, random_seed=42):
    """Create patient-wise train/val/test splits."""
    
    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    
    # Get unique patients
    patient_col = _get_patient_column(paired_df)
    patients = paired_df[patient_col].unique()
    n_patients = len(patients)
    
    # Set random seed
    np.random.seed(random_seed)
    
    if stratify_col and stratify_col in paired_df.columns:
        # Stratified split (if we have clinical data)
        from sklearn.model_selection import train_test_split
        
        # Get stratification values for each patient
        patient_strata = paired_df.groupby(patient_col)[stratify_col].first()
        
        # Split patients
        train_patients, temp_patients = train_test_split(
            patients, test_size=(val_ratio + test_ratio),
            stratify=patient_strata, random_state=random_seed
        )
        
        val_patients, test_patients = train_test_split(
            temp_patients, test_size=test_ratio/(val_ratio + test_ratio),
            stratify=patient_strata[temp_patients], random_state=random_seed
        )
        
    else:
        # Random split
        shuffled_patients = np.random.permutation(patients)
        
        n_train = int(n_patients * train_ratio)
        n_val = int(n_patients * val_ratio)
        
        train_patients = shuffled_patients[:n_train]
        val_patients = shuffled_patients[n_train:n_train + n_val]
        test_patients = shuffled_patients[n_train + n_val:]
    
    # Create split dictionaries
    splits = {
        'train': train_patients.tolist(),
        'val': val_patients.tolist(),
        'test': test_patients.tolist()
    }
    
    # Log split information
    logging.info(f"Patient splits: train={len(train_patients)}, val={len(val_patients)}, test={len(test_patients)}")
    
    return splits

def get_samples_for_split(paired_df, patient_list):
    """Get all samples for patients in the given list."""
    patient_col = _get_patient_column(paired_df)
    mask = paired_df[patient_col].isin(patient_list)
    return paired_df[mask]

def compute_correlation_metrics(y_true, y_pred):
    """Compute one-sided (alternative='greater') correlation metrics cleanly."""
    import math
    from scipy.stats import pearsonr, spearmanr, t as student_t

    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=float).ravel()

    # Remove NaN and infinite values
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    y_true_clean = y_true_arr[mask]
    y_pred_clean = y_pred_arr[mask]
    n_samples = int(len(y_true_clean))

    if n_samples < 3 or np.std(y_true_clean) <= 1e-12 or np.std(y_pred_clean) <= 1e-12:
        return {
            'pearson': 0.0,
            'pearson_p': 1.0,
            'spearman': 0.0,
            'spearman_p': 1.0,
            'n_samples': n_samples,
        }

    try:
        pearson_r, pearson_p = pearsonr(y_true_clean, y_pred_clean, alternative="greater")
    except TypeError:
        pearson_r, p_two = pearsonr(y_true_clean, y_pred_clean)
        if np.isfinite(pearson_r) and np.isfinite(p_two):
            pearson_p = p_two / 2.0 if pearson_r >= 0 else 1.0 - p_two / 2.0
        else:
            pearson_r, pearson_p = 0.0, 1.0

    try:
        spearman_r, spearman_p = spearmanr(y_true_clean, y_pred_clean, alternative="greater")
    except TypeError:
        spearman_r, _ = spearmanr(y_true_clean, y_pred_clean)
        if not np.isfinite(spearman_r):
            spearman_r, spearman_p = 0.0, 1.0
        elif spearman_r >= 1.0 - 1e-12:
            spearman_p = 0.0
        elif spearman_r <= -1.0 + 1e-12:
            spearman_p = 1.0
        else:
            t_stat = float(spearman_r) * math.sqrt((n_samples - 2) / max(1e-12, 1.0 - float(spearman_r) ** 2))
            spearman_p = float(student_t.sf(t_stat, df=n_samples - 2))

    pearson_r = 0.0 if not np.isfinite(pearson_r) else float(pearson_r)
    pearson_p = 1.0 if not np.isfinite(pearson_p) else float(np.clip(pearson_p, 0.0, 1.0))
    spearman_r = 0.0 if not np.isfinite(spearman_r) else float(spearman_r)
    spearman_p = 1.0 if not np.isfinite(spearman_p) else float(np.clip(spearman_p, 0.0, 1.0))

    return {
        'pearson': pearson_r,
        'pearson_p': pearson_p,
        'spearman': spearman_r,
        'spearman_p': spearman_p,
        'n_samples': n_samples,
    }


def apply_fdr_correction(p_values, alpha=0.05):
    """Apply Benjamini-Hochberg FDR correction and return (rejected, q_values)."""
    p_arr = np.asarray(p_values, dtype=float).ravel()
    n = int(p_arr.size)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)

    p_clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 1.0)
    sorted_indices = np.argsort(p_clean)
    sorted_p = p_clean[sorted_indices]
    ranks = np.arange(1, n + 1, dtype=float)

    raw_q = sorted_p * n / ranks
    monotone_q = np.clip(np.minimum.accumulate(raw_q[::-1])[::-1], 0.0, 1.0)
    q_values = np.empty(n, dtype=float)
    q_values[sorted_indices] = monotone_q

    corrected_alpha = alpha * ranks / n
    significant = sorted_p <= corrected_alpha
    rejected = np.zeros(n, dtype=bool)
    if np.any(significant):
        max_k = int(np.max(np.where(significant)[0]))
        rejected[sorted_indices[:max_k + 1]] = True

    return rejected, q_values


def benjamini_hochberg_correction(p_values, alpha=0.05):
    """Apply Benjamini-Hochberg FDR correction and return boolean rejection mask."""
    rejected, _ = apply_fdr_correction(p_values, alpha=alpha)
    return rejected

def create_status_file(step_name, status, details=None):
    """Create status file for pipeline tracking."""
    status_info = {
        'step': step_name,
        'status': status,  # 'ok', 'error', 'running'
        'timestamp': pd.Timestamp.now().isoformat(),
        'details': details or {}
    }
    
    status_dir = 'status'
    os.makedirs(status_dir, exist_ok=True)
    
    status_file = os.path.join(status_dir, f"{step_name}.json")
    save_json(status_info, status_file)
    
    return status_file

class EarlyStopping:
    """Early stopping callback."""
    
    def __init__(self, patience=7, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        return self.counter >= self.patience
    
    def save_checkpoint(self, model):
        if self.restore_best_weights:
            self.best_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    
    def restore(self, model):
        if self.restore_best_weights and self.best_weights is not None:
            model.load_state_dict(self.best_weights)

def load_and_process_expression_data(expr_dir, paired_df, transform='log2_tpm_plus1', top_genes=1000, train_patients=None):
    """
    Load and process expression data from TCGA files.
    
    Args:
        expr_dir: Directory containing expression files
        paired_df: DataFrame with paired WSI-expression data
        transform: Data transformation to apply
        top_genes: Number of most variable genes to keep
        train_patients: Optional iterable of training patient barcodes to compute
            z-score parameters and gene variance ranking strictly without test leakage
    
    Returns:
        DataFrame with processed expression data (genes x samples)
    """
    import glob
    
    # Get deterministic sorted list of expression files
    expr_patterns = [
        os.path.join(expr_dir, "*.txt.gz"),
        os.path.join(expr_dir, "*.txt"), 
        os.path.join(expr_dir, "*.tsv.gz"),
        os.path.join(expr_dir, "*.tsv")
    ]
    
    expr_files = []
    for pattern in expr_patterns:
        expr_files.extend(glob.glob(pattern))
    expr_files = sorted(set(expr_files))
    
    if not expr_files:
        raise FileNotFoundError(f"No expression files found in {expr_dir}")
    
    logging.info(f"Found {len(expr_files)} expression files")
    
    # Build filename -> patient barcode mapping FIRST (handles UUID filenames)
    patient_col = _get_patient_column(paired_df)
    paired_barcodes = [str(bc).strip() for bc in paired_df[patient_col].dropna().tolist()]
    paired_barcode_set = set(paired_barcodes)
    
    filename_to_barcode = {}
    for fname_col in ('rna_filename', 'expr_file', 'expression_filename', 'file_name_expr', 'file_name'):
        if fname_col in paired_df.columns:
            for _, row in paired_df.iterrows():
                fname = row.get(fname_col)
                bc = row.get(patient_col)
                if pd.notna(fname) and pd.notna(bc):
                    fname_str = str(fname).strip()
                    bc_str = str(bc).strip()
                    if fname_str and bc_str:
                        filename_to_barcode.setdefault(fname_str, bc_str)
                        filename_to_barcode.setdefault(os.path.basename(fname_str), bc_str)
    
    # Load and combine expression data
    expr_data_list = []
    sample_names = []
    seen_samples = set()
    
    # Process all files but with memory-efficient batching
    batch_size = min(100, len(expr_files))  # Configurable batch size
    logging.info(f"Processing {len(expr_files)} files in batches of {batch_size}")
    
    for i, expr_file in enumerate(expr_files):
        try:
            filename = os.path.basename(expr_file)
            
            # Resolve UUID filenames via paired_df first, falling back to barcode parsing or opaque stem
            sample_barcode = filename_to_barcode.get(filename)
            if sample_barcode is None:
                sample_barcode = get_tcga_barcode(filename)
                if sample_barcode is not None:
                    exact_match = sample_barcode in paired_barcode_set
                    prefix_matches = [bc for bc in paired_barcodes if bc.startswith(sample_barcode)]
                    if not exact_match and not prefix_matches:
                        continue
                    if not exact_match and prefix_matches:
                        sample_barcode = prefix_matches[0]
                else:
                    stem_candidate = filename
                    for ext in ('.tsv.gz', '.txt.gz', '.tsv', '.txt', '.csv'):
                        if stem_candidate.endswith(ext):
                            stem_candidate = stem_candidate[:-len(ext)]
                            break
                    if stem_candidate in paired_barcode_set:
                        sample_barcode = stem_candidate
                    else:
                        continue
            
            if sample_barcode in seen_samples:
                continue
            
            # Load expression data (preferring tpm_unstranded over raw read counts)
            expr_df = load_expression_data(expr_file, transform='none', count_col='tpm_unstranded')
            
            if expr_df is not None and not expr_df.empty and len(expr_df.columns) > 0:
                expr_series = expr_df.iloc[:, 0]
                if expr_series.index.duplicated().any():
                    expr_series = expr_series[~expr_series.index.duplicated(keep='first')]
                expr_data_list.append(expr_series)
                sample_names.append(sample_barcode)
                seen_samples.add(sample_barcode)
                
                if len(expr_data_list) % 10 == 0:
                    logging.info(f"Loaded {len(expr_data_list)} expression samples...")
                        
        except Exception as e:
            logging.warning(f"Error loading {expr_file}: {e}")
            continue
    
    if not expr_data_list:
        raise ValueError("No valid expression data could be loaded")
    
    # Combine into DataFrame (genes x samples) and deduplicate columns cleanly
    expr_combined = pd.concat(expr_data_list, axis=1)
    expr_combined.columns = sample_names
    expr_combined = expr_combined.loc[:, ~expr_combined.columns.duplicated(keep='first')]
    
    # Universal filtering of non-gene STAR count header rows
    expr_combined = filter_star_header_rows(expr_combined)
    
    # Remove genes with too many missing values
    missing_threshold = 0.5
    gene_missing_frac = expr_combined.isna().sum(axis=1) / len(expr_combined.columns)
    valid_genes = gene_missing_frac < missing_threshold
    expr_combined = expr_combined[valid_genes]
    
    # Fill remaining missing values with gene median (then 0.0 fallback so 0 NaNs remain)
    row_medians = expr_combined.median(axis=1).fillna(0.0)
    expr_combined = expr_combined.where(expr_combined.notna(), row_medians, axis=0).fillna(0.0)
    
    # Determine training columns for leak-free normalization & gene selection
    if train_patients is not None:
        train_set = set(train_patients)
        train_cols = [c for c in expr_combined.columns if c in train_set]
        if not train_cols:
            raise ValueError("None of train_patients matched loaded expression sample columns")
    else:
        train_cols = list(expr_combined.columns)
    
    # Apply transformation
    if transform == 'log2_tpm_plus1':
        expr_combined = np.log2(expr_combined + 1)
    elif transform == 'log_tpm_plus1':
        expr_combined = np.log(expr_combined + 1)
    elif transform == 'zscore':
        # Z-score normalize across samples for each gene (axis=1) using train_cols stats
        ddof = 1 if len(train_cols) > 1 else 0
        gene_mean = expr_combined[train_cols].mean(axis=1)
        gene_std = expr_combined[train_cols].std(axis=1, ddof=ddof).replace(0, 1.0).fillna(1.0)
        expr_combined = expr_combined.sub(gene_mean, axis=0).div(gene_std, axis=0)
    elif transform == 'zscore_samples':
        # Z-score normalize across genes for each sample (axis=0)
        sample_std = expr_combined.std(axis=0).replace(0, 1.0).fillna(1.0)
        expr_combined = (expr_combined - expr_combined.mean(axis=0)) / sample_std
    
    # Filter to top variable genes (ranked strictly on train_cols when train_patients provided)
    if top_genes and top_genes < len(expr_combined):
        if train_patients is not None:
            ddof = 1 if len(train_cols) > 1 else 0
            gene_var = expr_combined[train_cols].var(axis=1, ddof=ddof)
            selected_genes = gene_var.nlargest(top_genes).index
            expr_combined = expr_combined.loc[selected_genes]
        else:
            expr_combined = filter_top_variable_genes(expr_combined, top_genes)
    
    logging.info(f"Final expression data shape: {expr_combined.shape}")
    return expr_combined

def log_system_info():
    """Log system information for reproducibility."""
    import platform
    import psutil
    
    info = {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_gb': round(psutil.virtual_memory().total / (1024**3), 2),
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'mps_available': hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    }
    
    if torch.cuda.is_available():
        info['gpu_name'] = torch.cuda.get_device_name()
        info['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    
    logging.info(f"System info: {json.dumps(info, indent=2)}")
    return info