"""
PathoTx-Bench: Histopathology to Gene Expression Mapping Pipeline

A reproducible pipeline for predicting gene expression from histopathology images
using Multi-Instance Learning on TCGA data.
"""

__version__ = "1.0.0"
__author__ = "Sri Harsha Meghadri"

# Core imports for easy access
from . import utils
from . import dataset
from .utils import (
    get_device, 
    set_random_seeds, 
    load_config,
    create_patient_splits,
    compute_correlation_metrics,
    get_samples_for_split,
    EarlyStopping,
    log_system_info
)

__all__ = [
    'utils',
    'dataset', 
    'get_device',
    'set_random_seeds',
    'load_config',
    'create_patient_splits',
    'compute_correlation_metrics',
    'get_samples_for_split',
    'EarlyStopping',
    'log_system_info',
    '__version__'
]