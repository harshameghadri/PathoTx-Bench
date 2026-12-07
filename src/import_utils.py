#!/usr/bin/env python3
"""
Import utilities for robust module importing across different execution contexts.
"""

import sys
import os
from pathlib import Path

def setup_imports():
    """
    Setup import paths to allow importing src modules regardless of execution context.
    This ensures scripts work whether run from project root, src directory, or installed as package.
    """
    # Get the directory containing this file (src/)
    src_dir = Path(__file__).parent
    
    # Get the project root directory
    project_root = src_dir.parent
    
    # Add both to Python path if not already present
    paths_to_add = [str(project_root), str(src_dir)]
    
    for path in paths_to_add:
        if path not in sys.path:
            sys.path.insert(0, path)

# Call setup_imports when this module is imported
setup_imports()

def safe_import_from_src(module_name, items=None):
    """
    Safely import from src modules with fallback mechanisms.
    
    Args:
        module_name: Name of the module (e.g., 'utils', 'dataset')
        items: List of specific items to import, or None for the module itself
    
    Returns:
        Imported module or dictionary of imported items
    """
    # Try different import patterns
    import_patterns = [
        f"src.{module_name}",  # When run as package
        f"{module_name}",      # When run from src directory
    ]
    
    imported_module = None
    
    for pattern in import_patterns:
        try:
            imported_module = __import__(pattern, fromlist=[''])
            break
        except ImportError:
            continue
    
    if imported_module is None:
        raise ImportError(f"Could not import {module_name} from src")
    
    if items is None:
        return imported_module
    
    # Return dictionary of requested items
    result = {}
    for item in items:
        if hasattr(imported_module, item):
            result[item] = getattr(imported_module, item)
        else:
            raise ImportError(f"Cannot import {item} from {module_name}")
    
    return result