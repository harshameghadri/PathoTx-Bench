#!/usr/bin/env python3
"""
Setup script for PathoTx-Bench package.
"""

from setuptools import setup, find_namespace_packages
import os

# Read version from __init__.py
def get_version():
    version_file = os.path.join('src', '__init__.py')
    with open(version_file, 'r') as f:
        for line in f:
            if line.startswith('__version__'):
                return line.split('"')[1]
    return '0.1.0'

# Read README for long description
def get_long_description():
    if os.path.exists('README.md'):
        with open('README.md', 'r', encoding='utf-8') as f:
            return f.read()
    return 'PathoTx-Bench: Histopathology to Gene Expression Mapping Pipeline'

setup(
    name="pathotx-bench",
    version=get_version(),
    author="Sri Harsha Meghadri",
    author_email="harsha@newgenia.com",
    description="PathoTx-Bench: Histopathology to Gene Expression Mapping using Multi-Instance Learning",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/harshameghadri/PathoTx-Bench",
    package_dir={"": "src"},
    packages=find_namespace_packages(where="src"),
    py_modules=[
        "benchmark_suite",
        "dataset",
        "download_tcga",
        "download_tcia_wsi",
        "eval",
        "extract_features",
        "hypothesis_test",
        "import_utils",
        "pair_samples",
        "split_patients",
        "tile_wsi",
        "train_mil",
        "utils",
    ],
    package_data={"pathotx": ["presets/*.yaml"]},
    include_package_data=True,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "scikit-image>=0.21.0",
        "joblib>=1.3.0",
        "threadpoolctl>=3.1.0",
        "pillow>=10.0.0",
        "tifffile>=2023.4.12",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0",
        "marimo>=0.10.0",
        "jinja2>=3.1.0",
        "kaleido>=0.2.1",
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "timm>=0.9.0",
        "transformers>=4.40.0,<5.0.0",
        "opencv-python-headless>=4.8.0",
        "openslide-python>=1.3.0",
        "h5py>=3.9.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "requests>=2.31.0",
        "psutil>=5.9.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "medical": [
            "openslide-python>=1.3.0",
            "staintools>=2.1.2",
        ],
    },
    entry_points={
        "console_scripts": [
            "pathotx=pathotx.cli:main",
        ],
    },
)