#!/usr/bin/env python3
"""
Setup script for PathoTx-Bench package.
"""

from setuptools import setup, find_packages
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
    description="PathoTx-Bench: Histopathology to Gene Expression Mapping using Multi-Instance Learning",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/harshameghadri/PathoTx-Bench",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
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
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.5.0",
        "scipy>=1.9.0",
        "scikit-learn>=1.1.0",
        "scikit-image>=0.19.0",
        "joblib>=1.3.0",
        "threadpoolctl>=3.1.0",
        "pillow>=9.0.0",
        "tifffile>=2023.4.12",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.15.0",
        "marimo>=0.10.0",
        "jinja2>=3.1.0",
        "kaleido>=0.2.1",
        "torch>=1.13.0",
        "torchvision>=0.14.0",
        "timm>=0.6.12",
        "transformers>=4.40.0,<5.0.0",
        "pytorch-lightning>=1.8.0",
        "albumentations>=1.3.0",
        "opencv-python-headless>=4.8.0",
        "h5py>=3.7.0",
        "zarr>=2.12.0",
        "pyyaml>=6.0",
        "tqdm>=4.64.0",
        "requests>=2.28.0",
        "click>=8.0.0",
        "wandb>=0.13.0",
        "psutil>=5.9.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.991",
            "pre-commit>=2.20.0",
        ],
        "medical": [
            "openslide-python>=1.2.0",
            "pydicom>=2.3.0",
            "staintools>=2.1.2",
        ],
        "cloud": [
            "boto3>=1.26.0",
            "minio>=7.1.0",
            "gdown>=4.5.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "pathotx=pathotx.cli:main",
        ],
    },
)