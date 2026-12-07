#!/usr/bin/env bash
set -euo pipefail

LOG=bootstrap.log
ERROR_LOG=bootstrap_errors.log

echo "=== PathoTx-Bench Bootstrap Script ===" | tee $LOG
echo "Bootstrap started at $(date)" | tee -a $LOG

# Function to log errors
log_error() {
    echo "ERROR: $1" | tee -a $ERROR_LOG
    echo "ERROR: $1" | tee -a $LOG
}

# Function to handle cleanup
cleanup() {
    if [ -f logs/test.tmp ]; then
        rm logs/test.tmp
    fi
}
trap cleanup EXIT

# 1. Check system requirements
echo "=== Checking system requirements ===" | tee -a $LOG

# Check operating system
OS="$(uname -s)"
case "${OS}" in
    Linux*)     PLATFORM=Linux;;
    Darwin*)    PLATFORM=Mac;;
    CYGWIN*)    PLATFORM=Windows;;
    MINGW*)     PLATFORM=Windows;;
    *)          PLATFORM="UNKNOWN:${OS}"
esac
echo "Platform: $PLATFORM" | tee -a $LOG

# Check for conda/miniforge
if ! command -v conda >/dev/null 2>&1; then
    log_error "conda not found"
    case $PLATFORM in
        Mac)
            echo "For Mac M1/M2: https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh" | tee -a $LOG
            echo "For Mac Intel: https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh" | tee -a $LOG
            ;;
        Linux)
            echo "For Linux: https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" | tee -a $LOG
            ;;
    esac
    exit 1
fi

echo "Conda found: $(conda --version)" | tee -a $LOG

# 2. Create conda environment with error handling
echo "=== Setting up conda environment ===" | tee -a $LOG

if conda env list | grep -q pathotx-bench; then
    echo "Conda environment pathotx-bench already exists" | tee -a $LOG
    
    # Ask user if they want to update
    echo "Do you want to update the existing environment? (y/N):" | tee -a $LOG
    read -r UPDATE_ENV
    if [[ $UPDATE_ENV =~ ^[Yy]$ ]]; then
        echo "Updating conda environment..." | tee -a $LOG
        conda env update -f environment.yml | tee -a $LOG 2>&1 || {
            log_error "Failed to update conda environment"
            exit 1
        }
    fi
else
    echo "Creating conda environment pathotx-bench..." | tee -a $LOG
    conda env create -f environment.yml | tee -a $LOG 2>&1 || {
        log_error "Failed to create conda environment"
        echo "Trying with fallback approach..." | tee -a $LOG
        
        # Fallback: create environment with minimal requirements first
        conda create -n pathotx-bench python=3.10 -y | tee -a $LOG 2>&1 || {
            log_error "Failed to create minimal conda environment"
            exit 1
        }
        
        # Activate and install packages via pip
        source $(conda info --base)/etc/profile.d/conda.sh
        conda activate pathotx-bench
        
        echo "Installing packages via pip..." | tee -a $LOG
        pip install -r requirements.txt | tee -a $LOG 2>&1 || {
            log_error "Failed to install packages via pip"
            exit 1
        }
    }
fi

# 3. Activate environment and test
echo "=== Testing environment ===" | tee -a $LOG

# Activate environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate pathotx-bench || {
    log_error "Failed to activate conda environment"
    exit 1
}

# Test Python packages with detailed error reporting
echo "Testing Python packages..." | tee -a $LOG
python - <<'PY' | tee -a $LOG 2>&1
import sys
import os

print(f"Python: {sys.version}")
print(f"Platform: {sys.platform}")

# Test core packages
packages_to_test = [
    ('numpy', 'NumPy'),
    ('pandas', 'Pandas'),
    ('torch', 'PyTorch'),
    ('torchvision', 'TorchVision'),
    ('sklearn', 'Scikit-learn'),
    ('cv2', 'OpenCV'),
    ('PIL', 'Pillow'),
    ('yaml', 'PyYAML'),
    ('matplotlib', 'Matplotlib'),
]

failed_packages = []

for module_name, display_name in packages_to_test:
    try:
        __import__(module_name)
        print(f"✓ {display_name}: OK")
    except ImportError as e:
        print(f"✗ {display_name}: FAILED - {e}")
        failed_packages.append(display_name)

# Test PyTorch device support
try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if hasattr(torch.backends, 'mps'):
        print(f"MPS available: {torch.backends.mps.is_available()}")
    else:
        print("MPS: Not supported in this PyTorch version")
except Exception as e:
    print(f"PyTorch device test failed: {e}")

# Test optional medical packages
optional_packages = [
    ('openslide', 'OpenSlide'),
    ('staintools', 'StainTools'),
    ('pydicom', 'PyDICOM'),
]

for module_name, display_name in optional_packages:
    try:
        __import__(module_name)
        print(f"✓ {display_name}: OK")
    except ImportError:
        print(f"○ {display_name}: Optional - not installed")

if failed_packages:
    print(f"\nWARNING: Failed to import: {', '.join(failed_packages)}")
    sys.exit(1)
else:
    print("\n✓ All core packages imported successfully")
PY

# Check if Python test passed
if [ $? -ne 0 ]; then
    log_error "Python package testing failed"
    echo "Some packages failed to import. Check $LOG for details." | tee -a $LOG
    exit 1
fi

# 4. Check OpenSlide binary (platform-specific)
echo "=== Checking OpenSlide binary ===" | tee -a $LOG
if command -v openslide-show-properties >/dev/null 2>&1; then
    echo "✓ OpenSlide binary found" | tee -a $LOG
else
    echo "○ OpenSlide binary not found in PATH" | tee -a $LOG
    case $PLATFORM in
        Mac)
            echo "Install with: brew install openslide" | tee -a $LOG
            ;;
        Linux)
            echo "Install with: sudo apt-get install openslide-tools (Ubuntu/Debian)" | tee -a $LOG
            echo "            : sudo yum install openslide-devel (RHEL/CentOS)" | tee -a $LOG
            ;;
    esac
fi

# 5. Create project directories
echo "=== Creating project directories ===" | tee -a $LOG
mkdir -p data/{wsi,tiles,features,expression} manifests logs status splits results/{checkpoints,eval,figures} notebooks tests || {
    log_error "Failed to create directories"
    exit 1
}

# Test write permissions
touch logs/test.tmp || {
    log_error "No write permission in logs directory"
    exit 1
}
rm logs/test.tmp

echo "✓ Directory structure created successfully" | tee -a $LOG

# 6. Install package in development mode
echo "=== Installing package in development mode ===" | tee -a $LOG
pip install -e . | tee -a $LOG 2>&1 || {
    echo "Warning: Failed to install package in development mode" | tee -a $LOG
    echo "You can still run scripts directly from the src/ directory" | tee -a $LOG
}

# 7. Create configuration summary
echo "=== Configuration Summary ===" | tee -a $LOG
python - <<'PY' | tee -a $LOG 2>&1
import platform
import torch
import sys

print(f"System: {platform.platform()}")
print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if hasattr(torch.backends, 'mps'):
    print(f"MPS: {torch.backends.mps.is_available()}")

# Check memory
import psutil
memory_gb = psutil.virtual_memory().total / (1024**3)
print(f"System RAM: {memory_gb:.1f} GB")

if torch.cuda.is_available():
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU Memory: {gpu_memory_gb:.1f} GB")
PY

echo "=== Bootstrap completed successfully ===" | tee -a $LOG
echo "Bootstrap completed at $(date)" | tee -a $LOG

echo ""
echo "🎉 Setup completed successfully!"
echo ""
echo "Next steps:"
echo "1. Activate environment: conda activate pathotx-bench"
echo "2. Test installation: python src/download_tcga.py --help"
echo "3. Download sample data: python src/download_tcga.py --project TCGA-COAD --no-download --out test_manifest.json"
echo ""
echo "For development:"
echo "- Run tests: python -m pytest tests/"
echo "- Code formatting: black src/"
echo "- Linting: flake8 src/"
echo ""
echo "Log files created:"
echo "- Bootstrap log: $LOG"
echo "- Error log: $ERROR_LOG (if any errors occurred)"