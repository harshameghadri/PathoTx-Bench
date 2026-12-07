#!/bin/bash
#SBATCH --job-name=histoTrain
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --partition=gpu

# Load required modules (adjust for your HPC system)
module load singularity
# module load cuda/12.1

# Set up logging directory
mkdir -p logs

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Check GPU availability
nvidia-smi

# Run training with Singularity container
singularity exec --nv \
    --bind $(pwd):/workspace \
    ${PATHOTX_SIF:-pathotx-bench.sif} \
    bash -c "
        cd /workspace && \
        python src/train_mil.py \
            --config config.yaml \
            --device cuda \
            --split-dir splits/ \
            --run-id slurm_${SLURM_JOB_ID} \
            --epochs 50
    "
TRAIN_EXIT=$?

# Alternative: Run with conda environment (if available on compute nodes)
# source activate pathotx-bench
# python src/train_mil.py --config config.yaml --device cuda --split-dir splits/ --run-id slurm_${SLURM_JOB_ID}

echo "End time: $(date)"
echo "Job completed with exit code: $TRAIN_EXIT"
exit $TRAIN_EXIT