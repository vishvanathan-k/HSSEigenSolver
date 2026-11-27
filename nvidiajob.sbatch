#!/bin/bash
#SBATCH --job-name=nvidia_test
#SBATCH --partition=nvgpu
#SBATCH --qos=gpu_dev
#SBATCH --mem=8G
#SBATCH --time=00:10:00

echo "===== NVIDIA GPU TEST ====="
date
hostname

nvidia-smi
./Test ./eigen/halfb5_4k.txt 4096 16 1 5 1 3

echo "Job Completed"