#!/bin/bash
#SBATCH --job-name=amd_gpu_test
#SBATCH --partition=amdgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --qos=gpu_dev


echo "AMD GPU Test Started: $(date)"
hostname

rocminfo
rocm-smi
./Test MatrixData/tridiagonal_126.txt 126 8 2 1 4 3

echo "AMD GPU Test Completed: $(date)"