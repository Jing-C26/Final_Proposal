#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-memlimit
#SBATCH -t 0-00:40:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH --mem=48G
#SBATCH -o %x-%j.out -e %x-%j.err
# Largest grid that fits on the GPU. Device memory needed is
# 2 * nx*ny*nz*q * 4 bytes (current + next field), plus nx*ny*nz * 4 for naive.
# Grows N at Q = 20 and Q at N = 128 until cudaMalloc fails.
source scripts/euler/common.sh
build
nvidia-smi --query-gpu=name,memory.total --format=csv
R=results/memlimit

for k in naive fused_soa; do
    for n in 256 320 384 416 448 464 480 496 512 544; do
        run_case "$R/n/n$n-$k" phasefield_cuda nx=$n ny=$n nz=$n q=20 steps=5 \
            cuda_kernel=$k || break
    done
    for q in 128 256 512 768 1024 1088 1152 1216 1280; do
        run_case "$R/q/q$q-$k" phasefield_cuda nx=128 ny=128 nz=128 q=$q steps=5 \
            cuda_kernel=$k || break
    done
done
