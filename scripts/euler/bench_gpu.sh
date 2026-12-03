#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-bench-gpu
#SBATCH -t 0-00:40:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH -o %x-%j.out -e %x-%j.err
# GPU performance sweeps. Each case runs 3 times; plot.py takes the median.
# Compare per-step time (evolution_ms / steps), since step counts differ by size.
source scripts/euler/common.sh
build
nvidia-smi --query-gpu=name,memory.total --format=csv
R=results/bench_gpu

# 1. Grid size, Q = 20, every kernel.
for n in 32 64 96 128 160 192 224 256; do
    for k in naive fused_aos fused_soa tiled_soa; do
        for rep in 1 2 3; do
            run_case "$R/size/n$n-$k-r$rep" phasefield_cuda nx=$n ny=$n nz=$n q=20 \
                steps=50 cuda_kernel=$k || true
        done
    done
done

# 2. Number of orientations Q at 128^3.
for q in 4 8 16 24 32 48 64; do
    for k in naive fused_aos fused_soa tiled_soa; do
        for rep in 1 2 3; do
            run_case "$R/q/q$q-$k-r$rep" phasefield_cuda nx=128 ny=128 nz=128 q=$q \
                steps=50 cuda_kernel=$k || true
        done
    done
done

# 3. Threads per block at 128^3, Q = 20.
for t in 32 64 128 256 512 1024; do
    for k in naive fused_aos fused_soa tiled_soa; do
        for rep in 1 2 3; do
            run_case "$R/block/t$t-$k-r$rep" phasefield_cuda nx=128 ny=128 nz=128 q=20 \
                steps=50 cuda_kernel=$k cuda_threads=$t || true
        done
    done
done
