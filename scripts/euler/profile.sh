#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-profile
#SBATCH -t 0-00:30:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH -o %x-%j.out -e %x-%j.err
# Per-kernel profiles at 128^3, Q = 20. Open the .nsys-rep / .ncu-rep files in
# Nsight Systems / Nsight Compute on a laptop. Either tool may be missing or may
# not support the GPU model; failures are reported and skipped.
source scripts/euler/common.sh
build
R=results/profile
mkdir -p "$R"
for k in naive fused_aos fused_soa tiled_soa; do
    run_case "$R/$k" phasefield_cuda nx=128 ny=128 nz=128 q=20 steps=20 cuda_kernel=$k
    if command -v nsys >/dev/null; then
        (cd "$R/$k" && nsys profile -f true -o "nsys_$k" --stats=true \
            "$ROOT/build/phasefield_cuda" > nsys.txt 2>&1) || echo "nsys failed for $k"
    fi
    if command -v ncu >/dev/null; then
        (cd "$R/$k" && ncu -f -o "ncu_$k" --launch-skip 4 --launch-count 2 \
            --section SpeedOfLight --section MemoryWorkloadAnalysis \
            "$ROOT/build/phasefield_cuda" > ncu.txt 2>&1 &&
            ncu -i "ncu_$k.ncu-rep" --page details > ncu_details.txt 2>&1) ||
            echo "ncu failed for $k (see $R/$k/ncu.txt)"
    fi
done
