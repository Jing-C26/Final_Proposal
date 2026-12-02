#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-verify
#SBATCH -t 0-00:20:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH -o %x-%j.out -e %x-%j.err
# Correctness: every CUDA kernel and the OpenMP solver against the serial CPU
# reference, on the test case plus shapes that are not multiples of the block size.
source scripts/euler/common.sh
build
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

R=results/verify
rc=0
# check NAME Q key=value...: run cpu, omp, and every CUDA kernel, compare to cpu.
check() {
    local name="$1" q="$2"
    shift 2
    run_case "$R/$name/cpu" phasefield_cpu write_field=true "$@" || rc=1
    run_case "$R/$name/omp" phasefield_omp write_field=true "$@" || rc=1
    for k in naive fused_aos fused_soa tiled_soa; do
        run_case "$R/$name/$k" phasefield_cuda write_field=true cuda_kernel=$k "$@" || rc=1
    done
    for b in omp naive fused_aos fused_soa tiled_soa; do
        if build/phasefield_compare "$R/$name/cpu/final_eta.f32" "$R/$name/$b/final_eta.f32" \
            --q "$q" --tol 1e-5 > "$R/$name/compare_$b.txt"; then r=PASS; else r=FAIL; rc=1; fi
        echo "$name $b: $r $(grep -E '^max_abs_diff=' "$R/$name/compare_$b.txt")"
    done
}

check test_case 20 nx=16 ny=16 nz=16 q=20 steps=160 seed=7
check odd_shape 7 nx=37 ny=19 nz=5 q=7 steps=60 seed=3
check slab 5 nx=40 ny=24 nz=1 q=5 steps=60 seed=4
check tiny_x 4 nx=3 ny=50 nz=6 q=4 steps=40 seed=5 cuda_threads=64

# The serial CPU result should also match the stored reference output.
build/phasefield_compare test_case/expected/final_eta.f32 "$R/test_case/cpu/final_eta.f32" \
    --q 20 --tol 1e-6 | grep -E '^(max_abs_diff|result)='
exit $rc
