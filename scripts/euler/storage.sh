#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-storage
#SBATCH -t 0-01:10:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH --mem=48G
#SBATCH -o %x-%j.out -e %x-%j.err
# 16-bit field storage (cuda_storage = fp16 or fixed16) against FP32 storage:
#   1. speed:    time per step vs N for three kernels, every storage
#   2. memory:   largest N at Q = 20 that fits with 16-bit storage (FP32: memlimit.sh)
#   3. accuracy: difference from the serial CPU over 3000 steps (results/storage/error.csv)
#   4. stalling: mean_phi over 20000 steps (results/storage/long/*/snapshots.csv)
# FP16 is coarse near 1 (spacing 4.9e-4), so late, slow coarsening may stall.
# fixed16 is uniform (3.05e-5) but coarse near 0, so the tiny initial values
# (|eta| <= 1e-3) are quantized and values below ~1.5e-4 cannot grow at first.
source scripts/euler/common.sh
build
nvidia-smi --query-gpu=name,memory.total --format=csv
R=results/storage

# kernel name -> layout/update settings
typeset -A layout=(naive aos fused_soa soa block_fused_soa soa)
typeset -A update=(naive two_pass fused_soa cell_fused block_fused_soa block_fused)

# 1. Speed.
for n in 64 128 192 256 320; do
    for k in naive fused_soa block_fused_soa; do
        for s in fp32 fp16 fixed16; do
            for rep in 1 2 3; do
                run_case "$R/size/n$n-$k-$s-r$rep" phasefield_cuda nx=$n ny=$n nz=$n q=20 \
                    steps=50 cuda_layout=${layout[$k]} cuda_update=${update[$k]} \
                    cuda_storage=$s || true
            done
        done
    done
done

# 2. Memory limit with 16-bit storage (2 bytes per value, two field copies);
# fp16 and fixed16 use the same memory, so only fp16 is run.
for n in 480 512 544 576 608 624 640 656 672 704; do
    run_case "$R/memlimit/n$n" phasefield_cuda nx=$n ny=$n nz=$n q=20 steps=5 \
        cuda_layout=soa cuda_update=cell_fused cuda_storage=fp16 || break
done

# 3. Accuracy against the serial CPU.
common=(nx=48 ny=48 nz=48 q=20 steps=3000 seed=11 snapshot_interval=100 snapshot_fields=true)
run_case "$R/error/cpu" phasefield_cpu "${common[@]}"
for s in fp32 fp16 fixed16; do
    run_case "$R/error/$s" phasefield_cuda "${common[@]}" cuda_layout=soa \
        cuda_update=cell_fused cuda_storage=$s
done
echo "storage,step,max_abs_diff,mean_abs_diff,rms_diff,relative_l2_diff" > "$R/error.csv"
for s in fp32 fp16 fixed16; do
    for f in "$R"/error/cpu/snapshot_*.f32; do
        name="${f:t}"
        step="${${name#snapshot_}%.f32}"
        out="$(build/phasefield_compare "$f" "$R/error/$s/$name" --q 20 --tol 1e-3 || true)"
        v() { printf '%s' "$out" | sed -n "s/^$1=//p"; }
        echo "$s,$((10#$step)),$(v max_abs_diff),$(v mean_abs_diff),$(v rms_diff),$(v relative_l2_diff)" >> "$R/error.csv"
    done
done
grep ',3000,' "$R/error.csv"
rm -f "$R"/error/*/snapshot_*.f32

# 4. Late-stage coarsening: does FP16 rounding stall the slow interface motion?
for s in fp32 fp16 fixed16; do
    run_case "$R/long/$s" phasefield_cuda nx=64 ny=64 nz=64 q=20 steps=20000 seed=3 \
        snapshot_interval=500 snapshot_fields=false cuda_layout=soa \
        cuda_update=cell_fused cuda_storage=$s
done
paste -d, "$R"/long/{fp32,fp16,fixed16}/snapshots.csv | tail -n 5
