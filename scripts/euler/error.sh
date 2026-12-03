#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-error
#SBATCH -t 0-00:40:00
#SBATCH --gres=gpu:1 -c 1
#SBATCH -o %x-%j.out -e %x-%j.err
# CPU/GPU difference over a long run: snapshots every 100 steps, compared to the
# serial CPU snapshots. Writes results/error/error.csv.
source scripts/euler/common.sh
build
R=results/error
common=(nx=48 ny=48 nz=48 q=20 steps=3000 seed=11 snapshot_interval=100 snapshot_fields=true)
run_case "$R/cpu" phasefield_cpu "${common[@]}"
for k in naive fused_soa tiled_soa; do
    run_case "$R/$k" phasefield_cuda "${common[@]}" cuda_kernel=$k
done

echo "kernel,step,max_abs_diff,mean_abs_diff,rms_diff,relative_l2_diff" > "$R/error.csv"
for k in naive fused_soa tiled_soa; do
    for f in "$R"/cpu/snapshot_*.f32; do
        name="${f:t}"
        step="${${name#snapshot_}%.f32}"
        out="$(build/phasefield_compare "$f" "$R/$k/$name" --q 20 --tol 1e-5 || true)"
        v() { printf '%s' "$out" | sed -n "s/^$1=//p"; }
        echo "$k,$((10#$step)),$(v max_abs_diff),$(v mean_abs_diff),$(v rms_diff),$(v relative_l2_diff)" >> "$R/error.csv"
    done
done
cat "$R/error.csv" | tail -n 5
# Keep the mid-plane images and logs; drop the large snapshot fields.
rm -f "$R"/*/snapshot_*.f32
