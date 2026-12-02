#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -J pf-bench-cpu
#SBATCH -t 0-01:30:00
#SBATCH -c 32
#SBATCH -o %x-%j.out -e %x-%j.err
# CPU baselines: serial and OpenMP over grid size, plus OpenMP strong scaling.
source scripts/euler/common.sh
build
lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket)'
R=results/bench_cpu
export OMP_PROC_BIND=close OMP_PLACES=cores

# 1. Grid size, Q = 20. Fewer steps on large grids keeps the serial runs short.
for n in 32 64 96 128 160 192 224 256; do
    steps=50
    [ "$n" -ge 128 ] && steps=10
    run_case "$R/size/n$n-serial" phasefield_cpu nx=$n ny=$n nz=$n q=20 steps=$steps || true
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
    run_case "$R/size/n$n-omp" phasefield_omp \
        nx=$n ny=$n nz=$n q=20 steps=$steps || true
done

# 2. OpenMP strong scaling at 128^3, Q = 20.
for t in 1 2 4 8 16 24 32; do
    for rep in 1 2 3; do
        export OMP_NUM_THREADS=$t
        run_case "$R/threads/t$t-r$rep" phasefield_omp \
            nx=128 ny=128 nz=128 q=20 steps=10 || true
    done
done
