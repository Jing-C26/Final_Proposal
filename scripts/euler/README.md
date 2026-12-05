# Euler experiments

Slurm jobs for the CS/ECE 759 Euler cluster. Submit from the repository root; results go to `results/`:

```bash
sbatch scripts/euler/verify.sh     # CPU, OpenMP, and every CUDA kernel agree
sbatch scripts/euler/bench_gpu.sh  # grid size, Q, and block-size sweeps
sbatch scripts/euler/bench_cpu.sh  # serial and OpenMP baselines, thread scaling
sbatch scripts/euler/memlimit.sh   # largest N and Q that fit on the GPU
sbatch scripts/euler/error.sh      # CPU/GPU difference over 3000 steps
sbatch scripts/euler/profile.sh    # nsys / ncu profiles
sbatch scripts/euler/storage.sh    # fp32 vs fp16 vs fixed16 storage: speed, memory, accuracy
```

Copy `results/` back and run `python scripts/plot.py` to write `results/summary.csv` and `results/figures/`.

Shared setup (modules, build, `run_case` helper) is in `common.sh`. `CUDA_ARCH` defaults to 89 (RTX 4000 Ada on the instruction partition); override with e.g. `CUDA_ARCH=86 sbatch ...`.
