# Shared setup for the Slurm scripts in this directory. Sourced, not run.
# Submit every script from the repository root, e.g. `sbatch scripts/euler/verify.sh`.

set -eu
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ROOT="$PWD"

# CUDA 12.2 supports host GCC up to 12.x, so gcc/12.2.0 (13.x is rejected by nvcc).
module load gcc/12.2.0 nvidia/cuda/12.2.0 cmake

# Instruction-partition GPUs are RTX 4000 Ada (sm_89). Override with CUDA_ARCH=...
CUDA_ARCH="${CUDA_ARCH:-89}"

# Load CUDA modules at context creation so first-launch overhead lands in
# device_setup_ms instead of evolution_ms.
export CUDA_MODULE_LOADING=EAGER

build() {
    cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release \
        ${CUDA_ARCH:+-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH} >/dev/null
    cmake --build "$ROOT/build" -j "${SLURM_CPUS_PER_TASK:-1}"
}

# run_case DIR EXE [key=value ...]
# Writes DIR/phasefield.in (benchmark defaults, then the overrides; the last
# occurrence of a key wins) and runs build/EXE inside DIR. Prints the summary.
run_case() {
    local dir="$1" exe="$2"
    shift 2
    mkdir -p "$dir"
    {
        printf '%s\n' nx=64 ny=64 nz=64 q=20 steps=100 seed=1 \
            alpha=1.0 beta=1.0 gamma=1.0 kappa=2.0 mobility=1.0 dx=2.0 dt=0.1 \
            output_dir=. write_field=false snapshot_interval=0
        printf '%s\n' "$@"
    } > "$dir/phasefield.in"
    if ! (cd "$dir" && "$ROOT/build/$exe" > stdout.txt 2>&1); then
        echo "FAILED: $dir: $(tail -n 1 "$dir/stdout.txt")"
        return 1
    fi
    echo "ok: $dir evolution_ms=$(sed -n 's/^evolution_ms=//p' "$dir/run_summary.txt")"
}
