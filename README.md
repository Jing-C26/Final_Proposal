# Final Project

## Build

Requirements: CMake 3.18 or newer, a C++17 compiler, and optionally the CUDA Toolkit.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

`phasefield_cpu` (serial reference) and `phasefield_compare` are always built. `phasefield_omp` (multi-core CPU) is built when the compiler supports OpenMP, and `phasefield_cuda` is built when the CUDA Toolkit is available.

## Run

Edit `phasefield.in`, then run an executable from the repository root:

```bash
./build/phasefield_cpu
OMP_NUM_THREADS=8 ./build/phasefield_omp
./build/phasefield_cuda
```

The OpenMP thread count comes from `OMP_NUM_THREADS` and is recorded as `threads=` in `run_summary.txt`. The OpenMP solver produces output bitwise identical to the serial solver for any thread count.

The output directory is set by `output_dir` in `phasefield.in`.

### CUDA kernel variants

`cuda_kernel` in `phasefield.in` selects the CUDA update (all give the same result):

| Value | Kernels per step | Layout | Notes |
|---|---|---|---|
| `naive` | 2 | cell-major `cell*q + o` | per-cell sum of squares, then one thread per value |
| `fused_aos` | 1 | cell-major | one thread per cell updates all q values; strided loads |
| `fused_soa` | 1 | orientation-major `o*cells + cell` | coalesced loads |
| `tiled_soa` | 1 | orientation-major | `fused_soa` plus a shared-memory x/y tile with periodic halo |

`cuda_threads` sets threads per block (multiple of 32; fused/tiled use 32 x `cuda_threads/32` blocks). Set `write_field = false` to skip `final_eta.f32` in benchmark runs. CUDA runs also record the device name, memory, and peak bandwidth in `run_summary.txt`.

## Outputs

| File | Contents |
|---|---|
| `final_eta.f32` | Final field, raw little-endian float32, index `((z*ny + y)*nx + x)*q + orientation` |
| `phi_midplane.pgm` | Gray-scale image of φ = Σ η² on the middle z-plane |
| `run_summary.txt` | Parameters, stage timings, and mean φ |
| `snapshots.csv` | `step,time,mean_phi` at every snapshot (only when snapshots are enabled) |
| `snapshot_<step>.f32` | Full field at every snapshot, same layout as `final_eta.f32` (only when `snapshot_fields = true`) |

### Stage timings in `run_summary.txt`

All times are wall-clock milliseconds.

| Key | Meaning |
|---|---|
| `init_ms` | Creating the random initial field on the host |
| `device_setup_ms` | CUDA only: context creation and device allocation |
| `h2d_ms` | CUDA only: copying the initial field to the GPU |
| `evolution_ms` | The time-step loop only, excluding snapshots and transfers. Use this for solver speedups |
| `snapshot_ms` | Snapshot copies (device-to-host for CUDA), mean-φ calculation, and file writes |
| `d2h_ms` | CUDA only: copying the final field back to the host |
| `analysis_ms` | Final mean-φ and mid-plane analysis |
| `output_ms` | Writing `final_eta.f32` and `phi_midplane.pgm` |
| `total_ms` | Whole program after reading `phasefield.in` |

### Snapshots

Set `snapshot_interval` in `phasefield.in` to record the state every N steps (0 disables snapshots). Step 0 and every multiple of N are logged to `snapshots.csv`. Set `snapshot_fields = false` to keep only the CSV log, since each field file is `nx*ny*nz*q*4` bytes.

## Comparing two fields

`phasefield_compare` reports the difference between two raw float32 files, such as CPU and CUDA results:

```bash
./build/phasefield_compare cpu_out/final_eta.f32 cuda_out/final_eta.f32 --q 20 --tol 1e-5
```

It prints the maximum, mean, RMS, and relative L2 differences, where the largest difference occurs (cell and orientation when `--q` is given), and how many values exceed the tolerance. The exit status is 0 when every value agrees within the tolerance, 1 when it does not or a value is NaN or infinite, and 2 for usage or file errors.

To track how the CPU/GPU difference grows over time, run both backends with the same `snapshot_interval` into different `output_dir`s and compare matching snapshot files:

```bash
for f in cpu_out/snapshot_*.f32; do
    echo "$(basename "$f"): $(./build/phasefield_compare "$f" "cuda_out/$(basename "$f")" | grep max_abs_diff=)"
done
```

## Test case

Copy `test_case/phasefield.in` to the repository root and run any solver executable. Reference output is stored in `test_case/expected/`.

`final_eta.f32` and `phi_midplane.pgm` are deterministic for the supplied input. Timing values in `run_summary.txt` depend on the hardware and are not expected to match, and the reference summary predates the per-stage timing keys.
