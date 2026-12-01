# Final Project

## Build

Requirements: CMake 3.18 or newer, a C++17 compiler, and optionally the CUDA Toolkit.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

`phasefield_cpu` (serial reference) is always built. `phasefield_omp` (multi-core CPU) is built when the compiler supports OpenMP, and `phasefield_cuda` is built when the CUDA Toolkit is available.

## Run

Edit `phasefield.in`, then run an executable from the repository root:

```bash
./build/phasefield_cpu
OMP_NUM_THREADS=8 ./build/phasefield_omp
./build/phasefield_cuda
```

The OpenMP thread count comes from `OMP_NUM_THREADS` and is recorded as `threads=` in `run_summary.txt`. The OpenMP solver produces output bitwise identical to the serial solver for any thread count.

The output directory is set by `output_dir` in `phasefield.in`.

## Test case

Copy `test_case/phasefield.in` to the repository root and run either executable. Reference output is stored in `test_case/expected/`.

`final_eta.f32` and `phi_midplane.pgm` are deterministic for the supplied input. The `evolution_ms` value in `run_summary.txt` depends on the hardware and is not expected to match.
