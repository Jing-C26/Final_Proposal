# Final Project

## Build

Requirements: CMake 3.18 or newer, a C++17 compiler, and optionally the CUDA Toolkit.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If CUDA is available, both `phasefield_cpu` and `phasefield_cuda` are built. Otherwise, only `phasefield_cpu` is built.

## Run

Edit `phasefield.in`, then run an executable from the repository root:

```bash
./build/phasefield_cpu
./build/phasefield_cuda
```

The output directory is set by `output_dir` in `phasefield.in`.

## Test case

Copy `test_case/phasefield.in` to the repository root and run either executable. Reference output is stored in `test_case/expected/`.

`final_eta.f32` and `phi_midplane.pgm` are deterministic for the supplied input. The `evolution_ms` value in `run_summary.txt` depends on the hardware and is not expected to match.
