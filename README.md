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

### CUDA strategies

Select layout, update, and block size independently in `phasefield.in`:

```ini
[CUDA]
cuda_layout = soa
cuda_update = cell_fused
cuda_threads = 256
```

| Setting | Choices |
|---|---|
| `cuda_layout` | `aos` (cell-major, default) or `soa` (orientation-major) |
| `cuda_update` | `two_pass` computes sums separately, `block_fused` shares sums within blocks, `cell_fused` updates all orientations per thread, and `tiled` stages x/y neighbors with a periodic halo |
| `cuda_threads` | A multiple of 32 from 32 to 1024, default 256 |
| `cuda_storage` | `fp32` (default), `fp16` (half precision), or `fixed16` (16-bit fixed point) |

Both layouts work with every update. `block_fused` requires `Q <= cuda_threads`.

`cuda_storage` selects the CUDA field representation for the entire run.
The `fp16` and `fixed16` modes halve the two device field buffers and transfer
full fields as 16-bit values in both directions. CPU statistics decode values
as needed and matching 16-bit output can write the downloaded words directly.
The evolution kernels convert each loaded value to FP32 for the arithmetic
and round the result on writeback. Full-field output uses the device field
values, including for the step-zero snapshot.

| Storage | Encoding | Spacing | Weak spot |
|---|---|---|---|
| `fp16` | IEEE half | 4.9e-4 for η in [0.5, 1) | slow late coarsening: small updates near η = 1 round away |
| `fixed16` | `uint16` = η × 32768, range [0, 2) | 3.05e-5 everywhere | early growth: the initial values (≤ 1e-3) are quantized, and η below ~1.5e-4 cannot grow on its own |

Compare against the FP32 run with `phasefield_compare` and a looser tolerance;
`scripts/euler/storage.sh` measures speed, memory and accuracy for all three.
The default `auto` chooses `block_fused` when it fits and `two_pass`
otherwise. SoA is converted on the GPU when loading or writing a full field.
Snapshot and final binary layouts use the same cell-major interface.

The Euler scripts' existing `cuda_kernel` aliases still work when neither
`cuda_layout` nor `cuda_update` is supplied. Set `write_field = false`
to omit the final field. When snapshots contain field or orientation data,
the solver then saves the final step as a snapshot even off interval.
CUDA runs record the effective strategy, device, and memory in `run_summary.txt`.

```bash
python tools/benchmark_cuda_strategies.py build combinations.csv --n 64 128 --q 20 40 --threads 128 256
```

### Run under a CUDA memory budget

Set `cuda_memory_limit_mib` in `phasefield.in` to a positive limit for the
solver's GPU buffers. The default, `0`, uses the normal unlimited path.
The effective budget is the smaller of the requested limit and available
device memory. CUDA context and driver memory are outside this accounting.

When both dense fields fit, the normal CUDA update runs without staging.
Otherwise the full current and next fields stay in host memory. CUDA
processes tiles with a one-cell periodic halo on each split axis and the
largest slab along z that fits, splitting y or x if necessary. Every tile
reads the same old field. The whole field advances only after all tiles
have finished. Streamed evolution supports all three field storage encodings;
the tiles cross the host?device link in the selected encoding.

When sparse evolution is enabled, a streamed run can still switch the
whole grid to sparse CUDA storage after the normal checks, provided the
new buffers fit the limit. If sparse buffer growth would exceed the budget,
the solver continues in streamed mode from the last completed sparse state.
The run summary records the effective limit, number of streamed steps, tile
dimensions and device allocation. Streaming trades GPU memory for host
memory and transfers at every time step.

### Whole-grid sparse CUDA evolution

Sparse evolution is opt-in and requires `cuda_storage = fp32`. The file
output encoding remains independently configurable. The CUDA solver starts with the selected dense
layout and kernel. After the same global work and storage tests pass at
consecutive checks, it converts the complete grid once and releases the
dense device buffers. CPU and OpenMP solvers continue to use dense fields.

```ini
[CUDA]
cuda_sparse = true
cuda_sparse_threshold = 1e-5
cuda_sparse_check_interval = 200
cuda_sparse_confirmations = 2
cuda_sparse_work_fraction = 0.25
cuda_sparse_storage_fraction = 0.70
```

The work fraction is the mean number of candidate channels per voxel,
divided by Q. Candidates include that voxel's retained channels and the
channels of its six periodic neighbors. The storage fraction estimates
both sparse buffers, candidate headroom, and the workspace relative to
the two dense fields. Checks begin after the first interval. A threshold of
zero keeps every numerically nonzero amplitude. A positive threshold
drops amplitudes at or below it during conversion and after each sparse
step, which approximates the dense trajectory.

The solver keeps one sparse representation for the entire grid and grows its
buffers if more channels become active. Snapshots saved at the switch step
represent the converted state. Snapshot and final file formats are identical
to dense-mode formats. Both layouts compute snapshot statistics and orientation
labels on the GPU. Compact sparse snapshots copy only the statistics and any
requested labels to the host. Full-field output reconstructs the sparse rows
on the host.

The probe reuses the inactive dense field as workspace when it fits. Small
fields may need a separate temporary buffer. If device memory cannot fit that
buffer, the solver records a skipped check and continues to evolve the dense
field. The startup still needs space for the two dense fields. The run summary
includes the switch step (-1 if no switch), probe and conversion costs, sparse
buffer growths, peak allocation estimates, and bytes transferred by compact
sparse snapshots. A buffer growth reserves more entries for channels that
become active and retries the interrupted sparse step from its previous state.
Sparse mode requires field sizes that fit 32-bit offsets and the CUDA scan length.

## Outputs

Set `field_output = fp32` (default), `fp16`, or `fixed16` in the `[Output]`
section of `phasefield.in`. This controls the final field and full-field
snapshots independently of the CUDA storage type. With either 16-bit option
the solver writes `.pf16` files. `phasefield_compare`, `phasefield_grains`
and the Python tracking reference read both formats automatically. Run
statistics and orientation snapshots are computed from the simulated field.

The `.pf16` format uses a 28-byte header. It begins with `PFIELD1` and a zero
byte, followed by five little-endian unsigned 32-bit integers: encoding
(1 for IEEE binary16, 2 for unsigned fixed point), `nx`, `ny`, `nz`, and `q`.
The remaining values are little-endian 16-bit words in cell-major order
`[z,y,x,q]`. Fixed-point values decode as the stored integer divided by 32768.

With resident dense FP32 CUDA storage and 16-bit full-field output, the GPU packs saved fields
before downloading them. The reported mean uses the original FP32 device field;
the original FP32 midplane is downloaded separately for the image. A step-zero
snapshot reuses the host data that was uploaded. The run
summary counts full-field transfer bytes in `field_upload_bytes` and
`field_download_bytes`; `midplane_download_bytes` counts the separate plane.
Orientation tags and reduction results are outside these counts. Streamed
runs include tile transfers. Sparse runs reconstruct fields on the host
and report compact snapshot transfers separately.

| File | Contents |
|---|---|
| `final_eta.f32` or `final_eta.pf16` | Final field, index `((z*ny + y)*nx + x)*q + orientation` |
| `phi_midplane.pgm` | Gray-scale image of φ = Σ η² on the middle z-plane |
| `run_summary.txt` | Parameters, stage timings, and mean φ |
| `snapshots.csv` | `step,time,mean_phi` at every snapshot (only when snapshots are enabled) |
| `snapshot_<step>.f32` or `snapshot_<step>.pf16` | Full field at every snapshot (only when `snapshot_fields = true`) |
| `snapshot_<step>.i8` | One signed byte per voxel in `[z,y,x]` order (only when `snapshot_orientations = true`). Background is `-1` and channels are zero-based. |

### Stage timings in `run_summary.txt`

All times are wall-clock milliseconds.

| Key | Meaning |
|---|---|
| `init_ms` | Creating the random initial field on the host |
| `device_setup_ms` | CUDA only: context creation and device allocation |
| `h2d_ms` | CUDA only: initial upload and GPU layout conversion, if needed |
| `evolution_ms` | The time-step loop only, excluding snapshots and transfers. Use this for solver speedups |
| `snapshot_ms` | Snapshot copies (device-to-host for CUDA), mean-φ calculation, and file writes |
| `d2h_ms` | CUDA only: final field transfer, including any GPU layout conversion and packing |
| `analysis_ms` | Final mean-φ reduction and mid-plane image calculation |
| `output_ms` | Writing the final field and `phi_midplane.pgm` |
| `total_ms` | Whole program after reading `phasefield.in` |

### Snapshots

Set `snapshot_interval` in `phasefield.in` to record the state every N steps (0 disables snapshots). Step 0 and every multiple of N are logged to `snapshots.csv`. The CUDA solver calculates snapshot mean φ on the GPU. Set `snapshot_fields = false` and `snapshot_orientations = true` to save only the log and byte-sized orientation snapshots. The latter support up to 128 channels. Set `orientation_min_eta` to choose the minimum dominant amplitude (default 0.5). Set `write_field = false` to skip the full final field.

### Archive full-field snapshots

Use NumPy and the archive tool to pack a saved cell-major float32 field.
The tool chooses the smallest of dense, packed bitmask, and sparse channel
indices, including the offset table and the archive header.

```bash
python tools/sparse_snapshot.py pack output/snapshot_00001200.f32 snapshot.pfar --q 20
python tools/sparse_snapshot.py unpack snapshot.pfar restored.f32
```

Packing preserves the exact field by default. For approximate storage, pass
`--threshold 1e-4` explicitly. A sparse archive then replaces amplitudes with
magnitude at or below the threshold by zero. If dense storage is smaller,
the tool keeps the original field and reports a threshold of zero. The header
records the layout, cell count, channel count, and threshold actually applied.
Unpack to a regular `.f32` before using the existing analysis tools. Keep the
simulation input and output metadata with the archive.

### Evaluate a sparse CUDA switch on measured tiles

The stencil diagnostic measures the channels retained by a tile and the
candidate channels from each voxel and its six periodic neighbors. Use two
consecutive dense fields for each measurement. Record the source step and
seed when generating a report for the trigger replay.

```bash
python tools/analyze_sparse_stencil.py state_900.f32 state_901.f32 blocks_900.csv --grid 96 96 96 --q 40 --threshold 1e-5 --step 900
python tools/sparse_switch_trigger.py decisions.csv blocks_900.csv blocks_950.csv
```

The replay recommends sparse storage after two consecutive sampled steps
where the tile's 95th-percentile candidate count is at most 25% of Q and
its estimated sparse buffer pair is at most 70% of the dense pair. A sparse
tile returns to dense at 40% of Q or 85% of the dense pair. These values are
configurable. The CSR estimate accounts for values, channel indices, and
offsets in both buffers, reserving the candidate count for the next buffer.
It excludes conversion scratch and list-maintenance costs. The replay
produces recommendations for a CUDA experiment. The solver itself uses
dense buffers.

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

## Grain tracking

When CUDA is available, CMake also builds the standalone `phasefield_grains`
analyzer. Set a positive `snapshot_interval` and enable `snapshot_orientations`
or `snapshot_fields` in `phasefield.in`. After the solver finishes, track
across the saved frames with:

```bash
./build/phasefield_grains track output grain_tracking
```

The analyzer reads grid dimensions and frame times from the run and writes
`grains.csv`, `events.csv`, and `tracking_parameters.txt` to the new output directory. Add
`--export-steps 100,200` to save three-dimensional persistent ID maps for
selected saved steps.

### Tracking images

Generate a PNG for each saved step and a GIF of the same fixed cross-section:

```bash
python -m pip install numpy "Pillow>=10.1"
python tools/render_grain_tracking.py output tracking_xy32 --analyzer ./build/phasefield_grains --plane xy --index 32
```

Select `--plane xy`, `xz`, or `yz` and a zero-based layer index. Select
`--format png` or `--format gif` for one image format. The default is both.
The output includes the tracking CSVs and `slice_grains.csv`, which lists
every grain intersecting the section at each saved step. Image colors encode
orientation channels using a separate color bar, and text labels show the
persistent grain IDs. Each frame shows the slice position and step.
Rendered boundaries are softened for display. Increase `--pixels` for a
crowded section.

Repeat `--slice` to render several sections from one run of the analyzer:

```bash
python tools/render_grain_tracking.py output tracking_sections --analyzer ./build/phasefield_grains \
    --slice xy:40 --slice xy:90 --slice xz:60
```

Each section gets a directory (`xy_40`, `xy_90`, and `xz_60` in this
example). The grain and event CSVs are shared at the top level.

### Reuse saved 3D tracking data

To select sections later, save the full persistent label map for each
tracked frame once:

```bash
./build/phasefield_grains track output tracking_3d --export-steps all
python tools/render_grain_tracking.py tracking_3d images_xy90 --from-tracking --slice xy:90
python tools/render_grain_tracking.py tracking_3d images_yz60 --from-tracking --slice yz:60
```

The rendering commands read the saved volumes and CSVs. They can run on a
machine with NumPy and Pillow, independent of the CUDA analyzer and the
solver output. Full label maps use eight bytes per voxel per saved frame.

To analyze one snapshot independently:

```bash
./build/phasefield_grains output/snapshot_00000800.f32 180 180 180 20 grains_800
```

The arguments after the snapshot are `nx ny nz q output_prefix`.
See the [analysis notes](docs/GRAIN_TRACKING.md) for the output formats.

The separate Python/SciPy tool is available as a CPU reference:

```bash
python -m pip install numpy scipy
python tools/track_grains.py output
```

The Python reference reads full `.f32` and `.pf16` snapshots and writes to
`output/grain_tracking/` by default.

## Test case

Copy `test_case/phasefield.in` to the repository root and run any solver executable. Reference output is stored in `test_case/expected/`.

`final_eta.f32` and `phi_midplane.pgm` are deterministic for the supplied input. Timing values in `run_summary.txt` depend on the hardware and are not expected to match, and the reference summary predates the per-stage timing keys.

Run the integration regression with the CUDA, serial, and OpenMP targets
built. NumPy, SciPy, and Pillow are required.

```bash
python tools/verify_pipeline.py build
python tools/benchmark_phasefield.py build timings.csv --repeats 3 --steps 20 --threads 4
```

The performance command records the raw per-stage timings for five
grid/ordering-channel combinations with matching inputs for all backends.
