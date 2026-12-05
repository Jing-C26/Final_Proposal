# Three-dimensional grain tracking

## Standalone CUDA analysis

Run `phasefield_grains track run_dir output_dir` to track grains across a
sequence. Choose a positive `snapshot_interval` and enable
`snapshot_orientations` or `snapshot_fields` in the solver. The analyzer
reads the grid and saved steps from `run_summary.txt` and `snapshots.csv`.
It uses the recorded orientation threshold for solver-generated `.i8`
snapshots. A different `--min-eta` requires saved full fields. The analyzer
also includes the full final field when the last step falls between saved
snapshots. With `write_field = false`, the solver saves a separate final
snapshot when field or orientation snapshots are enabled.

Segmentation and overlap counting run on CUDA. Two consecutive label
maps stay on the device. For each voxel with the same assigned
orientation in both snapshots, the analyzer forms a pair of component
labels and counts identical pairs on the GPU. C++ uses the resulting
overlap counts and grain sizes to match IDs and write the lineage.

`grains_main.cu` handles the command line and coordinates the run.
`grain_input.cpp` reads the input manifest and snapshot files.
`grain_gpu.cu` computes classification, connectivity, and overlap counts.
`grain_tracking.cpp` assigns persistent IDs and records lineage in memory.
`grain_output.cpp` writes the lineage tables, slice maps, and volumes.
The Python renderer reads the saved slices or volumes to make images.

By default, the new output directory contains `grains.csv`, `events.csv`,
and `tracking_parameters.txt`. The CSVs contain persistent IDs, orientation, voxel count,
volume, equivalent radius, change in size and the lineage events.
The parameters file records the actual threshold, minimum grain size and
overlap, connectivity, grid, and number of saved frames.
Optional arguments are `--min-eta`, `--min-voxels`, `--min-overlap`, and
`--export-steps 100,200`. Exported `grain_ids_<step>.i64` maps contain
little-endian int64 persistent IDs in `[z,y,x]` order, with 0 for
background. For example, read one map in NumPy with
`np.fromfile(path, dtype="<i8").reshape(nz, ny, nx)`.

### Cross-section sequence

`phasefield_grains track run_dir output_dir --export-slice xy:32` writes one
`slice_ids_<step>.i64` per analyzed frame. Files are row-major little-endian
int64 maps of the chosen slice, with the same persistent IDs as the 3D maps.
`slice_frames.csv` records the step, time, width, and height for each map.
Valid planes are `xy` (fixed z), `xz` (fixed y), and `yz` (fixed x). Only
the selected slice is copied from the GPU for this export.

Repeat `--export-slice` to export several planes or layers in the same
tracking pass. The per-slice files then go in subdirectories named by plane
and index, such as `xy_32`. All slices share the same persistent IDs and
grain and event tables.

`--export-steps all` saves full persistent label maps for every analyzed
frame, plus `volume_frames.csv` with the frame times and grid dimensions.
Keep that manifest, the maps, the tracking CSVs, and the parameters file together. Use
`tools/render_grain_tracking.py --from-tracking` with this directory and
one or more `--slice` options to render new cross-sections later. The
renderer uses only saved labels and orientation values in this mode.

`tools/render_grain_tracking.py` runs tracking and creates ordinary PNG
frames and a GIF when given solver output. Coloring is fixed by orientation channel
across the whole sequence. A label is placed inside the grain where space
permits. `slice_grains.csv` includes small grains even when text labels
would overlap.

### Single-snapshot mode

`phasefield_grains` can also analyze a single saved snapshot. It accepts the
solver's little-endian float32 field in `[z,y,x,q]` order and decides the
dominant orientation on the GPU. It can also read a preclassified `.i8`
volume in `[z,y,x]` order with zero-based channels and background `-1`.
For preclassified input, the amplitude threshold has already been applied.

After classification, a GPU union-find joins equal orientations across
voxel faces, including the three periodic seams. GPU kernels then assign
component labels, count voxels, and filter small regions. Run it as
`phasefield_grains input nx ny nz q output_prefix [min_eta] [min_voxels]`.
Threshold defaults match the CPU tool.

- `<prefix>_labels.i32` contains little-endian int32 voxel labels in
  `[z,y,x]` order. A grain's label is one plus its lowest flattened voxel
  index, and background is zero.
- `<prefix>_grains.csv` reports the frame-local label, orientation channel,
  and voxel count for each retained grain. For grid spacing `dx`, the
  volume is the count times `dx^3`.
- The reported CUDA event times separate classification (or input decoding)
  from connected-component labeling and counting. File reads, file writes,
  and host-device transfers are outside these timings.

Single-snapshot labels identify components within one frame and may
change as a component grows or shrinks.

## Identifying grains

The postprocessor reads the saved order-parameter fields of any solver.
For each voxel, it selects the orientation channel with the largest eta.
The voxel is eligible for labeling if that amplitude reaches `--min-eta`
(default 0.5). Within each orientation, six face neighbors define a connected
component, including neighbors across the periodic faces of the simulation
box. Components smaller than `--min-voxels` (default 8) are left unlabeled.
One orientation channel can therefore contain several separate grains.
The thresholds are analysis settings and affect the measured volume and
the step at which a component first appears.

## Linking snapshots

Two components in consecutive snapshots are linked when they have the same
orientation and share at least `--min-overlap` voxels (default 1). A component
inherits its predecessor's ID when each is the other's largest-overlap
match. Ties are resolved by the component label. Other components receive
fresh IDs. The tracker uses all qualifying links to detect events,
including links that do not carry an ID forward.

- **Appearance** occurs when a component gains its first label without a
  qualifying predecessor. Components already present in the first snapshot
  are marked **initial**. Appearance records a detected region and does
  not establish a physical nucleation time.
- **Growth and shrinkage** are measured by comparing the volume and voxel
  sets of an inherited ID in adjacent frames. Gained and lost voxels are
  reported separately, even when net volume stays constant.
- **Merge** occurs when one component overlaps multiple predecessors.
  The event lists all qualifying predecessor IDs. A component that loses
  its ID through a merger is not marked as a separate disappearance.
- **Split** occurs when one predecessor links to multiple successors.
  **Disappearance** means a predecessor has no qualifying successor.

Events describe changes between the saved steps. A shorter snapshot
interval and a sensitivity check on the thresholds help distinguish
persistent mergers from a transient threshold crossing. Identifying a
merger alone does not establish whether it is physical. In a fixed-label
model, two grains using the same channel can become one connected region.
The tracker leaves the simulated fields and orientation labels unchanged.

## Python CPU reference outputs

- `grain_ids_<step>.npy` stores the persistent ID of every voxel in
  `[z, y, x]` order. ID 0 indicates an unlabeled voxel. Use these arrays to
  locate each grain, reconstruct its boundary, or compare its occupied
  region over time.
- `grains.csv` records orientation (zero-based), voxel count, volume,
  equivalent sphere radius, and periodic centroid. Physical lengths are in
  simulation units from `dx`. A fully symmetric distribution along a
  periodic axis can leave that centroid coordinate blank. Changes in
  voxel count and gained/lost voxels refer to the inherited ID only. At
  a merger, gained voxels can include material already labeled as another
  grain in the preceding frame. Use `events.csv` to interpret that jump.
- `events.csv` lists changes with the two bounding steps and the IDs
  involved. `overlaps.csv` gives the shared voxel counts behind those links.
- `tracking.json` records the grid, thresholds, and analyzed steps.

The tracker uses the run's `snapshots.csv` to select saved fields. If the
final step falls between snapshot intervals, it also analyzes
`final_eta.f32` or `final_eta.pf16`. It processes the frames sequentially on the CPU.
