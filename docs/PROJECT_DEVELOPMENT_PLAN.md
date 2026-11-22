# Project Development Plan

## GPU-Accelerated Three-Dimensional Grain Growth Using a Phase-Field Model

## 1. Purpose of this plan

This document separates four different kinds of project work:

1. capabilities that are already present in the current code;
2. deliberate differences between the current model and the Krill--Chen formulation;
3. parts of the Krill--Chen study that have not yet been reproduced; and
4. additional work items extracted from the course-staff feedback.

The feedback-derived items below record what should be investigated or measured. They do not prescribe a final implementation strategy and should not be interpreted as completed work.

---

## 2. Current project baseline

### 2.1 Physical and numerical model already implemented

The current project includes:

- \(Q\) continuous orientation order parameters on a regular three-dimensional grid;
- the Krill--Chen/Fan--Chen bulk free-energy derivative and TDGL evolution equation;
- the orientation-competition term
  \(\sum_{s\ne q}\eta_s^2\);
- a six-neighbor finite-difference Laplacian;
- periodic boundary conditions in all three spatial directions;
- forward Euler time integration;
- the reference dimensionless parameters
  \(\alpha=\beta=\gamma=1\), \(\kappa=2\), \(L=1\),
  \(\Delta x=2\), and \(\Delta t=0.1\);
- deterministic random initialization in
  \([-10^{-3},10^{-3}]\);
- a nonnegative projection after every Euler step; and
- the visualization field \(\phi=\sum_q\eta_q^2\).

### 2.2 CPU and CUDA implementations already present

The software currently provides:

- a serial C++ CPU reference solver;
- a CUDA solver using the same physical update equation;
- separate current and next fields to prevent in-place stencil corruption;
- cell-major, orientation-contiguous field storage;
- one CUDA calculation of \(\sum_q\eta_q^2\) per cell followed by the order-parameter updates;
- configuration through `phasefield.in`;
- CMake builds for the CPU program, CUDA program, and model tests;
- binary output of the final order-parameter field;
- a mid-plane image of \(\phi\);
- a run summary containing parameters, evolution time, and mean \(\phi\); and
- deterministic unit checks for the local update, orientation coupling, periodic Laplacian, initialization, and nonnegative projection.

### 2.3 Validation already completed

The current validation record establishes that:

- the available model tests pass;
- the CPU and CUDA solvers can run the same initial condition and parameters;
- a \(16^3\), \(Q=20\), 160-step comparison produced no negative values;
- the maximum absolute CPU/CUDA field difference was approximately
  \(4.47\times10^{-8}\); and
- every compared field value agreed within \(10^{-5}\).

This small comparison is evidence of basic numerical agreement. It is not yet a GPU performance or scalability study.

---

## 3. Model change relative to the Krill--Chen paper

### 3.1 Treatment of negative order parameters

The paper initializes the fields with small positive and negative values and applies an absolute-value operation at \(t=15\) to eliminate the negative branch. The present project instead applies

\[
\eta_q^{n+1}=\max(0,\widetilde{\eta}_q^{\,n+1})
\]

after every Euler step. The current interpretation is that \(\eta_q\) is the nonnegative amplitude of orientation channel \(q\), while the quartic free energy supplies a soft upper restoring force without hard clipping above one.

---

## 4. Krill--Chen paper content not yet reproduced

### 4.1 Dynamic grain-orientation reassignment

The paper dynamically changes grain orientation labels so that nearby grains do not share the same label and merge without a physical boundary-migration event. The current project does not yet include:

- identification of individual connected grains;
- construction of first- and second-neighbor grain relationships;
- detection of neighboring grains with conflicting orientation labels;
- reassignment of a grain to a nonconflicting orientation channel; or
- transfer of the affected order-parameter fields while retaining a smooth diffuse interface.

Without this feature, a \(Q=20\) run cannot yet be claimed to reproduce the paper's coalescence-free \(Q=20\) results.

### 4.2 Grain identification and grain-size measurements

The current scalar \(\phi\) output identifies diffuse boundary regions visually but does not identify individual grains. The following paper-level measurements are absent:

- the number of grains;
- the volume or equivalent radius of each grain;
- average grain size as a function of time;
- grain-size distributions; and
- grain-growth kinetic curves derived from those measurements.

### 4.3 Topological statistics

The current project does not reproduce the paper's analysis of grain topology, including grain-neighbor or face-count statistics and their distributions during the scaling regime.

### 4.4 Paper-scale simulations and comparisons

The current validated cases are smaller and shorter than the principal simulations reported in the paper. The project has not yet demonstrated:

- sustained runs at the paper's representative large three-dimensional scale;
- entry into a statistically meaningful grain-growth scaling regime;
- agreement with the reported grain-growth kinetics or distributions;
- the comparison between a larger fixed set of orientation fields and a smaller set using dynamic reassignment; or
- independence of the physical results from the chosen number of orientation channels.

---

## 5. Work items derived from the course feedback

The following items are direct decompositions of the course feedback. They are investigation targets rather than predetermined solutions.

### 5.1 Memory footprint and feasible problem size

- Measure total memory use as a function of \(N_x\), \(N_y\), \(N_z\), and \(Q\).
- Record the memory contributions of the current field, next field, per-cell sums, and other required buffers.
- Determine the largest grid and number of order parameters that fit on the available GPU.
- Examine how field layout affects memory use and feasible problem size.
- Measure how many order parameters are materially nonzero at each grid point during representative simulations.
- Evaluate the relevance of a sparse per-point order-parameter representation to memory and computation.

### 5.2 CPU parallel baseline

- Add an OpenMP CPU baseline as a possible comparison point beyond the existing serial CPU solver.
- Measure the OpenMP baseline under the same grids, parameters, initial conditions, and output requirements used for CUDA tests.
- Include the serial CPU, OpenMP CPU, and CUDA results in the performance comparison where applicable.

### 5.3 CUDA data movement and kernel behavior

- Measure where execution time is spent in the current CUDA time step.
- Quantify the amount and cost of field data movement.
- Determine whether the implementation is primarily limited by computation or memory traffic.
- Study the effect of the current field layout on global-memory access.
- Investigate shared-memory tiling for the three-dimensional stencil.
- Investigate kernel fusion for operations currently performed in separate kernels.
- Study stencil tiling and related CUDA optimizations in greater depth.

### 5.4 GPU grain counting and grain-size analysis

- Define a grain-identification result that distinguishes spatially disconnected grains, including grains that share the same orientation label.
- Count connected grain regions on the GPU.
- Evaluate a GPU connected-components formulation, including the union-find example suggested in the feedback.
- Calculate grain volumes or sizes from the connected components.
- Produce grain-count and grain-size evolution data suitable for physical analysis.

### 5.5 Numerical error and long-time reliability

- Define numerical error metrics for comparing CPU and GPU fields.
- Report more than a single tolerance result, including aggregate and worst-case field differences.
- Measure how CPU/GPU differences change with time-step count.
- Examine error accumulation in long simulations.
- Evaluate error behavior across multiple grid sizes and numbers of order parameters.
- Relate numerical-error measurements to the stability and interpretation of the simulated microstructure.

### 5.6 Performance and scaling evidence

- Measure runtime over multiple three-dimensional grid sizes.
- Measure runtime for multiple values of \(Q\) where memory permits.
- Report CPU/CUDA speedup and scaling rather than relying on a single small validation case.
- Separate initialization, evolution, transfer, and output costs where those distinctions affect interpretation.
- Record the grid size, \(Q\), time-step count, hardware, and timing method for every reported result.

---

## 6. Consolidated project work areas

The remaining project work falls into four connected areas:

1. **Missing Krill--Chen model and analysis components:** dynamic orientation reassignment, prevention of nonphysical coalescence, and comparison with the physical results reported in the paper.
2. **Physical analysis:** connected grains, grain sizes, growth kinetics, and topological statistics.
3. **Parallel-computing evaluation:** serial CPU, possible OpenMP CPU, CUDA timing, scaling, memory limits, and data movement.
4. **Numerical reliability:** error metrics, CPU/GPU agreement, and error accumulation over long simulations.

These areas are deliberately listed without fixing a detailed implementation sequence. Their purpose is to distinguish the existing baseline from the scientific and computational work that remains.
