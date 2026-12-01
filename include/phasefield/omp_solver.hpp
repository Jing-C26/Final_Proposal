#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// Multi-core CPU implementation. The thread count is taken from OMP_NUM_THREADS.
RunResult evolve_omp(const Config &config, std::vector<float> eta,
                     const SnapshotCallback &on_snapshot = {});

} // namespace phasefield
