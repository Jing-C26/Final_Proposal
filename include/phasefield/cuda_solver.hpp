#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// CUDA implementation with no CUDA types exposed to the application layer.
RunResult evolve_cuda(const Config &config, std::vector<float> eta,
                      const SnapshotCallback &on_snapshot = {});

} // namespace phasefield
