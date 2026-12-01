#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// Serial CPU reference implementation.
RunResult evolve_cpu(const Config &config, std::vector<float> eta,
                     const SnapshotCallback &on_snapshot = {});

} // namespace phasefield
