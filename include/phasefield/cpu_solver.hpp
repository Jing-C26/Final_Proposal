#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

RunResult evolve_cpu(const Config &config, std::vector<float> eta);

} // namespace phasefield
