#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

FieldAnalysis analyze_field(const Config &config, const std::vector<float> &eta);

} // namespace phasefield
