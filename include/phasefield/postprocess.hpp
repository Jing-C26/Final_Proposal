#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// Volume average of phi = sum_q eta_q^2.
double mean_phi(const Config &config, const std::vector<float> &eta);

FieldAnalysis analyze_field(const Config &config, const std::vector<float> &eta);

} // namespace phasefield
