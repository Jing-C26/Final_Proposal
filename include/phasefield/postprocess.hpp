#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// Volume average of phi = sum_q eta_q^2.
double mean_phi(const Config &config, FieldView eta);
void emit_host_snapshot(const Config &config, int step, FieldView eta,
                        const SnapshotCallback &on_snapshot);

std::vector<unsigned char> midplane_image(const Config &config, FieldView field,
                                           std::size_t offset);
FieldAnalysis analyze_field(const Config &config, FieldView eta);

} // namespace phasefield
