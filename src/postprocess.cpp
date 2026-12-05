#include "phasefield/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace phasefield {

double mean_phi(const Config &config, FieldView eta) {
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    double total_phi = 0.0;
    for (std::size_t cell = 0; cell < config.cells(); ++cell) {
        double phi = 0.0;
        for (int orientation = 0; orientation < config.q; ++orientation) {
            const double value =
                eta[cell * static_cast<std::size_t>(config.q) + orientation];
            phi += value * value;
        }
        total_phi += phi;
    }
    return total_phi / static_cast<double>(config.cells());
}

void emit_host_snapshot(const Config &config, int step, FieldView eta,
                        const SnapshotCallback &on_snapshot) {
    std::vector<std::int8_t> orientations;
    if (config.snapshot_orientations) {
        orientations.resize(config.cells(), -1);
        for (std::size_t cell = 0; cell < orientations.size(); ++cell) {
            const auto offset = cell * config.q;
            int winner = 0;
            float largest = eta[offset];
            for (int q = 0; q < config.q; ++q) {
                const float value = eta[offset + q];
                if (!std::isfinite(value))
                    throw std::runtime_error("non-finite eta in orientation snapshot");
                if (value > largest) {
                    largest = value;
                    winner = q;
                }
            }
            if (largest >= config.orientation_min_eta)
                orientations[cell] = static_cast<std::int8_t>(winner);
        }
    }
    on_snapshot(step, {mean_phi(config, eta), config.snapshot_fields ? eta : FieldView{},
                       config.snapshot_orientations ? &orientations : nullptr});
}

std::vector<unsigned char> midplane_image(const Config &config, FieldView field,
                                           std::size_t offset) {
    const auto cells = static_cast<std::size_t>(config.nx) * config.ny;
    std::vector<unsigned char> plane;
    plane.reserve(cells);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        float phi = 0.0f;
        for (int orientation = 0; orientation < config.q; ++orientation) {
            const float value = field[offset + cell * config.q + orientation];
            phi += value * value;
        }
        plane.push_back(static_cast<unsigned char>(
            std::lround(255.0f * std::clamp(phi, 0.0f, 1.0f))));
    }
    return plane;
}

FieldAnalysis analyze_field(const Config &config, FieldView eta) {
    const auto offset = static_cast<std::size_t>(config.nz / 2) * config.nx * config.ny * config.q;
    return {mean_phi(config, eta), midplane_image(config, eta, offset)};
}

} // namespace phasefield
