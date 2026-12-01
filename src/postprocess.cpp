#include "phasefield/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace phasefield {

double mean_phi(const Config &config, const std::vector<float> &eta) {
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

FieldAnalysis analyze_field(const Config &config, const std::vector<float> &eta) {
    FieldAnalysis analysis;
    analysis.mean_phi = mean_phi(config, eta);
    analysis.midplane_phi.reserve(static_cast<std::size_t>(config.nx) * config.ny);

    const int z = config.nz / 2;
    for (int y = 0; y < config.ny; ++y) {
        for (int x = 0; x < config.nx; ++x) {
            const std::size_t cell =
                (static_cast<std::size_t>(z) * config.ny + y) * config.nx + x;
            float phi = 0.0f;
            for (int orientation = 0; orientation < config.q; ++orientation) {
                const float value =
                    eta[cell * static_cast<std::size_t>(config.q) + orientation];
                phi += value * value;
            }
            analysis.midplane_phi.push_back(static_cast<unsigned char>(
                std::lround(255.0f * std::clamp(phi, 0.0f, 1.0f))));
        }
    }
    return analysis;
}

} // namespace phasefield
