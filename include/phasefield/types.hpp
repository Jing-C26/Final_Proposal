#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace phasefield {

struct Config {
    int nx = 32;
    int ny = 32;
    int nz = 32;
    int q = 20;
    int steps = 200;
    std::uint64_t seed = 1;

    // Krill and Chen (2002), Eq. (3) and Section 3 defaults.
    float alpha = 1.0f;
    float beta = 1.0f;
    float gamma = 1.0f;
    float kappa = 2.0f;
    float mobility = 1.0f;
    float dx = 2.0f;
    float dt = 0.1f;
    std::string output_dir = "output";

    std::size_t cells() const;
    std::size_t values() const;
};

struct RunResult {
    std::vector<float> eta;
    double evolution_ms = 0.0;
    int threads = 0; // CPU threads used; 0 when not applicable
};

struct FieldAnalysis {
    double mean_phi = 0.0;
    std::vector<unsigned char> midplane_phi;
};

} // namespace phasefield
