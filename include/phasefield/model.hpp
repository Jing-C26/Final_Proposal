#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

struct ModelParameters {
    float alpha;
    float beta;
    float gamma;
    float kappa;
    float mobility;
    float inverse_dx2;
    float dt;
};

inline ModelParameters model_parameters(const Config &config) {
    return {config.alpha, config.beta, config.gamma, config.kappa, config.mobility,
            1.0f / (config.dx * config.dx), config.dt};
}

#if defined(__CUDACC__)
#define PHASEFIELD_HOST_DEVICE __host__ __device__
#else
#define PHASEFIELD_HOST_DEVICE
#endif

// Time-dependent Ginzburg-Landau right-hand side from the retained paper model.
PHASEFIELD_HOST_DEVICE inline float evaluate_rhs(const ModelParameters &model, float eta,
                                                  float other_orientation_squares,
                                                  float laplacian) {
    return model.alpha * eta - model.beta * eta * eta * eta -
           2.0f * model.gamma * eta * other_orientation_squares +
           model.kappa * laplacian;
}

PHASEFIELD_HOST_DEVICE inline float explicit_euler_update(
    const ModelParameters &model, float eta, float other_orientation_squares,
    float laplacian) {
    const float updated =
        eta + model.mobility * model.dt *
                  evaluate_rhs(model, eta, other_orientation_squares, laplacian);
    // Orientation amplitudes use the positive branch. The lower bound is projected
    // after every Euler step; the quartic free energy supplies the soft upper bound.
    return updated < 0.0f ? 0.0f : updated;
}

#undef PHASEFIELD_HOST_DEVICE

} // namespace phasefield
