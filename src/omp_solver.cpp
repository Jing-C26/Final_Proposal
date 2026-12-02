#include "phasefield/omp_solver.hpp"
#include "phasefield/model.hpp"
#include "phasefield/postprocess.hpp"
#include "phasefield/read.hpp"

#include <omp.h>

#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

namespace phasefield {
namespace {

std::size_t cell_index(const Config &config, int x, int y, int z) {
    return (static_cast<std::size_t>(z) * config.ny + y) * config.nx + x;
}

// Same stencil as the serial reference in cpu_solver.cpp, kept separate so the
// reference solver stays unchanged.
float periodic_laplacian(const Config &config, const std::vector<float> &eta,
                         int x, int y, int z, int orientation) {
    const int xm = config.nx == 1 ? x : (x + config.nx - 1) % config.nx;
    const int xp = config.nx == 1 ? x : (x + 1) % config.nx;
    const int ym = config.ny == 1 ? y : (y + config.ny - 1) % config.ny;
    const int yp = config.ny == 1 ? y : (y + 1) % config.ny;
    const int zm = config.nz == 1 ? z : (z + config.nz - 1) % config.nz;
    const int zp = config.nz == 1 ? z : (z + 1) % config.nz;
    const std::size_t cell = cell_index(config, x, y, z);
    const std::size_t index = cell * static_cast<std::size_t>(config.q) + orientation;
    const float value = eta[index];

    float laplacian = 0.0f;
    if (config.nx > 1)
        laplacian += eta[cell_index(config, xm, y, z) * config.q + orientation] +
                     eta[cell_index(config, xp, y, z) * config.q + orientation] -
                     2.0f * value;
    if (config.ny > 1)
        laplacian += eta[cell_index(config, x, ym, z) * config.q + orientation] +
                     eta[cell_index(config, x, yp, z) * config.q + orientation] -
                     2.0f * value;
    if (config.nz > 1)
        laplacian += eta[cell_index(config, x, y, zm) * config.q + orientation] +
                     eta[cell_index(config, x, y, zp) * config.q + orientation] -
                     2.0f * value;
    return laplacian;
}

} // namespace

RunResult evolve_omp(const Config &config, std::vector<float> eta,
                     const SnapshotCallback &on_snapshot) {
    validate_config(config);
    if (eta.size() != config.values())
        throw std::invalid_argument("field size does not match configuration");

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    Timing timing;
    const auto snapshot = [&](int step) {
        if (!on_snapshot || !config.snapshot_at(step))
            return;
        const auto begin = Clock::now();
        emit_host_snapshot(config, step, eta, on_snapshot);
        timing.snapshot_ms += ms(begin, Clock::now());
    };

    std::vector<float> next(config.values());
    std::vector<float> sum_squares(config.cells());
    const ModelParameters model = model_parameters(config);
    const auto cells = static_cast<std::ptrdiff_t>(config.cells());
    const auto rows = static_cast<std::ptrdiff_t>(config.ny) * config.nz;
    const int q = config.q;

    // Every output value depends only on the previous step, and no reductions are
    // used, so the result is bitwise identical to the serial solver for any thread
    // count.
    snapshot(0);
    // Evolution time is accumulated between snapshots so file I/O is excluded.
    auto segment_start = Clock::now();
    for (int step = 1; step <= config.steps; ++step) {
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t cell = 0; cell < cells; ++cell) {
            float sum = 0.0f;
            for (int orientation = 0; orientation < q; ++orientation) {
                const float value = eta[cell * static_cast<std::size_t>(q) + orientation];
                sum += value * value;
            }
            sum_squares[cell] = sum;
        }

#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t row = 0; row < rows; ++row) {
            const int y = static_cast<int>(row % config.ny);
            const int z = static_cast<int>(row / config.ny);
            for (int x = 0; x < config.nx; ++x) {
                const std::size_t cell = cell_index(config, x, y, z);
                for (int orientation = 0; orientation < q; ++orientation) {
                    const std::size_t index =
                        cell * static_cast<std::size_t>(q) + orientation;
                    const float value = eta[index];
                    const float laplacian =
                        periodic_laplacian(config, eta, x, y, z, orientation) *
                        model.inverse_dx2;
                    const float other_squares = sum_squares[cell] - value * value;
                    next[index] =
                        explicit_euler_update(model, value, other_squares, laplacian);
                }
            }
        }
        eta.swap(next);
        if (on_snapshot && config.snapshot_at(step)) {
            timing.evolution_ms += ms(segment_start, Clock::now());
            snapshot(step);
            segment_start = Clock::now();
        }
    }
    timing.evolution_ms += ms(segment_start, Clock::now());

    RunResult result;
    result.eta = std::move(eta);
    result.timing = timing;
    result.threads = omp_get_max_threads();
    return result;
}

} // namespace phasefield
