#include "phasefield/read.hpp"

#include "read_paras.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace phasefield {

std::size_t Config::cells() const {
    return static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
           static_cast<std::size_t>(nz);
}

std::size_t Config::values() const {
    return cells() * static_cast<std::size_t>(q);
}

Config read_config() {
    const std::filesystem::path input_path =
        std::filesystem::absolute(default_input_file).lexically_normal();
    if (!std::ifstream(input_path)) {
        throw std::runtime_error("Cannot open parameter file: " + input_path.string());
    }

    Config config;
    ParameterErrors errors;
    ConfigParser input(input_path.string(), &errors);

    // Grid and run controls.
    input.getToIfRequired(config.nx, "nx", config.nx, 0);
    input.getToIfRequired(config.ny, "ny", config.ny, 0);
    input.getToIfRequired(config.nz, "nz", config.nz, 0);
    input.getToIfRequired(config.q, "q", config.q, 0);
    input.getToIfRequired(config.steps, "steps", config.steps, 0);
    input.getToIfRequired(config.seed, "seed", config.seed, 0);

    // Krill-Chen phase-field model.
    input.getToIfRequired(config.alpha, "alpha", config.alpha, 0);
    input.getToIfRequired(config.beta, "beta", config.beta, 0);
    input.getToIfRequired(config.gamma, "gamma", config.gamma, 0);
    input.getToIfRequired(config.kappa, "kappa", config.kappa, 0);
    input.getToIfRequired(config.mobility, "mobility", config.mobility, 0);
    input.getToIfRequired(config.dx, "dx", config.dx, 0);
    input.getToIfRequired(config.dt, "dt", config.dt, 0);
    // Output location, resolved by the output module from the working directory.
    input.getToIfRequired(config.output_dir, "output_dir", config.output_dir, 0);
    // Optional snapshot controls; older input files without them still work.
    input.getToIfRequired(config.snapshot_interval, "snapshot_interval",
                          config.snapshot_interval, 2);
    input.getToIfRequired(config.snapshot_fields, "snapshot_fields",
                          config.snapshot_fields, 2);
    input.getToIfRequired(config.snapshot_orientations, "snapshot_orientations",
                          config.snapshot_orientations, 2);
    input.getToIfRequired(config.orientation_min_eta, "orientation_min_eta",
                          config.orientation_min_eta, 2);
    input.getToIfRequired(config.write_field, "write_field", config.write_field, 2);
    input.getToIfRequired(config.field_output, "field_output", config.field_output, 2);
    input.getToIfRequired(config.cuda_threads, "cuda_threads", config.cuda_threads, 2);
    input.getToIfRequired(config.cuda_storage, "cuda_storage", config.cuda_storage, 2);
    if (input.contains("cuda_kernel")) {
        std::string legacy;
        input.getToIfRequired(legacy, "cuda_kernel", std::string{}, 2);
        input.check(!input.contains("cuda_layout") && !input.contains("cuda_update"),
                    "cuda_kernel", "use either cuda_kernel or the independent layout and update options");
        if (legacy == "naive")
            config.cuda_update = "two_pass";
        else if (legacy == "fused_aos" || legacy == "fused_soa" || legacy == "tiled_soa") {
            config.cuda_layout = legacy == "fused_aos" ? "aos" : "soa";
            config.cuda_update = legacy == "tiled_soa" ? "tiled" : "cell_fused";
        } else {
            input.check(false, "cuda_kernel", "unknown CUDA kernel alias");
        }
    } else {
        input.getToIfRequired(config.cuda_layout, "cuda_layout", config.cuda_layout, 2);
        input.getToIfRequired(config.cuda_update, "cuda_update", config.cuda_update, 2);
    }

    input.check(config.nx > 0, "nx", "must be positive");
    input.check(config.ny > 0, "ny", "must be positive");
    input.check(config.nz > 0, "nz", "must be positive");
    input.check(config.q > 0, "q", "must be positive");
    input.check(config.steps >= 0, "steps", "must be nonnegative");
    input.check(std::isfinite(config.alpha) && config.alpha > 0.0f, "alpha",
                "must be finite and positive");
    input.check(std::isfinite(config.beta) && config.beta > 0.0f, "beta",
                "must be finite and positive");
    input.check(std::isfinite(config.gamma) && config.gamma > 0.0f, "gamma",
                "must be finite and positive");
    input.check(std::isfinite(config.kappa) && config.kappa > 0.0f, "kappa",
                "must be finite and positive");
    input.check(std::isfinite(config.mobility) && config.mobility > 0.0f, "mobility",
                "must be finite and positive");
    input.check(std::isfinite(config.dx) && config.dx > 0.0f, "dx",
                "must be finite and positive");
    input.check(std::isfinite(config.dt) && config.dt > 0.0f, "dt",
                "must be finite and positive");
    input.check(!config.output_dir.empty(), "output_dir", "must not be empty");
    input.check(config.snapshot_interval >= 0, "snapshot_interval",
                "must be nonnegative (0 disables snapshots)");

    errors.throw_if_any();
    validate_config(config);
    return config;
}

void validate_config(const Config &config) {
    if (config.nx <= 0 || config.ny <= 0 || config.nz <= 0 || config.q <= 0)
        throw std::invalid_argument("grid dimensions and q must be positive");
    if (config.steps < 0)
        throw std::invalid_argument("steps must be nonnegative");
    if (config.snapshot_interval < 0)
        throw std::invalid_argument("snapshot_interval must be nonnegative");
    if (!std::isfinite(config.orientation_min_eta) || config.orientation_min_eta < 0.0f)
        throw std::invalid_argument("orientation_min_eta must be finite and nonnegative");
    if (config.snapshot_interval > 0 && config.snapshot_orientations && config.q > 128)
        throw std::invalid_argument("orientation snapshots support at most 128 channels");
    if (config.field_output != "fp32" && config.field_output != "fp16" &&
        config.field_output != "fixed16")
        throw std::invalid_argument("field_output must be fp32, fp16, or fixed16");
    if (config.cuda_layout != "aos" && config.cuda_layout != "soa")
        throw std::invalid_argument("cuda_layout must be aos or soa");
    if (config.cuda_update != "auto" && config.cuda_update != "two_pass" &&
        config.cuda_update != "block_fused" && config.cuda_update != "cell_fused" &&
        config.cuda_update != "tiled")
        throw std::invalid_argument("unknown cuda_update strategy");
    if (config.cuda_storage != "fp32" && config.cuda_storage != "fp16" &&
        config.cuda_storage != "fixed16")
        throw std::invalid_argument("cuda_storage must be fp32, fp16, or fixed16");
    if (config.cuda_threads < 32 || config.cuda_threads > 1024 || config.cuda_threads % 32 != 0)
        throw std::invalid_argument("cuda_threads must be a multiple of 32 between 32 and 1024");
    if (config.cuda_update == "block_fused" && config.q > config.cuda_threads)
        throw std::invalid_argument("block_fused requires Q to fit in the configured thread block");
    if (config.alpha <= 0 || config.beta <= 0 || config.gamma <= 0 ||
        config.kappa <= 0 || config.mobility <= 0 || config.dx <= 0 || config.dt <= 0)
        throw std::invalid_argument(
            "model coefficients, mobility, dx, and dt must be positive");
    const auto max = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(config.nx) >
            max / static_cast<std::size_t>(config.ny) ||
        static_cast<std::size_t>(config.nx) * static_cast<std::size_t>(config.ny) >
            max / static_cast<std::size_t>(config.nz) ||
        config.cells() > max / static_cast<std::size_t>(config.q)) {
        throw std::overflow_error("requested field size overflows size_t");
    }
}

} // namespace phasefield
