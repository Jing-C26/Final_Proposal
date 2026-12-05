#include "phasefield/driver.hpp"

#include "phasefield/initialization.hpp"
#include "phasefield/output.hpp"
#include "phasefield/postprocess.hpp"
#include "phasefield/read.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace phasefield {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}


} // namespace

int run_program(int argc, const char *backend, Solver solver) {
    try {
        if (argc != 1)
            throw std::invalid_argument(
                "This program takes no command-line parameters; edit phasefield.in in "
                "the working directory (and set OMP_NUM_THREADS for the OpenMP build).");
        const Config config = read_config();
        const auto total_start = Clock::now();

        auto stage_start = Clock::now();
        std::vector<float> initial = initialize_field(config);
        const double init_ms = ms_since(stage_start);

        auto on_snapshot = open_run_output(config);
        RunResult result = solver(config, std::move(initial), on_snapshot);
        if (config.needs_final_snapshot()) {
            stage_start = Clock::now();
            if (result.device_analysis) {
                const auto *tags = config.snapshot_orientations ? &result.final_orientation_tags : nullptr;
                on_snapshot(config.steps, {result.device_analysis->mean_phi,
                    config.snapshot_fields ? result.field() : FieldView{}, tags});
            } else {
                emit_host_snapshot(config, config.steps, result.field(), on_snapshot);
            }
            result.timing.snapshot_ms += ms_since(stage_start);
        }
        on_snapshot = nullptr; // closes snapshots.csv
        result.timing.init_ms += init_ms;

        stage_start = Clock::now();
        const FieldAnalysis analysis = result.device_analysis
            ? std::move(*result.device_analysis) : analyze_field(config, result.field());
        result.timing.analysis_ms += ms_since(stage_start);

        stage_start = Clock::now();
        write_field_outputs(config, result, analysis);
        result.timing.output_ms = ms_since(stage_start);

        result.timing.total_ms = ms_since(total_start);
        write_run_summary(config, backend, result, analysis);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}

}
