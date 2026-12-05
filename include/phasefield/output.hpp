#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

// Prepares the run directory and returns its snapshot writer, if enabled.
SnapshotCallback open_run_output(const Config &config);

// Writes final_eta.f32 and phi_midplane.pgm into config.output_dir.
void write_field_outputs(const Config &config, const RunResult &result,
                         const FieldAnalysis &analysis);

// Writes run_summary.txt (and echoes it to stdout). Called last so that the
// summary can include the cost of every earlier stage.
void write_run_summary(const Config &config, const char *backend,
                       const RunResult &result, const FieldAnalysis &analysis);

} // namespace phasefield
