#pragma once

#include "phasefield/types.hpp"

namespace phasefield {

using Solver = RunResult (*)(const Config &, std::vector<float>, const SnapshotCallback &);

// shared main() for every backend: reads phasefield.in, initializes the field,
// runs the solver with snapshots, writes outputs, and records stage timings
int run_program(int argc, const char *backend, Solver solver);

}
