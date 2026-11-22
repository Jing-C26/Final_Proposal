#include "phasefield/read.hpp"
#include "phasefield/cuda_solver.hpp"
#include "phasefield/initialization.hpp"
#include "phasefield/output.hpp"
#include "phasefield/postprocess.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>

int main(int argc, char **) {
    try {
        if (argc != 1)
            throw std::invalid_argument(
                "This program takes no command-line parameters; edit phasefield.in in the working directory.");
        const phasefield::Config config = phasefield::read_config();
        const phasefield::RunResult result =
            phasefield::evolve_cuda(config, phasefield::initialize_field(config));
        const phasefield::FieldAnalysis analysis =
            phasefield::analyze_field(config, result.eta);
        phasefield::write_outputs(config, "cuda", result, analysis);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
