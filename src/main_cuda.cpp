#include "phasefield/cuda_solver.hpp"
#include "phasefield/driver.hpp"

int main(int argc, char **) {
    return phasefield::run_program(argc, "cuda", phasefield::evolve_cuda);
}
