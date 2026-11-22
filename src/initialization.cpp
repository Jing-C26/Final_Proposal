#include "phasefield/initialization.hpp"

namespace phasefield {
namespace {

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

double unit_interval(std::uint64_t value) {
    return static_cast<double>(splitmix64(value) >> 11U) * 0x1.0p-53;
}

} // namespace

std::vector<float> initialize_field(const Config &config) {
    std::vector<float> eta(config.values());
    for (std::size_t index = 0; index < eta.size(); ++index) {
        const double random_value =
            unit_interval(config.seed ^ static_cast<std::uint64_t>(index));
        eta[index] = static_cast<float>((2.0 * random_value - 1.0) * 0.001);
    }
    return eta;
}

} // namespace phasefield
