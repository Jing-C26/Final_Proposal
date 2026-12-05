#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace phasefield {

struct CudaSparseOptions {
    bool enabled = false;
    float threshold = 1e-5f;
    int check_interval = 200;
    int confirmations = 2;
    double work_fraction = 0.25;
    double storage_fraction = 0.70;
};

enum class CudaLayout { Aos, Soa };
enum class CudaUpdate { Auto, TwoPass, BlockFused, CellFused, Tiled };

template <typename Option> struct CudaOptionName {
    Option value;
    std::string_view name;
};

inline constexpr std::array cuda_layout_names{
    CudaOptionName<CudaLayout>{CudaLayout::Aos, "aos"},
    CudaOptionName<CudaLayout>{CudaLayout::Soa, "soa"},
};
inline constexpr std::array cuda_update_names{
    CudaOptionName<CudaUpdate>{CudaUpdate::Auto, "auto"},
    CudaOptionName<CudaUpdate>{CudaUpdate::TwoPass, "two_pass"},
    CudaOptionName<CudaUpdate>{CudaUpdate::BlockFused, "block_fused"},
    CudaOptionName<CudaUpdate>{CudaUpdate::CellFused, "cell_fused"},
    CudaOptionName<CudaUpdate>{CudaUpdate::Tiled, "tiled"},
};

template <typename Option, std::size_t N>
std::string_view cuda_option_name(Option value, const std::array<CudaOptionName<Option>, N> &names) {
    for (const auto &entry : names)
        if (entry.value == value)
            return entry.name;
    return {};
}

struct CudaKernelAlias {
    std::string_view name;
    CudaLayout layout;
    CudaUpdate update;
};

inline constexpr std::array cuda_kernel_aliases{
    CudaKernelAlias{"naive", CudaLayout::Aos, CudaUpdate::TwoPass},
    CudaKernelAlias{"fused_aos", CudaLayout::Aos, CudaUpdate::CellFused},
    CudaKernelAlias{"fused_soa", CudaLayout::Soa, CudaUpdate::CellFused},
    CudaKernelAlias{"tiled_soa", CudaLayout::Soa, CudaUpdate::Tiled},
};

inline std::string cuda_kernel_label(CudaLayout layout, CudaUpdate update) {
    for (const auto &alias : cuda_kernel_aliases)
        if (layout == alias.layout && update == alias.update)
            return std::string(alias.name);
    return std::string(cuda_option_name(update, cuda_update_names)) + "_" +
           std::string(cuda_option_name(layout, cuda_layout_names));
}

} // namespace phasefield
