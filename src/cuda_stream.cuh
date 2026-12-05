#pragma once

#include "cuda_dense.cuh"

namespace phasefield::cuda_detail {

std::size_t dense_device_bytes(const Config &config, CudaUpdate update,
                               std::size_t value_bytes = sizeof(float));

// Returns at a completed global step when stop_after_step requests a storage change.
using StreamStop = std::function<bool(int, const std::vector<float> &)>;
void stream_dense(const Config &config, const cudaDeviceProp &device, std::size_t budget,
                  std::vector<float> &field, int &step, const SnapshotCallback &snapshot,
                  RunResult &result, const StreamStop &stop_after_step = {});

void stream_packed(const Config &config, const cudaDeviceProp &device, std::size_t budget,
                   std::vector<float> &initial, const SnapshotCallback &snapshot, RunResult &result);

} // namespace phasefield::cuda_detail
