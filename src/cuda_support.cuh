#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace phasefield::cuda_detail {

inline void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

template <typename T> class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        check(cudaMalloc(reinterpret_cast<void **>(&data_), count * sizeof(T)), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr)
            cudaFree(data_);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *get() { return data_; }
    const T *get() const { return data_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

    void swap(DeviceBuffer &other) noexcept {
        T *temporary = data_;
        data_ = other.data_;
        other.data_ = temporary;
        const std::size_t count = count_;
        count_ = other.count_;
        other.count_ = count;
    }

  private:
    T *data_ = nullptr;
    std::size_t count_ = 0;
};

void transpose_field(const float *input, float *output, std::size_t rows, std::size_t columns);

class Event {
  public:
    Event() { check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() {
        if (event_ != nullptr)
            cudaEventDestroy(event_);
    }

    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;

    cudaEvent_t get() const { return event_; }

  private:
    cudaEvent_t event_ = nullptr;
};

} // namespace phasefield::cuda_detail
