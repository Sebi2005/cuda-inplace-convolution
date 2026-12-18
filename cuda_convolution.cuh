#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

inline void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

// Release Unified Memory when its owning pointer is destroyed.
struct CudaManagedDeleter {
    void operator()(int* pointer) const noexcept {
        if (pointer != nullptr) {
            cudaFree(pointer);
        }
    }
};

using ManagedMatrix =
        std::unique_ptr<int[], CudaManagedDeleter>;

inline ManagedMatrix allocateMatrix(
        std::size_t count,
        bool deviceOnly = false) {

    int* pointer = nullptr;

    if (deviceOnly) {
        checkCuda(cudaMalloc(
                reinterpret_cast<void**>(&pointer),
                count * sizeof(int)
        ));
    }
    else {
        checkCuda(cudaMallocManaged(
                reinterpret_cast<void**>(&pointer),
                count * sizeof(int)
        ));
    }

    return ManagedMatrix(pointer);
}

// Own temporary GPU storage and release it automatically.
class DeviceBuffer {
public:
    int* data = nullptr;

    explicit DeviceBuffer(std::size_t count) {
        checkCuda(cudaMalloc(
                reinterpret_cast<void**>(&data),
                count * sizeof(int)
        ));
    }

    ~DeviceBuffer() {
        if (data != nullptr) {
            cudaFree(data);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Own a CUDA timing event.
class CudaEvent {
public:
    cudaEvent_t event{};

    CudaEvent() {
        checkCuda(cudaEventCreate(&event));
    }

    ~CudaEvent() {
        cudaEventDestroy(event);
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
};

// Small, read-only kernel shared by all GPU threads.
__constant__ int deviceKernel[9];

__global__ void convolveRow(
        int* matrix,
        int row,
        int columns,
        const int* previous,
        const int* current,
        const int* next) {

    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (j >= columns) {
        return;
    }

    int sum = 0;

    for (int b = 0; b < 3; b++) {
        int col = j + b - 1;

        if (col < 0) {
            col = 0;
        }
        else if (col >= columns) {
            col = columns - 1;
        }

        sum += previous[col] * deviceKernel[b];
        sum += current[col] * deviceKernel[3 + b];
        sum += next[col] * deviceKernel[6 + b];
    }

    matrix[
            static_cast<std::size_t>(row) * columns + j
    ] = sum;
}

inline double convolveCuda(
        int* matrix,
        int n,
        int m,
        const std::array<int, 9>& kernel,
        int threadsPerBlock) {

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, 0));

    if (threadsPerBlock <= 0 ||
        threadsPerBlock > properties.maxThreadsPerBlock) {
        throw std::invalid_argument(
                "Invalid number of threads per block."
        );
    }

    // One temporary allocation containing three row vectors.
    DeviceBuffer rows(static_cast<std::size_t>(3) * m);

    int* previous = rows.data;
    int* current = rows.data + m;
    int* next = rows.data + 2 * m;

    checkCuda(cudaMemcpyToSymbol(
            deviceKernel,
            kernel.data(),
            kernel.size() * sizeof(int)
    ));

    CudaEvent start;
    CudaEvent end;

    const std::size_t rowBytes =
            static_cast<std::size_t>(m) * sizeof(int);

    const int blocks =
            (m + threadsPerBlock - 1) / threadsPerBlock;

    checkCuda(cudaEventRecord(start.event));

    checkCuda(cudaMemcpyAsync(
            previous,
            matrix,
            rowBytes,
            cudaMemcpyDeviceToDevice
    ));

    checkCuda(cudaMemcpyAsync(
            current,
            matrix,
            rowBytes,
            cudaMemcpyDeviceToDevice
    ));

    for (int i = 0; i < n; i++) {
        const int nextRow = std::min(i + 1, n - 1);

        checkCuda(cudaMemcpyAsync(
                next,
                matrix + static_cast<std::size_t>(nextRow) * m,
                rowBytes,
                cudaMemcpyDeviceToDevice
        ));

        convolveRow<<<blocks, threadsPerBlock>>>(
                matrix, i, m, previous, current, next
        );

        checkCuda(cudaGetLastError());

        std::swap(previous, current);
        std::swap(current, next);
    }

    checkCuda(cudaEventRecord(end.event));
    checkCuda(cudaEventSynchronize(end.event));

    float milliseconds = 0.0f;

    checkCuda(cudaEventElapsedTime(
            &milliseconds,
            start.event,
            end.event
    ));

    return static_cast<double>(milliseconds);
}