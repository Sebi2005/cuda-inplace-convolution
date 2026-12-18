#pragma once

#include "cuda_convolution.cuh"

__global__ void saveBandBoundaries(
        const int* matrix,
        int n,
        int m,
        int bands,
        int* top,
        int* bottom) {

    const int band = static_cast<int>(blockIdx.x);

    const int startRow = band * n / bands;
    const int endRow = (band + 1) * n / bands;

    const int topRow = startRow > 0 ? startRow - 1 : 0;
    const int bottomRow = endRow < n ? endRow : n - 1;

    const std::size_t boundaryOffset =
            static_cast<std::size_t>(band) * m;

    for (int j = static_cast<int>(threadIdx.x);
         j < m;
         j += static_cast<int>(blockDim.x)) {

        top[boundaryOffset + j] =
                matrix[
                        static_cast<std::size_t>(topRow) * m + j
                ];

        bottom[boundaryOffset + j] =
                matrix[
                        static_cast<std::size_t>(bottomRow) * m + j
                ];
    }
}

__global__ void convolveBands(
        int* matrix,
        int n,
        int m,
        int bands,
        const int* top,
        const int* bottom,
        int* rowBuffers) {

    const int band = static_cast<int>(blockIdx.x);

    const int startRow = band * n / bands;
    const int endRow = (band + 1) * n / bands;

    const std::size_t boundaryOffset =
            static_cast<std::size_t>(band) * m;

    const std::size_t bufferOffset =
            static_cast<std::size_t>(band) * 3 * m;

    int* previous = rowBuffers + bufferOffset;
    int* current = previous + m;
    int* next = current + m;

    for (int j = static_cast<int>(threadIdx.x);
         j < m;
         j += static_cast<int>(blockDim.x)) {

        previous[j] = top[boundaryOffset + j];

        current[j] =
                matrix[
                        static_cast<std::size_t>(startRow) * m + j
                ];
    }

    __syncthreads();

    for (int i = startRow; i < endRow; i++) {

        for (int j = static_cast<int>(threadIdx.x);
             j < m;
             j += static_cast<int>(blockDim.x)) {

            if (i == endRow - 1) {
                next[j] = bottom[boundaryOffset + j];
            }
            else {
                next[j] =
                        matrix[
                                static_cast<std::size_t>(i + 1) * m + j
                        ];
            }
        }

        __syncthreads();

        for (int j = static_cast<int>(threadIdx.x);
             j < m;
             j += static_cast<int>(blockDim.x)) {

            int sum = 0;

            for (int b = 0; b < 3; b++) {
                int col = j + b - 1;

                if (col < 0) {
                    col = 0;
                }
                else if (col >= m) {
                    col = m - 1;
                }

                sum += previous[col] * deviceKernel[b];
                sum += current[col] * deviceKernel[3 + b];
                sum += next[col] * deviceKernel[6 + b];
            }

            matrix[
                    static_cast<std::size_t>(i) * m + j
            ] = sum;
        }

        __syncthreads();

        int* temporary = previous;
        previous = current;
        current = next;
        next = temporary;
    }
}

inline double convolveCudaBands(
        int* matrix,
        int n,
        int m,
        const std::array<int, 9>& kernel,
        int threadsPerBlock,
        int requestedBands) {

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, 0));

    if (threadsPerBlock <= 0 ||
        threadsPerBlock > properties.maxThreadsPerBlock) {
        throw std::invalid_argument(
                "Invalid number of threads per block."
        );
    }

    if (requestedBands < 1 || requestedBands > 32) {
        throw std::invalid_argument(
                "The number of bands must be between 1 and 32."
        );
    }

    const int bands = std::min(requestedBands, n);

    const std::size_t bandElements =
            static_cast<std::size_t>(bands) * m;


    DeviceBuffer auxiliary(5 * bandElements);

    int* top = auxiliary.data;
    int* bottom = top + bandElements;
    int* rowBuffers = bottom + bandElements;

    checkCuda(cudaMemcpyToSymbol(
            deviceKernel,
            kernel.data(),
            kernel.size() * sizeof(int)
    ));

    CudaEvent start;
    CudaEvent end;

    checkCuda(cudaEventRecord(start.event));

    saveBandBoundaries<<<bands, threadsPerBlock>>>(
            matrix, n, m, bands, top, bottom
    );

    checkCuda(cudaGetLastError());

    convolveBands<<<bands, threadsPerBlock>>>(
            matrix, n, m, bands, top, bottom, rowBuffers
    );

    checkCuda(cudaGetLastError());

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