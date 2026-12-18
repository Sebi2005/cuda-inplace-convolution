# CUDA In-Place Convolution

C++ and CUDA implementation of a 3×3 matrix convolution with
replicated borders. The result overwrites the original matrix,
without allocating a second full matrix.


## Implementations

- Sequential CPU convolution using three rolling row buffers.
- CUDA convolution processing one row per kernel launch.
- CUDA convolution processing multiple row bands concurrently.

The band implementation uses a maximum of 32 bands and requires
O(N) auxiliary memory for square N×N matrices.

## Technologies

- C++17
- CUDA Toolkit 13.2
- CMake
- CLion
- MSVC on Windows

Tested on an NVIDIA GeForce RTX 5060 Laptop GPU.

## Results

Each configuration was measured over 10 executions.
Every measured output was checked against the sequential reference.

| Matrix size | Sequential (ms) | Best CUDA bands (ms) | Speedup |
|-------------|----------------:|---------------------:|--------:|
| 10×10 | 0.000440 | 0.083158 | 0.005291× |
| 1000×1000 | 2.695610 | 0.125293 | 21.514484× |
| 10000×10000 | 272.453420 | 38.723495 | 7.035868× |

The best tested CUDA configuration for the two larger matrices
uses 512 threads per block and 32 bands.

Timings exclude file operations, memory allocation, and CPU–GPU
input/output transfers. They represent computation speedup.

## Running

Build the project in Release mode with a CUDA-compatible
C++ toolchain.

Run from the project root:

1. Generate input with `generate_input 1000 1000`.
2. Generate the reference with `CUDAConvolution reference`.
3. Run the CPU version with `CUDAConvolution sequential`.
4. Run CUDA bands with `CUDAConvolution cuda_bands 512 32`.

The executable paths depend on the selected build directory.

Run `benchmark.ps1` in PowerShell to collect benchmark results.
Generated matrix files and build artifacts are excluded from Git.