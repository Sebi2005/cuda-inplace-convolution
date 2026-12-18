#include "cuda_convolution.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "cuda_bands.cuh"

struct Matrix {
    int n = 0;
    int m = 0;

    bool onDevice = false;

    std::array<int, 9> kernel{};
    ManagedMatrix values;
};

Matrix readInput(
        const std::string& filename,
        bool onDevice = false) {

    std::ifstream input(filename);

    if (!input) {
        throw std::runtime_error(
                "Cannot open file: " + filename
        );
    }

    Matrix matrix;
    matrix.onDevice = onDevice;

    if (!(input >> matrix.n >> matrix.m) ||
        matrix.n <= 0 || matrix.n > 10000 ||
        matrix.m <= 0 || matrix.m > 10000) {
        throw std::runtime_error(
                "Invalid matrix dimensions."
        );
        }

    for (int& coefficient : matrix.kernel) {
        if (!(input >> coefficient)) {
            throw std::runtime_error(
                    "Missing or invalid kernel coefficient."
            );
        }
    }

    const std::size_t count =
            static_cast<std::size_t>(matrix.n) * matrix.m;

    matrix.values = allocateMatrix(count, onDevice);

    std::vector<int> row(matrix.m);

    const std::size_t rowBytes =
            static_cast<std::size_t>(matrix.m) * sizeof(int);

    for (int i = 0; i < matrix.n; i++) {
        for (int j = 0; j < matrix.m; j++) {
            if (!(input >> row[j])) {
                throw std::runtime_error(
                        "Missing or invalid matrix value."
                );
            }
        }

        int* destination =
                matrix.values.get()
                + static_cast<std::size_t>(i) * matrix.m;

        if (onDevice) {
            checkCuda(cudaMemcpy(
                    destination,
                    row.data(),
                    rowBytes,
                    cudaMemcpyHostToDevice
            ));
        }
        else {
            std::copy_n(
                    row.data(),
                    matrix.m,
                    destination
            );
        }
    }

    return matrix;
}

void convolveSequential(
        Matrix& matrix,
        std::vector<int>& previous,
        std::vector<int>& current,
        std::vector<int>& next) {

    const int n = matrix.n;
    const int m = matrix.m;

    std::copy_n(matrix.values.get(), m, previous.data());
    std::copy_n(matrix.values.get(), m, current.data());

    for (int i = 0; i < n; i++) {
        const int nextRow = std::min(i + 1, n - 1);

        std::copy_n(
                matrix.values.get()
                    + static_cast<std::size_t>(nextRow) * m,
                m,
                next.data()
        );

        for (int j = 0; j < m; j++) {
            int sum = 0;

            for (int b = 0; b < 3; b++) {
                const int col =
                        std::clamp(j + b - 1, 0, m - 1);

                sum += previous[col] * matrix.kernel[b];
                sum += current[col] * matrix.kernel[3 + b];
                sum += next[col] * matrix.kernel[6 + b];
            }

            matrix.values[
                    static_cast<std::size_t>(i) * m + j
            ] = sum;
        }

        previous.swap(current);
        current.swap(next);
    }
}

void writeOutput(
        const std::string& filename,
        const Matrix& matrix) {

    std::ofstream output(filename);

    if (!output) {
        throw std::runtime_error(
                "Cannot create file: " + filename
        );
    }

    output << matrix.n << ' ' << matrix.m << '\n';

    std::vector<int> row(matrix.m);

    const std::size_t rowBytes =
            static_cast<std::size_t>(matrix.m) * sizeof(int);

    for (int i = 0; i < matrix.n; i++) {
        const int* source =
                matrix.values.get()
                + static_cast<std::size_t>(i) * matrix.m;

        if (matrix.onDevice) {
            checkCuda(cudaMemcpy(
                    row.data(),
                    source,
                    rowBytes,
                    cudaMemcpyDeviceToHost
            ));

            source = row.data();
        }

        for (int j = 0; j < matrix.m; j++) {
            if (j > 0) {
                output << ' ';
            }

            output << source[j];
        }

        output << '\n';
    }

    output.close();

    if (!output) {
        throw std::runtime_error(
                "Failed to write file: " + filename
        );
    }
}

void verifyOutput(
        const std::string& referenceFile,
        const std::string& actualFile) {

    std::ifstream reference(referenceFile);
    std::ifstream actual(actualFile);

    if (!reference || !actual) {
        throw std::runtime_error(
                "Cannot open verification files. "
                "Run reference mode first."
        );
    }

    int expected;
    int obtained;

    while (reference >> expected) {
        if (!(actual >> obtained) || expected != obtained) {
            throw std::runtime_error(
                    "Output differs from the reference."
            );
        }
    }

    if (!reference.eof()) {
        throw std::runtime_error(
                "Invalid content in reference file."
        );
    }

    actual >> std::ws;

    if (!actual.eof()) {
        throw std::runtime_error(
                "Unexpected extra content in output file."
        );
    }
}

int main(int argc, char* argv[]) {
    try {
        const std::string mode =
                argc > 1 ? argv[1] : "sequential";

        if (mode != "reference" &&
            mode != "sequential" &&
            mode != "cuda" &&
            mode != "cuda_bands") {
            throw std::invalid_argument(
                    "Usage: CUDAConvolution "
                    "reference|sequential|cuda|cuda_bands "
                    "[threadsPerBlock] [bands]"
            );
        }

        const int threadsPerBlock =
                argc > 2 ? std::stoi(argv[2]) : 256;

        const int requestedBands =
                argc > 3 ? std::stoi(argv[3]) : 32;

        const bool useGpu =
        mode == "cuda" || mode == "cuda_bands";

        Matrix matrix = readInput("date.txt", useGpu);

        double milliseconds = 0.0;

        if (mode == "cuda") {
            milliseconds = convolveCuda(
                    matrix.values.get(),
                    matrix.n,
                    matrix.m,
                    matrix.kernel,
                    threadsPerBlock
            );
        }
        else if (mode == "cuda_bands") {
            milliseconds = convolveCudaBands(
                    matrix.values.get(),
                    matrix.n,
                    matrix.m,
                    matrix.kernel,
                    threadsPerBlock,
                    requestedBands
            );
        }
        else {
            std::vector<int> previous(matrix.m);
            std::vector<int> current(matrix.m);
            std::vector<int> next(matrix.m);

            const auto start =
                    std::chrono::steady_clock::now();

            convolveSequential(
                    matrix, previous, current, next
            );

            const auto end =
                    std::chrono::steady_clock::now();

            milliseconds =
                    std::chrono::duration<double, std::milli>(
                            end - start
                    ).count();
        }

        const std::string outputFile =
                mode == "reference"
                ? "reference.txt"
                : "output.txt";

        writeOutput(outputFile, matrix);

        if (mode != "reference") {
            verifyOutput("reference.txt", "output.txt");
            std::cout << "Result matches the reference.\n";
        }

        std::cout << "Variant: " << mode << '\n';

        std::cout << "Matrix: "
                  << matrix.n << " x " << matrix.m << '\n';

        if (mode == "cuda" || mode == "cuda_bands") {
            std::cout << "Threads per block: "
                      << threadsPerBlock << '\n';
        }

        if (mode == "cuda") {
            std::cout << "Blocks per row: "
                      << (matrix.m + threadsPerBlock - 1)
                         / threadsPerBlock
                      << '\n';
        }
        else if (mode == "cuda_bands") {
            std::cout << "Bands / blocks: "
                      << std::min(requestedBands, matrix.n)
                      << '\n';
        }

        std::cout << "Saved: " << outputFile << '\n';

        std::cout << std::fixed << std::setprecision(6)
                  << "Computation time: "
                  << milliseconds << " ms\n";
    }
    catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}