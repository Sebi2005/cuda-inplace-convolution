//
// Created by Lenovo on 14.12.2026.
//
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[]) {
    try {
        int n = 10;
        int m = 10;

        if (argc != 1 && argc != 3) {
            throw std::invalid_argument(
                "Usage: generate_input [rows columns]"
            );
        }

        if (argc == 3) {
            n = std::stoi(argv[1]);
            m = std::stoi(argv[2]);
        }

        if (n <= 0 || n > 10000 ||
            m <= 0 || m > 10000) {
            throw std::invalid_argument(
                "Dimensions must be between 1 and 10000."
            );
            }

        std::ofstream output("date.txt");

        if (!output) {
            throw std::runtime_error(
                "Cannot create date.txt."
            );
        }

        // Matrix dimensions.
        output << n << ' ' << m << '\n';

        // The fixed 3 x 3 convolution kernel.
        output << "0 1 0\n";
        output << "1 2 1\n";
        output << "0 1 0\n";

        // A fixed seed makes input generation reproducible.
        std::mt19937 generator(42);
        std::uniform_int_distribution<int> distribution(0, 9);

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                if (j > 0) {
                    output << ' ';
                }

                output << distribution(generator);
            }

            output << '\n';
        }

        output.close();

        if (!output) {
            throw std::runtime_error(
                "Failed to write date.txt."
            );
        }

        std::cout << "Generated date.txt\n";
        std::cout << "Matrix: " << n << " x " << m << '\n';
        std::cout << "Kernel: 3 x 3\n";
    }
    catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}