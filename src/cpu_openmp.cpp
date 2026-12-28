#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

constexpr float ALPHA = 0.2f;

void init_grid(std::vector<float>& grid, int n) {
    std::fill(grid.begin(), grid.end(), 0.0f);
    int start = n / 4;
    int end = (3 * n) / 4;
    for (int i = start; i < end; ++i) {
        int row = i * n;
        for (int j = start; j < end; ++j) {
            grid[row + j] = 100.0f;
        }
    }
}

int main(int argc, char* argv[]) {
    int n = 1024;
    int steps = 200;
    int threads = omp_get_max_threads();
    std::string save_out = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            n = std::atoi(argv[++i]);
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--save-out" && i + 1 < argc) {
            save_out = argv[++i];
        }
    }

    omp_set_num_threads(threads);

    std::vector<float> u(static_cast<size_t>(n) * n, 0.0f);
    std::vector<float> u_next(static_cast<size_t>(n) * n, 0.0f);
    init_grid(u, n);

    auto t0 = std::chrono::steady_clock::now();

    for (int s = 0; s < steps; ++s) {
        #pragma omp parallel for schedule(static)
        for (int i = 1; i < n - 1; ++i) {
            const int row = i * n;
            const float* __restrict__ u_ptr = u.data();
            float* __restrict__ next_ptr = u_next.data();
            for (int j = 1; j < n - 1; ++j) {
                const int idx = row + j;
                next_ptr[idx] = u_ptr[idx] + ALPHA * (
                    u_ptr[idx + n] + u_ptr[idx - n] +
                    u_ptr[idx + 1] + u_ptr[idx - 1] -
                    4.0f * u_ptr[idx]
                );
            }
        }
        std::swap(u, u_next);
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (!save_out.empty()) {
        std::ofstream out(save_out, std::ios::binary);
        out.write(reinterpret_cast<const char*>(u.data()),
                  static_cast<std::streamsize>(u.size() * sizeof(float)));
    }

    double interior = static_cast<double>(n - 2) * static_cast<double>(n - 2);
    double mlups = (interior * steps) / (elapsed * 1e6);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"backend\": \"cpp_openmp_" << threads << "t\", "
              << "\"grid_size\": " << n << ", "
              << "\"steps\": " << steps << ", "
              << "\"threads\": " << threads << ", "
              << "\"elapsed_sec\": " << elapsed << ", "
              << "\"mlups\": " << std::setprecision(2) << mlups << "}"
              << std::endl;

    return 0;
}

