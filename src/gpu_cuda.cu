#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

constexpr float ALPHA = 0.2f;
constexpr int TILE_X = 32;
constexpr int TILE_Y = 16;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err));                   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__global__ void diffusion_naive_kernel(const float* __restrict__ u,
                                       float* __restrict__ u_next, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int row = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (row < n - 1 && col < n - 1) {
        int idx = row * n + col;
        float c = u[idx];
        u_next[idx] = c + ALPHA * (
            u[idx + n] + u[idx - n] + u[idx + 1] + u[idx - 1] - 4.0f * c
        );
    }
}

__global__ void diffusion_shared_kernel(const float* __restrict__ u,
                                        float* __restrict__ u_next, int n) {
    // 1-cell halo on all four sides for 5-point stencil
    __shared__ float tile[TILE_Y + 2][TILE_X + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE_X + tx + 1;
    int row = blockIdx.y * TILE_Y + ty + 1;
    int sx = tx + 1;
    int sy = ty + 1;

    if (row < n - 1 && col < n - 1) {
        tile[sy][sx] = u[row * n + col];

        // Load top and bottom halos (handles partial edge blocks cleanly)
        if (ty == 0) {
            tile[0][sx] = u[(row - 1) * n + col];
        }
        if (ty == TILE_Y - 1 || row == n - 2) {
            tile[sy + 1][sx] = u[(row + 1) * n + col];
        }

        // Load left and right halos
        if (tx == 0) {
            tile[sy][0] = u[row * n + (col - 1)];
        }
        if (tx == TILE_X - 1 || col == n - 2) {
            tile[sy][sx + 1] = u[row * n + (col + 1)];
        }
    }

    __syncthreads();

    if (row < n - 1 && col < n - 1) {
        float c = tile[sy][sx];
        u_next[row * n + col] = c + ALPHA * (
            tile[sy + 1][sx] + tile[sy - 1][sx] +
            tile[sy][sx + 1] + tile[sy][sx - 1] -
            4.0f * c
        );
    }
}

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
    std::string mode = "shared";
    std::string save_out = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--size" && i + 1 < argc) {
            n = std::atoi(argv[++i]);
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--save-out" && i + 1 < argc) {
            save_out = argv[++i];
        }
    }

    if (mode != "naive" && mode != "shared") {
        std::fprintf(stderr, "Invalid --mode '%s' (use 'naive' or 'shared')\n", mode.c_str());
        return EXIT_FAILURE;
    }

    // Initialize CUDA context before timing
    CUDA_CHECK(cudaFree(0));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    size_t num_elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    size_t bytes = num_elems * sizeof(float);
    std::vector<float> h_u(num_elems, 0.0f);
    init_grid(h_u, n);

    float* d_u = nullptr;
    float* d_u_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, bytes));
    CUDA_CHECK(cudaMalloc(&d_u_next, bytes));

    dim3 block(TILE_X, TILE_Y);
    dim3 grid((n - 2 + TILE_X - 1) / TILE_X, (n - 2 + TILE_Y - 1) / TILE_Y);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    auto wall_t0 = std::chrono::steady_clock::now();

    // Host-to-Device transfer (both buffers initialized so boundaries stay 0.0)
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_u_next, 0, bytes));

    // Timed GPU kernel loop
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int s = 0; s < steps; ++s) {
        if (mode == "naive") {
            diffusion_naive_kernel<<<grid, block>>>(d_u, d_u_next, n);
        } else {
            diffusion_shared_kernel<<<grid, block>>>(d_u, d_u_next, n);
        }
        std::swap(d_u, d_u_next);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));

    // Device-to-Host transfer
    CUDA_CHECK(cudaMemcpy(h_u.data(), d_u, bytes, cudaMemcpyDeviceToHost));

    auto wall_t1 = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(wall_t1 - wall_t0).count();
    double kernel_sec = static_cast<double>(kernel_ms) / 1000.0;
    double transfer_sec = std::max(0.0, total_sec - kernel_sec);

    if (!save_out.empty()) {
        std::ofstream out(save_out, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h_u.data()),
                  static_cast<std::streamsize>(bytes));
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_u_next));

    double interior = static_cast<double>(n - 2) * static_cast<double>(n - 2);
    double kernel_mlups = (interior * steps) / (kernel_sec * 1e6);
    double total_mlups = (interior * steps) / (total_sec * 1e6);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"backend\": \"cuda_" << mode << "\", "
              << "\"gpu\": \"" << prop.name << "\", "
              << "\"grid_size\": " << n << ", "
              << "\"steps\": " << steps << ", "
              << "\"elapsed_sec\": " << kernel_sec << ", "
              << "\"total_elapsed_sec\": " << total_sec << ", "
              << "\"transfer_sec\": " << transfer_sec << ", "
              << "\"mlups\": " << std::setprecision(2) << kernel_mlups << ", "
              << "\"total_mlups\": " << total_mlups << "}"
              << std::endl;

    return 0;
}

