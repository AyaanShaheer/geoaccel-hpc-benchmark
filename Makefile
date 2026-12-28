CXX := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra

NVCC := nvcc
CUDA_HOST_COMPILER ?= $(shell which g++-12 2>/dev/null || which g++)
NVCCFLAGS := -O3 -std=c++17 -ccbin $(CUDA_HOST_COMPILER) \
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_86,code=sm_86 \
	-gencode arch=compute_86,code=compute_86

BUILD_DIR := build
CPU_BIN := $(BUILD_DIR)/cpu_openmp
CUDA_BIN := $(BUILD_DIR)/gpu_cuda

.PHONY: all cpu cuda clean

all: cpu cuda

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

cpu: $(CPU_BIN)

cuda: $(CUDA_BIN)

$(CPU_BIN): src/cpu_openmp.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(CUDA_BIN): src/gpu_cuda.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
