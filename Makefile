CXX := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra

BUILD_DIR := build
CPU_BIN := $(BUILD_DIR)/cpu_openmp

.PHONY: all cpu clean

all: cpu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

cpu: $(CPU_BIN)

$(CPU_BIN): src/cpu_openmp.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
