NVCC ?= /usr/local/cuda-13.0/bin/nvcc
CXX  ?= g++
AR   ?= ar

ARCH_FLAGS := -gencode arch=compute_121a,code=sm_121a -gencode arch=compute_121a,code=compute_121a
NVCC_FLAGS := -O3 -std=c++17 $(ARCH_FLAGS) -Iinclude --expt-relaxed-constexpr \
              -Xcompiler -fPIC -Xptxas -v -lineinfo

BUILD_DIR := build
SRC_DIR   := src
BENCH_DIR := bench

SRCS := $(SRC_DIR)/q4_runtime.cu \
        $(SRC_DIR)/q4_exl3_dense.cu \
        $(SRC_DIR)/q4_exl3_moe.cu \
        $(SRC_DIR)/q4_mxfp8_hc.cu \
        $(SRC_DIR)/q4_gdn.cu \
        $(SRC_DIR)/q4_head_screen.cu \
        $(SRC_DIR)/q4_attn_glue.cu

OBJS := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(SRCS))

LIB_SO := $(BUILD_DIR)/libq4_kernels.so
LIB_A  := $(BUILD_DIR)/libq4_kernels.a
BENCH  := $(BUILD_DIR)/q4_bench

.PHONY: all clean check-spills bench

all: $(LIB_SO) $(LIB_A) $(BENCH)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(SRC_DIR)/q4_common.cuh include/q4_kernels.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(LIB_SO): $(OBJS)
	$(NVCC) $(ARCH_FLAGS) -shared -o $@ $^ -lcudart

$(LIB_A): $(OBJS)
	$(AR) rcs $@ $^

$(BENCH): $(BENCH_DIR)/q4_bench.cu $(LIB_A) include/q4_kernels.h | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 $(ARCH_FLAGS) -Iinclude $< $(LIB_A) -o $@ -lcudart

clean:
	rm -rf $(BUILD_DIR)
