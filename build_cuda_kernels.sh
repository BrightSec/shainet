#!/bin/bash

# Build script for SHAInet CUDA kernels
# This will compile the CUDA kernels needed for GPU acceleration
# Called automatically during 'shards install' post-install

echo "Building SHAInet CUDA kernels..."

# Check if NVCC is available
if ! command -v nvcc &> /dev/null; then
    echo "Warning: nvcc (CUDA compiler) not found."
    echo "CUDA kernels will not be built - GPU acceleration will be limited."
    echo "To enable full GPU acceleration:"
    echo "  1. Install CUDA toolkit"
    echo "  2. Run: ./build_cuda_kernels.sh"
    echo "  3. Set LD_LIBRARY_PATH to include this directory"
    exit 0  # Exit successfully to not break shards install
fi

# Locate the CUDA toolkit: prefer nvcc's own install prefix, then common paths.
# Override by exporting CUDA_PATH.
if [ -z "${CUDA_PATH}" ]; then
    NVCC_BIN="$(command -v nvcc)"
    if [ -n "${NVCC_BIN}" ]; then
        CUDA_PATH="$(dirname "$(dirname "${NVCC_BIN}")")"
    elif [ -d /opt/cuda ]; then
        CUDA_PATH=/opt/cuda
    else
        CUDA_PATH=/usr/local/cuda
    fi
fi
SRC_DIR="src/shainet/native"
OUTPUT_LIB="libshainet_cuda_kernels.so"

# Detect the GPU's compute capability and target it (e.g. 8.9 -> sm_89).
# Override by exporting CUDA_ARCH (e.g. CUDA_ARCH=sm_89).
if [ -z "${CUDA_ARCH}" ]; then
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
    if [ -n "${CAP}" ]; then
        CUDA_ARCH="sm_${CAP}"
    else
        CUDA_ARCH="sm_75"  # oldest arch supported by recent CUDA toolkits
        echo "Note: could not detect GPU; defaulting to ${CUDA_ARCH}. Override with CUDA_ARCH=sm_XX."
    fi
fi

echo "Using CUDA toolkit at ${CUDA_PATH}, target architecture ${CUDA_ARCH}"

# Compilation flags
NVCC_FLAGS="-shared --compiler-options=-fPIC -O3 -arch=${CUDA_ARCH}"
INCLUDE_FLAGS="-I${CUDA_PATH}/include"
LIBRARY_FLAGS="-L${CUDA_PATH}/lib64 -lcurand -lcublas"

# Check if source file exists
if [ ! -f "${SRC_DIR}/cuda_kernels.cu" ]; then
    echo "Warning: ${SRC_DIR}/cuda_kernels.cu not found"
    echo "CUDA kernels cannot be built - falling back to CPU-only mode"
    exit 0  # Exit successfully to not break shards install
fi

echo "Compiling CUDA kernels..."
nvcc ${NVCC_FLAGS} \
     ${INCLUDE_FLAGS} \
     ${LIBRARY_FLAGS} \
     -o ${OUTPUT_LIB} \
     ${SRC_DIR}/cuda_kernels.cu

if [ $? -eq 0 ]; then
    echo "✓ CUDA kernels compiled successfully: ${OUTPUT_LIB}"
    echo "✓ GPU acceleration is now available!"
    echo ""
    echo "Note: You may need to add this directory to LD_LIBRARY_PATH:"
    echo "  export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$(pwd)"
    
    # Test if the library can be loaded
    if [ -f "${OUTPUT_LIB}" ]; then
        echo "✓ Library file created successfully"
        echo "  Size: $(du -h ${OUTPUT_LIB} | cut -f1)"
    fi
else
    echo "Warning: CUDA kernel compilation failed"
    echo "SHAInet will fall back to CPU-only mode"
    echo "To fix this issue:"
    echo "  1. Check CUDA installation"
    echo "  2. Verify CUDA toolkit version compatibility"
    echo "  3. Run: ./build_cuda_kernels.sh manually"
    exit 0  # Exit successfully to not break shards install
fi

echo ""
echo "SHAInet installation completed!"

# ── CPU kernels (AVX2 Q4_K/Q6_K GEMV for offloaded layers) ──────────
CPU_KERNEL_SRC="src/shainet/native/cpu_kernels.c"
CPU_OUTPUT_LIB="libshainet_cpu_kernels.so"
if [ -f "${CPU_KERNEL_SRC}" ]; then
    echo ""
    echo "Building CPU AVX2 kernels..."
    if gcc -O3 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC \
         -o ${CPU_OUTPUT_LIB} ${CPU_KERNEL_SRC} -lgomp 2>/dev/null; then
        echo "  ✓ CPU AVX2 kernels built: ${CPU_OUTPUT_LIB} ($(du -h ${CPU_OUTPUT_LIB} | cut -f1))"
    else
        # Try without OpenMP
        if gcc -O3 -mavx2 -mfma -mf16c -shared -fPIC \
             -o ${CPU_OUTPUT_LIB} ${CPU_KERNEL_SRC} 2>/dev/null; then
            echo "  ✓ CPU AVX2 kernels built (no OpenMP): ${CPU_OUTPUT_LIB}"
        else
            echo "  ⚠ CPU AVX2 kernels failed to build (need gcc + AVX2 support)"
        fi
    fi
fi
echo ""
echo "GPU Acceleration Status:"
if [ -f "${OUTPUT_LIB}" ]; then
    echo "  ✓ CUDA kernels built successfully"
    echo "  ✓ GPU acceleration available"
    echo ""
    echo "To use GPU acceleration in your programs:"
    echo "  export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$(pwd)"
    echo ""
    echo "Verify with: crystal eval \"require './src/shainet'; puts SHAInet::CUDA.kernels_available?\""
else
    echo "  ⚠ CUDA kernels not built - using CPU-only mode"
    echo "  ⚠ GPU acceleration limited to basic operations"
    echo ""
    echo "To enable full GPU acceleration later:"
    echo "  1. Install CUDA toolkit"
    echo "  2. Run: ./build_cuda_kernels.sh"
fi
