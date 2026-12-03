require "./quantized_cuda_matrix"

module SHAInet
  # A resident fp32 weight behind the QuantizedWeight interface, so a block whose weights are left
  # unquantized still takes the device-chained decode path (block_device_capable? and
  # device_resident_capable? accept any QuantizedWeight). Plain CudaMatrix weights fall back to the
  # host-staged path, which uploads and reads back every projection: on Qwen3-TTS-0.6B that was
  # 0.47 ms per block against the device path's few kernel launches.
  #
  # Exists for models that lose too much under Q8: Qwen3-TTS's code predictor matched the fp32
  # reference on 93.3% of greedy codes with Q8 weights and 99.8% with these.
  #
  # Logical shape is [rows = K (in), cols = N (out)], like the matrix it wraps. cuBLAS runs on the
  # default stream, as do the custom kernels, so no synchronize is needed between them.
  class DenseCudaWeight
    include QuantizedWeight

    getter weight : CudaMatrix

    def initialize(@weight : CudaMatrix)
    end

    def self.from_simple(w : SimpleMatrix) : DenseCudaWeight
      new(w.to_cuda)
    end

    def rows : Int32
      @weight.rows
    end

    def cols : Int32
      @weight.cols
    end

    def device_bytes : UInt64
      @weight.rows.to_u64 * @weight.cols.to_u64 * 4_u64
    end

    def gemv(x : CudaMatrix) : CudaMatrix
      gemv_into(x, CudaMatrix.new(x.rows, cols))
    end

    def gemv_into(x : CudaMatrix, result : CudaMatrix) : CudaMatrix
      raise ArgumentError.new("dimension mismatch: x.cols=#{x.cols} vs K=#{rows}") unless x.cols == rows
      raise ArgumentError.new("result shape mismatch") unless result.rows == x.rows && result.cols == cols
      x.sync_to_device!("dense_gemv_in") unless x.device_dirty?
      handle = CUDA.create_handle
      begin
        # Row-major C = X * W computed as column-major C^T = W^T * X^T, as CudaMatrix#* does.
        CUDA.gemm(handle, @weight.device_ptr.not_nil!, x.device_ptr.not_nil!, result.device_ptr.not_nil!,
          cols, x.rows, rows, cols, rows, cols)
      ensure
        CUDA.destroy_handle(handle)
      end
      result.mark_device_dirty!
      result
    end
  end
end
