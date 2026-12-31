module SHAInet
  # GGUF weights stay packed in host memory. Only the CudaMatrix overloads
  # transfer activations, for a mixed host/device inference chain.
  class GGUFHostMatrix
    include QuantizedWeight

    getter rows : Int32
    getter cols : Int32
    getter ggml_type : GGUF::GGMLType

    @base : Pointer(UInt8)
    @byte_size : UInt64
    # Keep the original allocation alive for split projections not backed by mmap.
    @owned : Bytes?

    def initialize(@rows, @cols, @ggml_type, @base, @byte_size, @owned : Bytes? = nil, *, @offset : UInt64 = 0_u64, @scale : Float32 = 1_f32)
      unless GGUFHostMatrix.host_type_supported?(@ggml_type)
        raise ArgumentError.new("GGUFHostMatrix: no CPU GEMV for #{@ggml_type}")
      end
      bytes, values = GGUF::BLOCK_SIZE[@ggml_type]
      unless @rows > 0 && @cols > 0 && @rows % values == 0 && !@base.null? &&
             @byte_size >= (@rows.to_u64 // values) * bytes * @cols
        raise ArgumentError.new("invalid #{@ggml_type} weight: #{@rows} x #{@cols}, #{@byte_size} bytes")
      end
    end

    private def host_ptr
      @base + @offset
    end

    def self.host_type_supported?(t : GGUF::GGMLType) : Bool
      CPUKernels.supported?(t)
    end

    def self.host_type_fast?(t : GGUF::GGMLType) : Bool
      t.q4_k? || t.q6_k?
    end

    def device_bytes : UInt64
      0_u64
    end

    def gemv(x : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("expected #{@rows} input columns, got #{x.cols}") unless x.cols == @rows
      result = SimpleMatrix.new(x.rows, @cols)
      project(x.data.to_unsafe, result.data.to_unsafe, x.rows)
      result
    end

    private def project(x : Pointer(Float32), y : Pointer(Float32), m : Int32)
      ok = case @ggml_type
           when .q4_k? then CPUKernels.gemv_q4k(x, host_ptr, y, m, @cols, @rows)
           when .q6_k? then CPUKernels.gemv_q6k(x, host_ptr, y, m, @cols, @rows)
           else             CPUKernels.gemv_any_host(@ggml_type.value.to_i32, host_ptr, x, y, m, @cols, @rows)
           end
      raise ArgumentError.new("GGUFHostMatrix: CPU projection failed for #{@ggml_type}") unless ok
      unless @scale == 1_f32
        (m * @cols).times { |i| y[i] *= @scale }
      end
    end

    def gemv(x : CudaMatrix) : CudaMatrix
      gemv_into(x, CudaMatrix.new(x.rows, @cols))
    end

    # Large batches can amortize staging a host weight on the device.
    DEFAULT_BATCH_DEVICE_MIN_ROWS = 32
    @@debug : Bool = ENV["SHAINET_DEBUG"]? == "1"
    @@offload_op : Bool = ENV.fetch("SHAINET_HOST_OFFLOAD_OP", "1") != "0"
    @@batch_device_min_rows : Int32?

    def self.batch_device_min_rows : Int32
      @@batch_device_min_rows ||= ENV["SHAINET_HOST_OFFLOAD_MIN_ROWS"]?.try(&.to_i?) || DEFAULT_BATCH_DEVICE_MIN_ROWS
    end

    def gemv_into(x : CudaMatrix, result : CudaMatrix) : CudaMatrix
      unless x.cols == @rows && result.rows == x.rows && result.cols == @cols
        raise ArgumentError.new("GGUFHostMatrix: projection shape mismatch")
      end
      if @@debug
        STDERR.puts "  [gguf host gemv] #{@ggml_type} M=#{x.rows} N=#{@cols} K=#{@rows} bytes=#{@byte_size}"
      end
      if x.rows >= GGUFHostMatrix.batch_device_min_rows && @@offload_op && @scale == 1_f32
        if staged = GGUFMatrix.stage_host(@rows, @cols, @ggml_type, host_ptr, @byte_size)
          return staged.gemm_into(x, result)
        end
      end

      x.sync_from_device!("gguf_host_in") if x.device_dirty?
      project(x.raw_data.to_unsafe, result.raw_data.to_unsafe, x.rows)
      result.mark_device_clean!
      result.mark_host_modified!
      result.sync_to_device!("gguf_host_out")
      result.mark_device_dirty!
      result
    end

    def free!
    end
  end
end
