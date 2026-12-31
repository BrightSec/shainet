module SHAInet
  # Keep the GGUF byte layout on device. Decode reads packed weights directly;
  # large prefills share one bounded unpack buffer across the whole network.
  class DoryWeight
    include QuantizedWeight

    class Scratch
      CAPACITY = 8 * 1024 * 1024
      @ptr = Pointer(Float32).null

      def pointer : Pointer(Float32)
        if @ptr.null?
          ptr = Pointer(Void).null
          CUDA.malloc(pointerof(ptr), CAPACITY.to_u64 * sizeof(Float32))
          @ptr = ptr.as(Pointer(Float32))
        end
        @ptr
      end

      def finalize
        CUDA.free(@ptr.as(Pointer(Void))) unless @ptr.null?
      end
    end

    getter rows : Int32
    getter cols : Int32
    getter device_bytes : UInt64
    @ptr = Pointer(UInt8).null
    @type : Int32
    @stride : UInt64
    @scale : Float32

    def initialize(host : GGUFHostMatrix, @scratch : Scratch)
      raise "Dory2 CUDA kernels unavailable" unless CUDA.dory_available?
      type = host.ggml_type
      unless type.nvfp4? || type.bf16? || type.f16? || type.f32?
        raise ArgumentError.new("unsupported Dory2 device weight #{type}")
      end
      @rows, @cols, @type = host.rows, host.cols, type.value.to_i32
      @scale = host.@scale
      bytes, values = GGUF::BLOCK_SIZE[type]
      @stride = @rows.to_u64 // values * bytes
      @device_bytes = @stride * @cols
      ptr = Pointer(Void).null
      CUDA.malloc(pointerof(ptr), @device_bytes)
      @ptr = ptr.as(Pointer(UInt8))
      src = (host.@base + host.@offset).as(Pointer(Void))
      unless CUDA.memcpy(ptr, src, @device_bytes, CUDA::MemcpyKind::HostToDevice) == 0
        raise "Dory2 weight upload failed"
      end
    end

    def finalize
      CUDA.free(@ptr.as(Pointer(Void))) unless @ptr.null?
    end

    def gemv(x : CudaMatrix) : CudaMatrix
      gemv_into(x, CudaMatrix.new(x.rows, @cols))
    end

    def gemv_into(x : CudaMatrix, result : CudaMatrix) : CudaMatrix
      unless x.cols == @rows && result.rows == x.rows && result.cols == @cols
        raise ArgumentError.new("Dory2 device projection shape mismatch")
      end
      x.sync_to_device!("dory_input") unless x.device_dirty?
      xp = x.device_ptr.not_nil!
      yp = result.device_ptr.not_nil!
      if x.rows < 8 || @rows > Scratch::CAPACITY
        CUDA.dory_project(@ptr, xp, yp, @type, x.rows, @cols, @rows, @scale)
      else
        handle = CUDA.create_handle
        begin
          block = Scratch::CAPACITY // @rows
          tmp = @scratch.pointer
          (0...@cols).step(block) do |offset|
            n = Math.min(block, @cols - offset)
            CUDA.dory_project(@ptr + offset * @stride, Pointer(Float32).null, tmp, @type, x.rows, n, @rows, @scale)
            status = CUDA.gemm_tn(handle, tmp, xp, yp + offset, n, x.rows, @rows, @rows, @rows, @cols)
            raise "Dory2 cuBLAS projection failed (#{status})" unless status == 0
          end
        ensure
          CUDA.destroy_handle(handle)
        end
      end
      result.mark_device_dirty!
      result
    end
  end
end
