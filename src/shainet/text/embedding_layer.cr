require "../basic/matrix_layer"

module SHAInet
  # Simple embedding lookup table. Maps integer token IDs to vectors of floats.
  class EmbeddingLayer < MatrixLayer
    property embeddings : SimpleMatrix | CudaMatrix
    # Optional Q4_K embedding backed by a raw pointer (mmap'd GGUF data).
    # When set, embed_cpu dequants only the requested rows instead of the whole
    # vocab -- turns a 5-minute full dequant into a millisecond per-row lookup.
    property q4k_embedding : Tuple(Pointer(UInt8), UInt64, Int32, Int32)? = nil
    # (ptr, byte_size, vocab, d) -- the Q4_K block data, dimensions
    # Any GGUF type with a CPU reference dequant, read one row per token from the mmap:
    # (ptr, type, vocab, d). Qwen4's token_embd is Q5_K.
    property row_embedding : Tuple(Pointer(UInt8), GGUF::GGMLType, Int32, Int32)? = nil

    # Gradient table is allocated lazily on first access (training only). For
    # inference via Network#run it is never touched, so we avoid a wasteful
    # [vocab, l_size] allocation (e.g. ~2.18 GB host + 2.18 GB device for a 7B).
    getter gradients : SimpleMatrix | CudaMatrix do
      @embeddings.is_a?(CudaMatrix) ? CudaMatrix.zeros(@embeddings.rows, @l_size) : SimpleMatrix.zeros(@embeddings.rows, @l_size)
    end

    getter current_ids = [] of Int32

    # True when the table lives in host RAM and #embed uploads only the gathered
    # rows. See #to_host! for why this is the right default at inference.
    getter? host_resident : Bool = false
    # Reusable host staging buffer for the gathered [ids, l_size] slice.
    @host_stage : Array(Float32) = Array(Float32).new

    # Pre-allocated workspace matrices to avoid allocations during forward pass
    @workspace_result : CudaMatrix?
    @last_ids_size : Int32 = 0

    def initialize(vocab_size : Int32, l_size : Int32, activation_function : ActivationFunction = SHAInet.none, *, rng : Random? = nil)
      super(l_size, activation_function, rng: rng)

      # SHAINET_EMBED_HOST=1 builds the table in host RAM from the start, so the
      # [vocab, l_size] device buffer is never allocated at all (that allocation
      # is a transient ~3.7 GB for a 150k-vocab 30B). Without it the table is
      # built on device as before and #to_host! can move it afterwards.
      @host_resident = CUDA.fully_available? && ENV["SHAINET_EMBED_HOST"]? == "1"
      mat_klass = (CUDA.fully_available? && !@host_resident) ? CudaMatrix : SimpleMatrix
      # Initialize with random values between -0.1 and 0.1
      @embeddings = mat_klass.new(vocab_size, l_size)
      gen = rng || Random.thread_default
      vocab_size.times do |r|
        l_size.times do |c|
          @embeddings[r, c] = gen.rand(-0.1..0.1)
        end
      end
    end

    # Move the embedding table to host RAM and release its device buffer.
    #
    # At inference the table is gather-only: a decode step reads one row per
    # token (a few KB), so keeping the whole [vocab, l_size] table resident buys
    # nothing while costing vocab * l_size * 4 bytes of VRAM. #embed still
    # returns a CudaMatrix — it gathers on the host and uploads just the
    # requested rows — so callers are unaffected.
    #
    # Not for training: gradient accumulation and #apply_gradients fall back to
    # their CPU branches once the table is off-device.
    def to_host!
      return if @host_resident
      emb = @embeddings
      if emb.is_a?(CudaMatrix)
        @embeddings = emb.to_simple
        emb.free!
      end
      @host_resident = true
    end

    # Convert embeddings and gradients to GPU
    def to_gpu!
      # Host-resident tables stay put: the whole point is to keep the
      # [vocab, l_size] buffer off the device. #embed handles the upload.
      return if @host_resident
      if CUDA.fully_available? && !@embeddings.is_a?(CudaMatrix)
        @embeddings = @embeddings.as(SimpleMatrix).to_cuda
        if g = @gradients
          @gradients = g.as(SimpleMatrix).to_cuda
        end

        # Return existing workspace to pool and reset
        if ws = @workspace_result
          CudaMatrix.return_workspace(ws)
        end
        @workspace_result = nil
        @last_ids_size = 0
      end
    end

    # Convert embeddings and gradients to CPU
    def to_cpu!
      if @embeddings.is_a?(CudaMatrix)
        @embeddings = @embeddings.as(CudaMatrix).to_simple
        if g = @gradients
          @gradients = g.as(CudaMatrix).to_simple
        end
        if ws = @workspace_result
          CudaMatrix.return_workspace(ws)
        end
        @workspace_result = nil
        @last_ids_size = 0
      end
    end

    # Migration helper for legacy models using hash based storage
    def self.from_hash(hash : Hash(Int32, Array(Float64)), activation_function : ActivationFunction = SHAInet.none)
      vocab_size = hash.keys.max? ? hash.keys.max + 1 : 0
      l_size = hash.values.first?.try(&.size) || 0
      layer = new(vocab_size, l_size, activation_function)
      hash.each do |id, vals|
        vals.each_with_index { |v, i| layer.embeddings[id, i] = v }
      end
      layer
    end

    # Retrieve embedding vector for a valid token id.
    def lookup(id : Int32) : Array(Float64)
      validate_ids([id])
      Array.new(@l_size) { |i| @embeddings[id, i].to_f64 }
    end

    private def validate_ids(ids : Array(Int32))
      vocab = @q4k_embedding.try(&.[2]) || @row_embedding.try(&.[2]) || @embeddings.rows
      ids.each do |id|
        raise IndexError.new("token id #{id} outside vocab 0...#{vocab}") unless 0 <= id < vocab
      end
    end

    private def record_ids(ids : Array(Int32))
      @current_ids.clear
      @current_ids.concat(ids)
    end

    # GPU path - retrieve embeddings for multiple ids as a CudaMatrix
    def embed(ids : Array(Int32)) : CudaMatrix
      validate_ids(ids)
      return embed_from_host(ids) if @host_resident && CUDA.fully_available?

      if !CUDA.fully_available? || !@embeddings.is_a?(CudaMatrix)
        # If we can't use GPU, ensure embeddings are converted to CudaMatrix first
        to_gpu! unless @embeddings.is_a?(CudaMatrix)
        # If still not CudaMatrix after conversion attempt, fallback to CPU + conversion
        return embed_cpu(ids).to_cuda unless @embeddings.is_a?(CudaMatrix)
      end

      # Ensure workspace result matrix is allocated for this batch size
      ensure_workspace_result(ids.size)
      result = @workspace_result.not_nil!

      # The table is written host-side (random init, or the loader's per-row
      # copy) and nothing else uploads it, so without this the gather below
      # reads an unpopulated device buffer and returns zeros. sync_to_device!
      # already no-ops when the host copy is unchanged, so this is free on the
      # steady-state path.
      @embeddings.as(CudaMatrix).sync_to_device!("embed_table")

      e_ptr = @embeddings.as(CudaMatrix).device_ptr
      r_ptr = result.device_ptr

      if e_ptr && r_ptr && !e_ptr.null? && !r_ptr.null?
        begin
          bytes = (ids.size * 4).to_u64
          ids_dev = Pointer(Int32).null
          CUDA.malloc(pointerof(ids_dev).as(Pointer(Pointer(Void))), bytes)
          CUDA.memcpy(ids_dev.as(Pointer(Void)), ids.to_unsafe.as(Pointer(Void)), bytes, CUDA::MemcpyKind::HostToDevice)
          begin
            CUDA.gather_rows(r_ptr, e_ptr, ids_dev, ids.size, @l_size)
          rescue
            ids.each_with_index do |id, row|
              src = e_ptr + id*@l_size
              dst = r_ptr + row*@l_size
              CUDA.memcpy(dst.as(Pointer(Void)), src.as(Pointer(Void)), (@l_size*4).to_u64, CUDA::MemcpyKind::DeviceToDevice)
            end
          end
          result.mark_device_dirty!
          CUDA.free(ids_dev.as(Pointer(Void)))
          record_ids(ids)
          return result
        rescue
          # If CUDA operations fail, fall back to CPU then convert
          return embed_cpu(ids).to_cuda
        end
      end

      record_ids(ids)
      result
    end

    # Host-resident path: gather the requested rows out of the host table, then
    # upload only that [ids, l_size] slice. A decode step moves a few KB, which
    # is immaterial next to the step's own weight traffic, so this trades no
    # measurable speed for the whole table's worth of VRAM.
    private def embed_from_host(ids : Array(Int32)) : CudaMatrix
      validate_ids(ids)
      emb = @embeddings
      return embed_cpu(ids).to_cuda unless emb.is_a?(SimpleMatrix)

      # The gather below copies by pointer, so ids must be validated here (the
      # Array-indexed paths get this from Crystal's own bounds checks).
      vocab = emb.rows
      ids.each do |id|
        raise IndexError.new("token id #{id} outside vocab 0...#{vocab}") if id < 0 || id >= vocab
      end

      begin
        ensure_workspace_result(ids.size)
        result = @workspace_result.not_nil!
        dptr = result.device_ptr
        return embed_cpu(ids).to_cuda if dptr.nil? || dptr.null?

        count = ids.size * @l_size
        stage = @host_stage
        if stage.size < count
          stage = Array(Float32).new(count, 0.0_f32)
          @host_stage = stage
        end
        sp = stage.to_unsafe
        src = emb.data.to_unsafe
        ids.each_with_index do |id, row|
          (sp + row * @l_size).copy_from(src + id * @l_size, @l_size)
        end

        CUDA.memcpy(dptr.as(Pointer(Void)), sp.as(Pointer(Void)),
          count.to_u64 * 4_u64, CUDA::MemcpyKind::HostToDevice)
        result.mark_device_dirty!
        record_ids(ids)
        result
      rescue
        # Any CUDA-side failure degrades to the host gather plus a fresh upload
        # rather than taking down inference.
        embed_cpu(ids).to_cuda
      end
    end

    # CPU path - retrieve embeddings for multiple ids as a SimpleMatrix
    def embed_cpu(ids : Array(Int32)) : SimpleMatrix
      validate_ids(ids)
      result = SimpleMatrix.zeros(ids.size, @l_size)

      if re = @row_embedding
        ptr, type, _vocab, d = re
        bs, vs = GGUF::BLOCK_SIZE[type]
        row_bytes = ((d + vs - 1) // vs).to_i64 * bs
        ids.each_with_index do |id, row|
          unless CPUKernels.dequant_row(type.value.to_i32, ptr + id.to_i64 * row_bytes, result.data.to_unsafe + row * d, d)
            raise "embedding: no CPU dequant for #{type}"
          end
        end
        record_ids(ids)
        return result
      end

      # Q4_K embedding: dequant only the requested rows (mmap-backed, ~0.01ms/row)
      if q4k = @q4k_embedding
        ptr, _byte_size, _vocab, d = q4k
        ids.each_with_index do |id, row|
          dst = row * d
          HFLoader.dequant_q4k_row(ptr, id, d, result.data, dst)
        end
        record_ids(ids)
        return result
      end

      emb = @embeddings
      if emb.is_a?(SimpleMatrix)
        src = emb.data
        ids.each_with_index do |id, row|
          base = id * @l_size
          dst = row * @l_size
          @l_size.times { |col| result.data[dst + col] = src[base + col] }
        end
      else
        # CudaMatrix: the embedding values live in the host backing array.
        # Gather only the requested rows instead of converting the whole
        # [vocab, l_size] table (which was an O(vocab*l_size) copy per call).
        cuda = emb.as(CudaMatrix)
        cuda.sync_from_device!("embed_cpu") if cuda.device_dirty?
        src = cuda.raw_data
        ids.each_with_index do |id, row|
          base = id * @l_size
          dst = row * @l_size
          @l_size.times { |col| result.data[dst + col] = src[base + col] }
        end
      end

      record_ids(ids)
      result
    end

    # Set the neuron activations for this layer according to the embedding of the
    # provided token id. Returns the embedding vector as an Array for
    # compatibility with previous API versions.
    def embed(id : Int32) : Array(Float64)
      mat = if CUDA.fully_available? && @embeddings.is_a?(CudaMatrix)
              embed([id])
            else
              embed_cpu([id])
            end

      # Only sync if we absolutely need to return an Array(Float64)
      # For better performance, try to keep the caller working with matrices
      if mat.is_a?(CudaMatrix) && CUDA.fully_available?
        # Only sync when the caller actually needs the array
        mat.as(CudaMatrix).sync_from_device!("embedding_backprop")
      end

      # Set the activations for this layer
      mat_klass = CUDA.fully_available? ? CudaMatrix : SimpleMatrix
      @activations = mat_klass.new(1, @l_size)
      @l_size.times { |i| @activations.not_nil![0, i] = mat[0, i] }

      arr = Array(Float64).new(@l_size) { |i| mat[0, i].to_f64 }
      arr
    end

    # Accumulate gradient for the last embedded ids
    def accumulate_gradient(upstream : SimpleMatrix | CudaMatrix)
      raise ArgumentError.new("embedding gradient shape mismatch") unless upstream.rows == @current_ids.size && upstream.cols == @l_size
      grads = gradients # lazily allocates on first training use
      @current_ids.each_with_index do |id, row|
        @l_size.times { |i| grads[id, i] += upstream[row, i] }
      end
      if CUDA.fully_available? && grads.is_a?(CudaMatrix)
        grads.as(CudaMatrix).sync_to_device!("embedding_gradients")
      end
      @current_ids.clear
    end

    # Update embeddings using stored gradients and clear them
    def apply_gradients(lr : Float64)
      grads = @gradients
      return if grads.nil? # nothing was accumulated (e.g. inference) — nothing to apply

      if CUDA.fully_available? && @embeddings.is_a?(CudaMatrix) && grads.is_a?(CudaMatrix)
        e_ptr = @embeddings.as(CudaMatrix).device_ptr
        g_ptr = grads.as(CudaMatrix).device_ptr
        if e_ptr && g_ptr && !e_ptr.null? && !g_ptr.null?
          # Both matrices accept host-side writes (direct assignment, or the CPU
          # accumulation branch above), and axpy reads the DEVICE copies, so push
          # any pending host state down first. sync_to_device! no-ops when the
          # host copy is unchanged.
          @embeddings.as(CudaMatrix).sync_to_device!("embedding_apply")
          grads.as(CudaMatrix).sync_to_device!("embedding_grads_apply")
          handle = CUDA.create_handle
          total = @embeddings.rows * @embeddings.cols
          CUDA.axpy(handle, -lr, g_ptr, e_ptr, total)
          CUDA.destroy_handle(handle)
          zeros = Array(Float32).new(total, 0.0_f32)
          CUDA.memcpy(g_ptr.as(Pointer(Void)), zeros.to_unsafe.as(Pointer(Void)), total.to_u64 * 4_u64, CUDA::MemcpyKind::HostToDevice)
          # Don't sync embeddings from device - keep them on GPU for performance
          @embeddings.as(CudaMatrix).mark_device_dirty!
          # The gradients were zeroed on the DEVICE, so the device copy is the
          # authoritative one. Marking it clean instead would leave the stale
          # non-zero host values to be re-uploaded and applied a second time.
          grads.as(CudaMatrix).mark_device_dirty!
          return
        end
      end

      grads.rows.times do |r|
        grads.cols.times do |c|
          g = grads[r, c]
          next if g == 0.0
          @embeddings[r, c] -= lr * g
          grads[r, c] = 0.0
        end
      end
      if CUDA.fully_available? && @embeddings.is_a?(CudaMatrix)
        @embeddings.as(CudaMatrix).sync_to_device! unless @embeddings.as(CudaMatrix).device_dirty?
        grads.as(CudaMatrix).sync_to_device! unless grads.as(CudaMatrix).device_dirty?
      end
    end

    # Pre-allocate or reuse workspace result matrix based on batch size
    private def ensure_workspace_result(ids_size : Int32)
      return unless CUDA.fully_available?

      # Only reallocate if batch size changed
      if @last_ids_size != ids_size
        if ws = @workspace_result
          CudaMatrix.return_workspace(ws)
        end

        @workspace_result = CudaMatrix.get_workspace(ids_size, @l_size, "embed_ws")
        @workspace_result.not_nil!.zero!

        @last_ids_size = ids_size
      end
    end

    def finalize
      if ws = @workspace_result
        CudaMatrix.return_workspace(ws)
        @workspace_result = nil
      end
    end
  end
end
