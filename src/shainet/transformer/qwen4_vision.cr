module SHAInet
  class Qwen4Image
    getter width : Int32
    getter height : Int32
    getter embeddings : SimpleMatrix

    def initialize(@width, @height, @embeddings)
      raise ArgumentError.new("invalid image grid") unless width > 0 && height > 0 && width * height == embeddings.rows
    end
  end

  # KV cells and PLE history count every patch. Rotary positions instead advance by
  # max(height, width) per image. Keep the absolute spans even across prefill chunks.
  class Qwen4Images
    getter spans = {} of Int32 => Qwen4Image

    def self.same_prefix?(cached : Qwen4Images?, prompt : Qwen4Images?, length : Int32) : Bool
      return true unless cached || prompt
      old = cached.try(&.spans) || {} of Int32 => Qwen4Image
      current = prompt.try(&.spans) || {} of Int32 => Qwen4Image
      old == current.select { |at, _| at < length }
    end

    def each_span(start : Int32, count : Int32, &)
      stop = start + count
      offset = 0
      @spans.each do |at, image|
        break if at >= stop
        last = at + image.embeddings.rows
        if at > start
          yield start, at - start, start - offset, nil, 0
          start = at
        end
        if start < last
          edge = Math.min(last, stop)
          yield start, edge - start, at - offset, image, start - at
          start = edge
        end
        offset += image.embeddings.rows - Math.max(image.width, image.height)
      end
      yield start, stop - start, start - offset, nil, 0 if start < stop
    end

    def position(pos : Int32) : {Int32, Int32, Int32}
      each_span(pos, 1) do |_, _, base, image, patch|
        return {base, base + patch // image.width, base + patch % image.width} if image
        return {base, base, base}
      end
      raise "missing position"
    end

    def inject!(emb : SimpleMatrix, start : Int32)
      each_span(start, emb.rows) do |at, n, _, image, patch|
        next unless image
        raise "image projector width mismatch" unless image.embeddings.cols == emb.cols
        dst = emb.data.to_unsafe + (at - start) * emb.cols
        dst.copy_from(image.embeddings.data.to_unsafe + patch * emb.cols, n * emb.cols)
      end
    end
  end

  # Qwen4-35B-A3B's Qwen3-VL tower, without DeepStack. Stream one weight at a
  # time from the projector mmap so the text model can keep its expert cache.
  class Qwen4Vision
    PATCH      = 16
    TILE       = 2 * PATCH
    MAX_TOKENS = 1024
    D          = 1152
    HEADS      =   16
    HEAD       = D // HEADS
    FF         = 4304
    MERGED     = 4 * D
    OUT        = 2048
    GRID       =   48
    PIXELS     = 3 * PATCH * PATCH

    def self.encode(path : String, rgb : Bytes, width : Int32, height : Int32) : Qwen4Image
      unless width > 0 && height > 0 && width % TILE == 0 && height % TILE == 0 &&
             width.to_i64 * height <= MAX_TOKENS * TILE * TILE && rgb.size == width * height * 3
        raise ArgumentError.new("invalid Qwen4 RGB image size")
      end
      {% if flag?(:enable_cuda) %}
        raise "Qwen4 vision requires CUDA" unless CUDA.fully_available?
        gf = GGUF::File.open(path)
        begin
          new(gf, width // TILE, height // TILE).project(rgb)
        ensure
          gf.close
        end
      {% else %}
        raise "Qwen4 vision requires -Denable_cuda"
      {% end %}
    end

    {% if flag?(:enable_cuda) %}
      @n : Int32
      @buffers = [] of Pointer(Void)

      def initialize(@gf : GGUF::File, @width : Int32, @height : Int32)
        unless @gf.meta_string("clip.projector_type") == "qwen3vl_merger" &&
               @gf.meta_u32("clip.vision.projection_dim") == OUT &&
               @gf.meta_u32("clip.vision.patch_size") == PATCH &&
               @gf.meta_u32("clip.vision.block_count") == 27 &&
               @gf.meta_u32("clip.vision.attention.head_count") == HEADS &&
               @gf.meta_u32("clip.vision.embedding_length") == D &&
               @gf.tensors.none? { |name, _| name.includes?("deepstack") }
          raise "expected a Qwen4-35B-A3B vision projector"
        end
        @n = @width * @height * 4
      end

      private def buffer(count : Int32)
        ptr = Pointer(Void).null
        CUDA.malloc(pointerof(ptr), count.to_u64 * 4)
        @buffers << ptr
        ptr.as(Float32*)
      end

      private def tensor(name, *dims)
        info = @gf.tensors[name]? || raise "missing projector tensor #{name}"
        raise "invalid projector shape for #{name}" unless info.shape == dims.to_a
        info
      end

      private def upload(dst, src, bytes)
        status = CUDA.memcpy(dst.as(Void*), src.as(Void*), bytes.to_u64, CUDA::MemcpyKind::HostToDevice)
        raise "vision upload failed (CUDA #{status})" unless status.zero?
      end

      private def vector(dst, name, size)
        info = tensor(name, size)
        raise "expected F32 #{name}" unless info.type.f32?
        upload(dst, @gf.tensor_ptr(info).not_nil!, info.byte_size)
      end

      # Each patch is CHW; four contiguous rows form one merged token. Interpolate
      # the learned grid at the same coordinates, with the corners aligned.
      private def patches(rgb)
        pos = HFLoader.read_gguf_f32_tensor_pub(@gf, tensor("v.position_embd.weight", D, GRID * GRID))
        pixels = Array(Float32).new(@n * PIXELS, 0_f32)
        learned = Array(Float32).new(@n * D, 0_f32)
        @n.times do |r|
          x = (r // 4 % @width) * 2 + r % 2
          y = (r // 4 // @width) * 2 + r // 2 % 2
          PATCH.times do |dy|
            PATCH.times do |dx|
              index = ((y * PATCH + dy) * @width * TILE + x * PATCH + dx) * 3
              3.times do |c|
                pixels[r * PIXELS + (c * PATCH + dy) * PATCH + dx] = rgb[index + c] / 127.5_f32 - 1
              end
            end
          end
          u = x * (GRID - 1) / (2 * @width - 1)
          v = y * (GRID - 1) / (2 * @height - 1)
          { {v.floor.to_i, 1 - v + v.floor}, {v.ceil.to_i, v - v.floor} }.each do |py, wy|
            { {u.floor.to_i, 1 - u + u.floor}, {u.ceil.to_i, u - u.floor} }.each do |px, wx|
              weight = (wy * wx).to_f32
              base = (py * GRID + px) * D
              D.times { |i| learned[r * D + i] += pos[base + i] * weight }
            end
          end
        end
        {pixels, learned}
      end

      private def patch_embed(handle, rgb, x, tmp, w, bias)
        pixels, learned = patches(rgb)
        # A still image repeats its frame for the two temporal convolution slices.
        a, b = {"v.patch_embd.weight", "v.patch_embd.weight.1"}.map do |name|
          HFLoader.read_gguf_f32_tensor_pub(@gf, tensor(name, PATCH, PATCH, 3, D))
        end
        a.size.times { |i| a[i] += b[i] }
        upload(w, a.to_unsafe, a.size * 4)
        upload(tmp, pixels.to_unsafe, pixels.size * 4)
        check CUDA.gemm_tn(handle, w, tmp, x, D, @n, PIXELS, PIXELS, PIXELS, D)
        vector(bias, "v.patch_embd.bias", D)
        CUDA.add_bias_rows(x, bias, @n, D)
        upload(tmp, learned.to_unsafe, learned.size * 4)
        CUDA.add_inplace(x, tmp, learned.size)
      end

      private def check(status)
        raise "vision GEMM failed (cuBLAS #{status})" unless status.zero?
      end

      private def attention(handle, qkv, dst, scores)
        CUDA.qwen4_patch_rope(qkv, @width, @n, HEADS, HEAD)
        # One score matrix reused across heads; the encoder is bidirectional.
        HEADS.times do |h|
          q = qkv + h * HEAD
          check CUDA.gemm_tn(handle, q + D, q, scores, @n, @n, HEAD, 3 * D, 3 * D, @n)
          CUDA.qwen4_vision_softmax(scores, @n, (1.0 / Math.sqrt(HEAD)).to_f32)
          check CUDA.gemm(handle, q + 2 * D, scores, dst + h * HEAD, HEAD, @n, @n, 3 * D, @n, D)
        end
      end

      protected def project(rgb : Bytes) : Qwen4Image
        handle = CUDA.create_handle
        x = buffer(@n * D)
        tmp = buffer(@n * D)
        wide = buffer(@n * FF)
        scores = buffer(@n * @n)
        w = buffer(MERGED * MERGED)
        bias = buffer(MERGED)
        half = buffer(@n * FF // 2).as(UInt16*)
        scale = buffer(3)
        eps = @gf.meta_f32("clip.vision.attention.layer_norm_epsilon") || 1e-6_f32
        norm = ->(name : String) do
          vector(w, "#{name}.weight", D)
          vector(bias, "#{name}.bias", D)
          CUDA.qwen4_vision_norm(tmp, x, w, bias, @n, D, eps)
        end
        linear = ->(name : String, src : Float32*, dst : Float32*, rows : Int32, k : Int32, cols : Int32) do
          info = tensor("#{name}.weight", k, cols)
          if info.type.f16?
            upload(w, @gf.tensor_ptr(info).not_nil!, info.byte_size)
            CUDA.matrix_to_f16_scaled(src, half, scale, (scale + 2).as(UInt32*), rows, k) || raise "missing F16 kernels"
            check CUDA.gemm_tn_f16_device_alpha(handle, w.as(UInt16*), half, dst, scale, cols, rows, k, k, k, cols)
          else
            floats = HFLoader.read_gguf_f32_tensor_pub(@gf, info)
            upload(w, floats.to_unsafe, floats.size * 4)
            check CUDA.gemm_tn(handle, w, src, dst, cols, rows, k, k, k, cols)
          end
          vector(bias, "#{name}.bias", cols)
          CUDA.add_bias_rows(dst, bias, rows, cols)
        end

        patch_embed(handle, rgb, x, tmp, w, bias)
        27.times do |i|
          p = "v.blk.#{i}"
          norm.call("#{p}.ln1")
          linear.call("#{p}.attn_qkv", tmp, wide, @n, D, 3 * D)
          attention(handle, wide, tmp, scores)
          linear.call("#{p}.attn_out", tmp, wide, @n, D, D)
          CUDA.add_inplace(x, wide, @n * D)
          norm.call("#{p}.ln2")
          linear.call("#{p}.ffn_up", tmp, wide, @n, D, FF)
          CUDA.qwen4_vision_gelu(wide, @n * FF)
          linear.call("#{p}.ffn_down", wide, tmp, @n, FF, D)
          CUDA.add_inplace(x, tmp, @n * D)
        end
        norm.call("v.post_ln")
        rows = @n // 4
        linear.call("mm.0", tmp, wide, rows, MERGED, MERGED)
        CUDA.qwen4_vision_gelu(wide, rows * MERGED)
        linear.call("mm.2", wide, tmp, rows, MERGED, OUT)
        emb = SimpleMatrix.new(rows, OUT)
        status = CUDA.memcpy(emb.data.to_unsafe.as(Void*), tmp.as(Void*), (rows * OUT * 4).to_u64, CUDA::MemcpyKind::DeviceToHost)
        raise "vision readback failed (CUDA #{status})" unless status.zero?
        Qwen4Image.new(@width, @height, emb)
      ensure
        @buffers.each { |ptr| CUDA.free(ptr) }
        CUDA.destroy_handle(handle) if handle
      end
    {% end %}
  end
end
