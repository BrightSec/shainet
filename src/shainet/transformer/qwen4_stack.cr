require "./quantized_projection"
require "./dflash2"
require "../qwen4_qsa_decode"
require "../qwen4_ple_decode"

module SHAInet
  # The decoder trunk of Qwen4-35B-A3B (GGUF architecture `qwen4exp`), ported from llama.cpp's
  # src/models/qwen4exp.cpp.
  #
  # What sets it apart from the Qwen3.5 hybrid stack:
  #
  #   * Hyper-connections: the residual is `hc` (4) parallel copies of the hidden state instead of
  #     one, and every block reads a gated mean of them (`hc_mix`) and writes back to each stream
  #     with its own weight (`hc_combine`). There are no layer norms; the mixers carry the norm, and
  #     the last one is the output norm.
  #   * MoE FFN (256 experts, top 8, softmax gating) plus a shared expert with a sigmoid gate.
  #   * Gated DeltaNet with a SIGMOID output gate (Qwen3.5 uses SiLU).
  #   * PLE on one layer: an n-gram hash embedding gated into the streams, with a dilated causal conv.
  #   * QSA on the attention layers: an indexer picks the top 512 blocks of 4 keys, plus the current
  #     incomplete block. Attention stays dense until the 513th complete block.
  #
  # Input is the token embedding rows [T, d] plus the token ids (PLE hashes them); output is the head
  # mixer's [T, d], which goes straight to the LM head.
  class Qwen4Stack < MatrixLayer
    include QuantizedProjection

    # One hyper-connection mixer: grouped RMSNorm over each stream, a low-rank gate, a gated mean.
    class HC
      getter norm : Array(Float32)  # [hc * d], already 1 + w
      getter down : QuantizedWeight # [hc * d] -> lo (+ hc inject rows)
      getter up : QuantizedWeight   # lo -> [hc * d]
      getter lo : Int32
      getter? inject : Bool

      def initialize(@norm, @down, @up, @lo, @inject)
      end
    end

    # The PLE n-gram embedding and its gated injection (build_inp_ple / build_ple).
    class PLE
      getter key : QuantizedWeight   # emb [n_heads * head_dim] -> [hc * d]
      getter value : QuantizedWeight # emb -> [d]
      getter norm_key : Array(Float32)
      getter norm_query : Array(Float32)
      getter norm_conv : Array(Float32)
      getter conv : Array(Float32) # [hc * d, kernel], w[c * kernel + k]
      getter kernel : Int32
      getter dilation : Int32
      getter table : Pointer(UInt8)
      getter table_ram : PinnedWeights?
      getter table_type : GGUF::GGMLType
      getter table_row_bytes : Int64
      getter head_dim : Int32
      getter heads_per_ngram : Int32
      getter ngram : Int32
      getter eos : Int32
      getter multipliers : Array(UInt64)
      getter offsets : Array(UInt64)
      getter vocab_sizes : Array(UInt64)
      # The last (kernel - 1) * dilation rows of the conv input, oldest first.
      @hist : Array(Float32)
      @device_hist : CudaMatrix?
      @pending_rows = 0
      property saved_hist : Array(Float32)? = nil
      # During a verify pass: [history ; the pass's conv inputs], so commit can keep any prefix.
      @verify_padded : Array(Float32)?
      setter verify_padded : Array(Float32)?

      def initialize(@key, @value, @norm_key, @norm_query, @norm_conv, @conv, @kernel, @dilation,
                     @table, @table_type, @table_row_bytes, @head_dim, @heads_per_ngram, @ngram, @eos,
                     @multipliers, @offsets, @vocab_sizes, @width : Int32, @table_ram : PinnedWeights? = nil)
        if pin = @table_ram
          @table = pin.ptr
        end
        @hist = Array(Float32).new((@kernel - 1) * @dilation * @width, 0.0_f32)
      end

      def n_heads : Int32
        (@ngram - 1) * @heads_per_ngram
      end

      # The short CUDA path owns [history; pending rows] until a snapshot,
      # host fallback or long prefill requests the host mirror.
      def device_history : Pointer(Float32)
        buf = @device_hist ||= CudaMatrix.new((@kernel - 1) * @dilation + GGUFMatrix::MULTIROW_MAX_ROWS, @width)
        unless buf.device_dirty?
          buf.raw_data.to_unsafe.copy_from(@hist.to_unsafe, @hist.size)
          buf.mark_host_modified!
          buf.sync_to_device!("ple_history")
        end
        buf.device_ptr.not_nil!
      end

      def staged!(rows : Int32)
        @device_hist.not_nil!.mark_device_dirty!
        @pending_rows = rows
        @verify_padded = nil
      end

      def commit!(keep : Int32)
        if @pending_rows > 0
          raise ArgumentError.new("invalid PLE commit") unless keep.in?(1..@pending_rows)
          CUDA.qwen4_ple_commit(device_history, keep, (@kernel - 1) * @dilation, @width)
          @pending_rows = 0
        elsif pad = @verify_padded
          raise ArgumentError.new("invalid PLE commit") unless keep > 0 && keep <= (pad.size - @hist.size) // @width
          @hist.to_unsafe.copy_from(pad.to_unsafe + keep * @width, @hist.size)
          @verify_padded = nil
        end
      end

      private def sync_history
        buf = @device_hist
        return unless buf && buf.device_dirty?
        buf.sync_from_device!("ple_history")
        raise "Qwen4 PLE history readback failed" if buf.device_dirty?
        @hist.to_unsafe.copy_from(buf.raw_data.to_unsafe, @hist.size)
        if @pending_rows > 0
          @verify_padded = buf.raw_data.first(@hist.size + @pending_rows * @width)
          @pending_rows = 0
        end
      end

      def hist : Array(Float32)
        sync_history
        @hist
      end

      def verify_padded : Array(Float32)?
        sync_history
        @verify_padded
      end

      private def discard_pending
        @device_hist.try(&.mark_device_clean!)
        @pending_rows = 0
        @verify_padded = nil
      end

      def hist=(history : Array(Float32))
        raise ArgumentError.new("invalid PLE history length") unless history.size == @hist.size
        discard_pending
        @hist = history
      end

      def reset!
        discard_pending
        @hist.fill(0.0_f32)
      end
    end

    # The QSA indexer of one attention layer (build_qsa_sel). Keys are pooled over blocks of `kpool`
    # tokens; a token attends to the cells of the `blocks` best-scoring visible blocks plus its own
    # incomplete block. Until a token sees more than `blocks` complete blocks that is every earlier
    # cell, so the layer only goes sparse past blocks * kpool + kpool - 1 tokens.
    class QSA
      getter q_proj : QuantizedWeight # [d, heads * dim]
      getter k_proj : QuantizedWeight # [d, dim]
      getter q_norm : Array(Float32)
      getter k_norm : Array(Float32)
      getter heads : Int32
      getter dim : Int32
      getter kpool : Int32
      getter blocks : Int32
      getter rot : Int32
      getter theta : Float64
      getter eps : Float32
      property images : Qwen4Images?
      # Raw keys are needed for rewind. Keep a bounded suffix on the device
      # rather than synchronizing every attention layer on every verify step.
      TAIL_ROWS = 256
      @raw = [] of Float32
      @tail : CudaMatrix?
      @tail_rows = 0
      getter n_pooled = 0
      @pooled : CudaMatrix? = nil
      @host_pooled : Array(Float32)?
      @scores : CudaMatrix? = nil
      @qdev : CudaMatrix? = nil
      # select_rows workspaces, shared by every layer (one runs at a time).
      @@qrows : CudaMatrix? = nil
      @@rscores : CudaMatrix? = nil
      @@selection : CudaMatrix? = nil
      # Queries advance one token at a time, pooled keys one block at a time.
      @@angles = {} of Int32 => CudaMatrix
      @@angles_key = {} of Int32 => {Int32, Int32, Int32, Float64}

      def initialize(@q_proj, @k_proj, @q_norm, @k_norm, @heads, @dim, @kpool, @blocks, @rot, @theta, @eps)
        @host_pooled = [] of Float32 if @k_proj.is_a?(GGUFHostMatrix)
      end

      def positions : Int32
        @raw.size // @dim + @tail_rows
      end

      def raw : Array(Float32)
        if @tail_rows > 0
          tail = @tail.not_nil!
          count = @tail_rows * @dim
          CUDA.memcpy(tail.raw_data.to_unsafe.as(Pointer(Void)), tail.device_ptr.not_nil!.as(Pointer(Void)),
            count.to_u64 * 4, CUDA::MemcpyKind::DeviceToHost) == 0 || raise "QSA: key readback failed"
          @raw.concat(Slice.new(tail.raw_data.to_unsafe, count))
          @tail_rows = 0
        end
        @raw
      end

      # Whether the token at position p attends to a selection rather than to every earlier cell.
      def sparse?(p : Int32) : Bool
        QSA.sparse_at?(p, @kpool, @blocks)
      end

      # A token at p sees (p + 1) // kpool complete blocks; past `blocks` of them it selects.
      def self.sparse_at?(p : Int32, kpool : Int32, blocks : Int32) : Bool
        (p + 1) // kpool > blocks
      end

      def truncate!(n : Int32)
        @tail_rows = (n - @raw.size // @dim).clamp(0, @tail_rows)
        @raw.truncate(0, n * @dim) if n * @dim < @raw.size
        @n_pooled = Math.min(@n_pooled, n // @kpool)
        @host_pooled.try(&.truncate(0, @n_pooled * @dim))
      end

      def clear!
        @raw.clear
        @host_pooled.try(&.clear)
        @tail_rows = 0
        @n_pooled = 0
      end

      # The pooled keys in host memory, for a snapshot.
      def pooled_host : Array(Float32)
        if host = @host_pooled
          return host.dup
        end
        n = @n_pooled * @dim
        out_keys = Array(Float32).new(n, 0.0_f32)
        if (b = @pooled) && n > 0
          CUDA.memcpy(out_keys.to_unsafe.as(Pointer(Void)), b.device_ptr.not_nil!.as(Pointer(Void)), n.to_u64 * 4,
            CUDA::MemcpyKind::DeviceToHost)
        end
        out_keys
      end

      def restore!(raw : Array(Float32), n_pooled : Int32, pooled : Array(Float32))
        @raw = raw.dup
        @tail_rows = 0
        if @host_pooled
          @host_pooled = pooled.dup
          @n_pooled = n_pooled
          return
        end
        @n_pooled = 0
        return if n_pooled == 0
        b = pooled_buf(n_pooled)
        (b.raw_data.to_unsafe).copy_from(pooled.to_unsafe, n_pooled * @dim)
        CUDA.memcpy(b.device_ptr.not_nil!.as(Pointer(Void)), pooled.to_unsafe.as(Pointer(Void)),
          n_pooled.to_u64 * @dim * 4, CUDA::MemcpyKind::HostToDevice)
        @n_pooled = n_pooled
      end

      # Append the raw keys [T, dim] of the next positions and pool every block they complete: mean,
      # RMSNorm, then RoPE at the block's first position (the reference pools before norm and rotation).
      def append!(k_raw : SimpleMatrix)
        append!(k_raw.data)
      end

      def append!(keys : Array(Float32))
        raw.concat(keys)
        done = positions // @kpool
        return if done <= @n_pooled
        host = @host_pooled
        pooled = pooled_buf(done) unless host
        row = Array(Float32).new(@dim, 0.0_f32)
        (@n_pooled...done).each do |j|
          row.fill(0.0_f32)
          @kpool.times do |m|
            base = (j * @kpool + m) * @dim
            @dim.times { |i| row[i] += @raw[base + i] }
          end
          @dim.times { |i| row[i] /= @kpool }
          norm_rope!(row, 0, @k_norm, j * @kpool)
          if host
            host.concat(row)
          else
            (pooled.not_nil!.raw_data.to_unsafe + j * @dim).copy_from(row.to_unsafe, @dim)
          end
        end
        if pooled
          bytes = (done - @n_pooled).to_u64 * @dim * 4
          CUDA.memcpy((pooled.device_ptr.not_nil! + @n_pooled * @dim).as(Pointer(Void)),
            (pooled.raw_data.to_unsafe + @n_pooled * @dim).as(Pointer(Void)), bytes, CUDA::MemcpyKind::HostToDevice)
        end
        @n_pooled = done
      end

      def append_device!(keys : CudaMatrix, gamma : Pointer(Float32)) : Bool
        return false unless keys.rows.in?(1..GGUFMatrix::MULTIROW_MAX_ROWS) && keys.cols == @dim &&
                            @dim.in?(1..256) && @rot.in?(0..@dim) && @rot.even? && @kpool == 4 &&
                            !@images && CUDA.qwen4_qsa_pool_available?
        tail = @tail ||= CudaMatrix.new(TAIL_ROWS, @dim)
        buf = tail.device_ptr.not_nil!
        raw if @tail_rows + keys.rows > TAIL_ROWS
        # Keep the boundary between host and device aligned to a complete pool.
        if @tail_rows.zero? && (partial = positions % @kpool) > 0
          base = @raw.size - partial * @dim
          CUDA.memcpy(buf.as(Pointer(Void)), (@raw.to_unsafe + base).as(Pointer(Void)), partial.to_u64 * @dim * 4,
            CUDA::MemcpyKind::HostToDevice) == 0 || raise "QSA: incomplete block upload failed"
          @raw.truncate(0, base)
          @tail_rows = partial
        end
        CUDA.memcpy_async((buf + @tail_rows * @dim).as(Pointer(Void)), keys.device_ptr.not_nil!.as(Pointer(Void)),
          keys.rows.to_u64 * @dim * 4, CUDA::MemcpyKind::DeviceToDevice, Pointer(Void).null) || raise "QSA: key append failed"
        @tail_rows += keys.rows
        done = positions // @kpool
        if done > @n_pooled
          dst = pooled_buf(done).device_ptr.not_nil! + @n_pooled * @dim
          start = @n_pooled * @kpool
          groups = done - @n_pooled
          src = buf + (start * @dim - @raw.size)
          CUDA.qwen4_qsa_pool(src, dst, gamma, decode_angles(start, groups, @kpool), groups,
            @kpool, @dim, @rot, @eps) || raise "QSA: key pooling failed"
          @n_pooled = done
        end
        true
      end

      # RMSNorm with `gamma`, then NeoX RoPE over the first `rot` dims, of v[off, dim] in place.
      def norm_rope!(v : Array(Float32), off : Int32, gamma : Array(Float32), pos : Int32)
        ss = 0.0_f64
        @dim.times { |i| ss += v[off + i].to_f64 * v[off + i] }
        inv = 1.0 / Math.sqrt(ss / @dim + @eps)
        @dim.times { |i| v[off + i] = (v[off + i] * inv * gamma[i]).to_f32 }
        half = @rot // 2
        coords = @images.try(&.position(pos))
        half.times do |i|
          ang = (coords ? coords[i % 3] : pos) * (@theta ** (-2.0 * i / @rot))
          c = Math.cos(ang)
          s = Math.sin(ang)
          x0 = v[off + i].to_f64
          x1 = v[off + i + half].to_f64
          v[off + i] = (x0 * c - x1 * s).to_f32
          v[off + i + half] = (x1 * c + x0 * s).to_f32
        end
      end

      # The cells the token at `p` attends to, given its indexer query row q [heads * dim] (normed and
      # rotated here, in place).
      def select(q : Array(Float32), p : Int32) : Array(Int32)
        @heads.times { |h| norm_rope!(q, h * @dim, @q_norm, p) }
        nv = Math.min((p + 1) // @kpool, @n_pooled)
        scores = if host = @host_pooled
                   scale = (1.0 / Math.sqrt(@dim)).to_f32
                   Array.new(nv) do |j|
                     total = 0_f32
                     @heads.times do |h|
                       dot = 0_f32
                       @dim.times { |i| dot += q[h * @dim + i] * host[j * @dim + i] }
                       total += dot if dot > 0
                     end
                     total * scale
                   end
                 else
                   device_scores(q, nv)
                 end
        picked = Qwen4Stack.top_indices(scores, @blocks)
        cells = Array(Int32).new(picked.size * @kpool + @kpool)
        picked.each { |j| @kpool.times { |m| cells << j * @kpool + m } }
        ((p + 1) % @kpool).times { |k| cells << p - k }
        cells
      end

      private def device_scores(q : Array(Float32), nv : Int32)
        qd = (@qdev ||= CudaMatrix.new(1, @heads * @dim))
        qd.raw_data.to_unsafe.copy_from(q.to_unsafe, @heads * @dim)
        qd.mark_host_modified!
        qd.sync_to_device!("qsa_q")
        sc = @scores
        unless sc && sc.cols >= nv
          sc.try(&.free!)
          sc = @scores = CudaMatrix.new(1, Math.max(nv, 1024) * 2)
        end
        CUDA.qwen4_qsa_scores(@pooled.not_nil!.device_ptr.not_nil!, qd.device_ptr.not_nil!, sc.device_ptr.not_nil!,
          nv, @heads, @dim, (1.0 / Math.sqrt(@dim)).to_f32) || raise "qwen4_qsa_scores failed"
        scores = Array(Float32).new(nv, 0.0_f32)
        CUDA.memcpy(scores.to_unsafe.as(Pointer(Void)), sc.device_ptr.not_nil!.as(Pointer(Void)), nv.to_u64 * 4,
          CUDA::MemcpyKind::DeviceToHost)
        scores
      end

      # All indexers in a pass normally share these angles. Computing them on the host once
      # keeps the exact libm convention without reading queries or scores back from the GPU.
      private def decode_angles(start : Int32, rows : Int32, stride : Int32 = 1) : Pointer(Float64)
        return Pointer(Float64).null if @rot == 0
        key = {start, rows, @rot, @theta}
        buf = @@angles[stride]?
        if buf && @@angles_key[stride]? == key
          return buf.device_ptr.not_nil!.as(Pointer(Float64))
        end
        unless buf && buf.cols >= rows * @rot * 2
          buf.try(&.free!)
          buf = @@angles[stride] = CudaMatrix.new(1, Math.max(rows, GGUFMatrix::MULTIROW_MAX_ROWS) * @rot * 2)
        end
        host = buf.raw_data.to_unsafe.as(Pointer(Float64))
        half = @rot // 2
        half.times do |i|
          freq = @theta ** (-2.0 * i / @rot)
          rows.times do |r|
            angle = (start + r * stride) * freq
            host[r * @rot + i] = Math.cos(angle)
            host[r * @rot + i + half] = Math.sin(angle)
          end
        end
        CUDA.memcpy(buf.device_ptr.not_nil!.as(Pointer(Void)), host.as(Pointer(Void)), rows.to_u64 * @rot * 8,
          CUDA::MemcpyKind::HostToDevice) == 0 || raise "QSA: angle upload failed"
        @@angles_key[stride] = key
        buf.device_ptr.not_nil!.as(Pointer(Float64))
      end

      # Consume the sparse suffix of q in place. The returned row lists live in shared
      # scratch until the next selection. A capability miss leaves q intact for `select`.
      def select_device(q : CudaMatrix, r0 : Int32, start : Int32, gamma : Pointer(Float32)) : CUDA::QSASelection?
        # Multimodal stacks need per-axis rotary positions, not text angles.
        {% if @type.has_method?(:images) %}
          return if images
        {% end %}
        rows = q.rows - r0
        first = start + r0
        return unless r0 >= 0 && rows.in?(1..CUDA.qwen4_qsa_max_rows) && q.cols == @heads * @dim
        return unless @dim.in?(1..256) && @rot.in?(0..@dim) && @rot.even? && @blocks > 0 && sparse?(first)
        stride = (first + rows) // @kpool
        return unless stride <= @n_pooled
        # Keep score scratch bounded even when a full prefill slice follows a long history.
        tile = Math.min(rows, Math.max(1, (4 * 1024 * 1024) // stride))
        sc = @@rscores
        unless sc && sc.cols >= tile * stride
          sc.try(&.free!)
          sc = @@rscores = CudaMatrix.new(1, Math.max(2048, tile * stride * 2))
        end
        ld = @blocks * @kpool + @kpool - 1
        buf = @@selection
        unless buf && buf.cols >= rows * (ld + 1)
          buf.try(&.free!)
          buf = @@selection = CudaMatrix.new(1, Math.max(rows, GGUFMatrix::MULTIROW_MAX_ROWS) * (ld + 1))
        end
        counts = buf.device_ptr.not_nil!.as(Pointer(Int32))
        sel = CUDA::QSASelection.new(counts + rows, counts, ld)
        src = q.device_ptr.not_nil! + r0 * q.cols
        CUDA.qwen4_qsa_norm(src, gamma, decode_angles(first, rows), rows, @heads, @dim, @rot, @eps) ||
          raise "qwen4_qsa_norm failed"
        q.mark_device_dirty!
        off = 0
        while off < rows
          n = Math.min(rows - off, tile)
          CUDA.qwen4_qsa_scores_rows(@pooled.not_nil!.device_ptr.not_nil!, src + off * q.cols, sc.device_ptr.not_nil!,
            stride, @heads, @dim, (1.0 / Math.sqrt(@dim)).to_f32, n, stride) || raise "qwen4_qsa_scores_rows failed"
          CUDA.qwen4_qsa_select(sc.device_ptr.not_nil!, sel.row(off), stride, n, first + off, @kpool, @blocks) ||
            raise "qwen4_qsa_select failed"
          off += n
        end
        sel
      end

      # `select` for rows [r0, r1) of the indexer queries q_all [T, heads * dim], row r at position
      # start + r: one scores launch and one readback for all of them.
      def select_rows(q_all : SimpleMatrix, r0 : Int32, r1 : Int32, start : Int32) : Array(Array(Int32))
        n = r1 - r0
        w = @heads * @dim
        nv_max = Math.min((start + r1) // @kpool, @n_pooled)
        qd = @@qrows
        unless qd && qd.rows >= n && qd.cols == w
          qd.try(&.free!)
          qd = @@qrows = CudaMatrix.new(Math.max(n, 1), w)
        end
        host = qd.raw_data
        q = Array(Float32).new(w, 0.0_f32)
        n.times do |i|
          q.to_unsafe.copy_from(q_all.data.to_unsafe + (r0 + i) * w, w)
          @heads.times { |h| norm_rope!(q, h * @dim, @q_norm, start + r0 + i) }
          (host.to_unsafe + i * w).copy_from(q.to_unsafe, w)
        end
        CUDA.memcpy(qd.device_ptr.not_nil!.as(Pointer(Void)), host.to_unsafe.as(Pointer(Void)), (n.to_i64 * w * 4).to_u64,
          CUDA::MemcpyKind::HostToDevice)
        need = n.to_i64 * nv_max
        sc = @@rscores
        unless sc && sc.cols >= need
          sc.try(&.free!)
          sc = @@rscores = CudaMatrix.new(1, Math.max(need, 2048_i64).to_i32)
        end
        CUDA.qwen4_qsa_scores_rows(@pooled.not_nil!.device_ptr.not_nil!, qd.device_ptr.not_nil!, sc.device_ptr.not_nil!,
          nv_max, @heads, @dim, (1.0 / Math.sqrt(@dim)).to_f32, n, nv_max) || raise "qwen4_qsa_scores_rows failed"
        all = Array(Float32).new(need, 0.0_f32)
        CUDA.memcpy(all.to_unsafe.as(Pointer(Void)), sc.device_ptr.not_nil!.as(Pointer(Void)), need.to_u64 * 4,
          CUDA::MemcpyKind::DeviceToHost)
        Array(Array(Int32)).new(n) do |i|
          p = start + r0 + i
          nv = Math.min((p + 1) // @kpool, @n_pooled)
          scores = Array(Float32).new(nv) { |j| all[i.to_i64 * nv_max + j] }
          picked = Qwen4Stack.top_indices(scores, @blocks)
          cells = Array(Int32).new(picked.size * @kpool + @kpool)
          picked.each { |j| @kpool.times { |m| cells << j * @kpool + m } }
          ((p + 1) % @kpool).times { |k| cells << p - k }
          cells
        end
      end

      private def pooled_buf(n : Int32) : CudaMatrix
        b = @pooled
        return b if b && b.rows >= n
        grown = CudaMatrix.new(Math.max(n * 2, 1024), @dim)
        if b
          CUDA.memcpy(grown.device_ptr.not_nil!.as(Pointer(Void)), b.device_ptr.not_nil!.as(Pointer(Void)),
            @n_pooled.to_u64 * @dim * 4, CUDA::MemcpyKind::DeviceToDevice)
          (grown.raw_data.to_unsafe).copy_from(b.raw_data.to_unsafe, @n_pooled * @dim)
          b.free!
        end
        @pooled = grown
      end
    end

    # Indices of the k largest values (ties to the lower index), unordered. Quickselect on the value,
    # then one pass: everything above the k-th value, and enough of the ties at it.
    def self.top_indices(v : Array(Float32), k : Int32) : Array(Int32)
      n = v.size
      return Array(Int32).new(n) { |i| i } if n <= k
      buf = v.dup
      lo = 0
      hi = n - 1
      target = n - k # buf[target] is the k-th largest once partitioned ascending
      while lo < hi
        pivot = buf[(lo + hi) // 2]
        i = lo
        j = hi
        while i <= j
          while buf[i] < pivot
            i += 1
          end
          while buf[j] > pivot
            j -= 1
          end
          if i <= j
            buf.swap(i, j)
            i += 1
            j -= 1
          end
        end
        if target <= j
          hi = j
        elsif target >= i
          lo = i
        else
          break
        end
      end
      kth = buf[target]
      above = v.count { |x| x > kth }
      ties = k - above
      out_idx = Array(Int32).new(k)
      v.each_with_index do |x, i|
        if x > kth
          out_idx << i
        elsif x == kth && ties > 0
          out_idx << i
          ties -= 1
        end
      end
      out_idx
    end

    class Layer
      getter attn_hc : HC
      getter ffn_hc : HC
      getter mixer : GatedDeltaNetBlock | LlamaBlock
      getter moe : MoEFF
      getter shared : SwiGLUFF
      getter shared_gate : Array(Float32) # [d]
      property ple : PLE?
      property qsa : QSA?

      def initialize(@attn_hc, @ffn_hc, @mixer, @moe, @shared, @shared_gate)
      end
    end

    getter d : Int32
    getter hc : Int32
    getter eps : Float32
    getter layers : Array(Layer)
    getter head : HC
    # Every token the stack has seen in this sequence, for the PLE n-gram window.
    getter history : Array(Int32) = [] of Int32
    getter dflash : DFlash2?
    @saved_dflash : DFlash2::Snapshot?
    @saved_history : Int32? = nil
    # Position a pending verify pass started at (see commit_verify!).
    @verify_start : Int32? = nil
    # Count actual router inputs, including rejected drafts. Their weights
    # must also be present during verification. Cache policy outlives KV resets.
    @balance_rows : Int32 = ENV.fetch("SHAINET_QWEN4_EXPERT_BALANCE", "1") == "0" ? 0 : 64

    # Keep the wide residual of the last pass in `last_wide` ([T, hc * d], host): the MTP head reads it.
    property? keep_wide : Bool = false
    getter last_wide : SimpleMatrix? = nil

    # The MTP (NextN) block, when loaded: one attention layer read through eh_proj, then its own head
    # mixer (llama.cpp qwen4exp graph_mtp).
    property mtp_layer : Layer? = nil
    property mtp_head : HC? = nil
    property mtp_eh : QuantizedWeight? = nil
    property mtp_enorm : Array(Float32)? = nil
    property mtp_hnorm : Array(Float32)? = nil

    def initialize(@d : Int32, @hc : Int32, @eps : Float32, @layers : Array(Layer), @head : HC, @dflash : DFlash2? = nil)
      super(@d, SHAInet.none)
    end

    # Debug hook: called with (llama.cpp tensor name, values) at the points llama.cpp's eval callback
    # names, so a run can be compared tensor by tensor against llama-eval-callback dumps.
    class_property tap : Proc(String, Array(Float32), Nil)? = nil

    private def tap(name : String, values : Array(Float32))
      Qwen4Stack.tap.try &.call(name, values)
    end

    def gdn_blocks : Array(GatedDeltaNetBlock)
      @layers.compact_map { |l| l.mixer.as?(GatedDeltaNetBlock) }
    end

    def attention_blocks : Array(LlamaBlock)
      @layers.compact_map { |l| l.mixer.as?(LlamaBlock) }
    end

    getter images : Qwen4Images?

    def images=(images : Qwen4Images?)
      @images = images
      layers = @layers
      if mtp = @mtp_layer
        layers = layers + [mtp]
      end
      layers.each do |layer|
        layer.mixer.as?(LlamaBlock).try(&.images=(images))
        layer.qsa.try(&.images=(images))
      end
    end

    def clear_cache!
      self.images = nil if @images
      @history.clear
      @saved_history = nil
      @verify_start = nil
      @dflash.try(&.clear!)
      @saved_dflash = nil
      @layers.each do |l|
        case m = l.mixer
        when GatedDeltaNetBlock then m.clear_cache!
        when LlamaBlock         then m.clear_cache!
        end
        l.qsa.try(&.clear!)
        if p = l.ple
          p.reset!
          p.saved_hist = nil
        end
      end
    end

    # Positions the stack has consumed.
    def cached_length : Int32
      @history.size
    end

    # Save / restore the non-KV state (GDN recurrences, PLE conv history and token window). The
    # attention KV caches are truncated by the Network like any other LlamaBlock.
    def save_state!
      gdn_blocks.each(&.save_state!)
      @saved_history = @history.size
      @saved_dflash = @dflash.try(&.snapshot)
      @layers.each { |l| l.ple.try { |p| p.saved_hist = p.hist.dup } }
    end

    def restore_saved_state! : Bool
      n = @saved_history
      return false unless n && n <= @history.size
      if flash = @dflash
        snap = @saved_dflash
        return false unless snap && snap.length == n
        flash.restore!(snap)
      end
      gdn_blocks.each(&.restore_saved_state!)
      @history = @history[0, n]
      @layers.each(&.qsa.try(&.truncate!(n)))
      @layers.each { |l| l.ple.try { |p| (h = p.saved_hist) && (p.hist = h.dup) } }
      true
    end

    def drop_saved_state!
      gdn_blocks.each(&.drop_saved_state!)
      @saved_history = nil
      @saved_dflash = nil
      @layers.each(&.ple.try(&.saved_hist=(nil)))
    end

    # The stack's sequence state outside the attention KV caches (which Network#snapshot_cache copies
    # itself), in host memory.
    class Snapshot
      getter gdn : Array(GatedDeltaNetBlock::StateSnapshot)
      getter ple : Array(Array(Float32)?)
      getter qsa : Array({Array(Float32), Int32, Array(Float32)}?)
      getter history : Array(Int32)
      getter images : Qwen4Images?
      getter dflash : DFlash2::Snapshot?

      def initialize(@gdn, @ple, @qsa, @history, @images = nil, @dflash = nil)
      end

      def bytes : Int64
        gdn.sum(&.bytes) + ple.sum { |p| (p.try(&.size) || 0).to_i64 * 4 } +
          qsa.sum { |q| q ? (q[0].size + q[2].size).to_i64 * 4 : 0_i64 } + history.size.to_i64 * 4 +
          (dflash.try(&.bytes) || 0_i64)
      end
    end

    def snapshot : Snapshot
      Snapshot.new(gdn_blocks.map(&.snapshot_state), @layers.map(&.ple.try(&.hist.dup)),
        @layers.map { |l| l.qsa.try { |q| {q.raw.dup, q.n_pooled, q.pooled_host} } }, @history.dup, @images, @dflash.try(&.snapshot))
    end

    def restore!(snap : Snapshot) : Nil
      @dflash.try(&.restore!(snap.dflash.not_nil!))
      @saved_dflash = nil
      @verify_start = nil
      self.images = snap.images
      gdn_blocks.each_with_index { |g, i| g.restore_state!(snap.gdn[i]) }
      @layers.each_with_index do |l, i|
        if (p = l.ple) && (h = snap.ple[i])
          p.hist = h.dup
        end
        if (q = l.qsa) && (s = snap.qsa[i])
          q.restore!(s[0], s[1], s[2])
        end
      end
      @history = snap.history.dup
      @saved_history = nil
    end

    # Keep the first `keep` rows of the pending verify pass (GatedDeltaNetBlock.verify): the token
    # window, the PLE conv history, the QSA keys and the GDN states advance by `keep`; the attention
    # KV caches are truncated by the Network.
    def commit_verify!(keep : Int32) : Nil
      start = @verify_start
      return unless start
      rows_verified = @history.size - start
      @dflash.try(&.commit(start, rows_verified, keep))
      @verify_start = nil
      @history.truncate(0, start + keep)
      @layers.each do |l|
        l.ple.try(&.commit!(keep))
        l.qsa.try(&.truncate!(start + keep))
      end
      gdn_blocks.each(&.commit_verify!(keep))
      if @dflash && @balance_rows > 0
        @balance_rows -= rows_verified
        if @balance_rows <= 0
          moved = GGUFExpertCache.balance!(@layers.compact_map(&.moe.route_cache))
          Log.debug { "qwen4: reassigned #{moved} expert cache slots" }
        end
      end
    end

    def mtp? : Bool
      !@mtp_layer.nil?
    end

    def mtp_block : LlamaBlock
      @mtp_layer.not_nil!.mixer.as(LlamaBlock)
    end

    def mtp_truncate!(positions : Int32)
      mtp_block.truncate_cache!(positions)
      @mtp_layer.not_nil!.qsa.try(&.truncate!(positions))
    end

    def mtp_clear!
      mtp_block.clear_cache!
      @mtp_layer.not_nil!.qsa.try(&.clear!)
    end

    # One MTP step over T rows: `emb` the embeddings of the tokens, `h` the wide residual [T, hc * d]
    # that predicted them. Returns {head-mixed rows [T, d] for the LM head, the block's wide residual
    # [T, hc * d], which is the h of a chained next step}. Appends to the block's KV cache.
    def mtp_forward(emb : SimpleMatrix, h : SimpleMatrix) : {SimpleMatrix, SimpleMatrix}
      wide = mtp_wide(emb, h)
      next_h = to_host(wide)
      mixed, _ = hc_mix_device(@mtp_head.not_nil!, wide, emb.rows)
      {to_host(mixed), next_h}
    end

    # The MTP block over a catch-up slice, whose outputs nobody reads: only the KV cache advances.
    def mtp_advance(emb : SimpleMatrix, h : SimpleMatrix) : Nil
      mtp_wide(emb, h)
    end

    # The MTP block's wide residual [T, hc * d] on the device.
    private def mtp_wide(emb : SimpleMatrix, h : SimpleMatrix) : CudaMatrix
      l = @mtp_layer.not_nil!
      t = emb.rows
      w = @hc * @d
      cd = dbuf(:mtp_cat, t * @hc, 2 * @d)
      unless mtp_input_device(emb, h, cd)
        upload(cd, mtp_input_host(emb, h).to_unsafe)
      end
      # [T * hc, d] is [T, hc * d] in memory.
      res = dbuf(:mtp_res, t * @hc, @d)
      @mtp_eh.not_nil!.gemv_into(cd, res)
      wide = dbuf(:mtp_wide, t, w)
      CUDA.memcpy(wide.device_ptr.not_nil!.as(Pointer(Void)), res.device_ptr.not_nil!.as(Pointer(Void)),
        (t * w).to_u64 * 4, CUDA::MemcpyKind::DeviceToDevice)
      wide.mark_device_dirty!

      mixed, wts = hc_mix_device(l.attn_hc, wide, t)
      blk = mixer_device(l, mixed)
      combine_device(wide, blk, wts, t)
      mixed, wts = hc_mix_device(l.ffn_hc, wide, t)
      blk = moe_device(l, mixed)
      combine_device(wide, blk, wts, t)
      wide
    end

    # [enorm(e) | hnorm(h)_s] per token and stream, normed and concatenated on the device. False
    # when the concat kernel is missing.
    private def mtp_input_device(emb : SimpleMatrix, h : SimpleMatrix, cd : CudaMatrix) : Bool
      t = emb.rows
      ed = dbuf(:mtp_emb, t, @d)
      upload(ed, emb.data.to_unsafe)
      hd = dbuf(:mtp_h, t, @hc * @d)
      upload(hd, h.data.to_unsafe)
      ep = ed.device_ptr.not_nil!
      hp = hd.device_ptr.not_nil!
      ok = CUDA.qwen4_hc_norm(ep, dconst(@mtp_enorm.not_nil!), ep, t, @d, 1, @eps) &&
           CUDA.qwen4_hc_norm(hp, dconst(@mtp_hnorm.not_nil!), hp, t * @hc, @d, @hc, @eps) &&
           CUDA.qwen4_mtp_concat(ep, hp, cd.device_ptr.not_nil!, t, @hc, @d)
      cd.mark_device_dirty!
      ok
    end

    private def mtp_input_host(emb : SimpleMatrix, h : SimpleMatrix) : Array(Float32)
      t = emb.rows
      w = @hc * @d
      hn = stream_norm(h.data, t, @mtp_hnorm.not_nil!)
      en = SimpleMatrix.new(t, @d)
      g = @mtp_enorm.not_nil!
      t.times do |r|
        ss = 0.0_f64
        @d.times { |i| v = emb.data[r * @d + i]; ss += v.to_f64 * v }
        inv = (1.0 / Math.sqrt(ss / @d + @eps)).to_f32
        @d.times { |i| en.data[r * @d + i] = emb.data[r * @d + i] * inv * g[i] }
      end
      # Per stream [enorm(e) | hnorm(h)_s], llama.cpp's ggml_concat along dim 0.
      cat = Array(Float32).new(t * @hc * 2 * @d, 0.0_f32)
      t.times do |r|
        @hc.times do |s|
          row = (r * @hc + s) * 2 * @d
          (cat.to_unsafe + row).copy_from(en.data.to_unsafe + r * @d, @d)
          (cat.to_unsafe + row + @d).copy_from(hn.data.to_unsafe + r * w + s * @d, @d)
        end
      end
      cat
    end

    def forward(x : SimpleMatrix) : SimpleMatrix
      raise "Qwen4Stack needs the token ids: call forward_tokens"
    end

    # Embedding rows [T, d] for `tokens` in, head-mixed hidden rows [T, d] out.
    def forward_tokens(emb : SimpleMatrix, tokens : Array(Int32)) : SimpleMatrix
      t = emb.rows
      raise ArgumentError.new("#{tokens.size} tokens for #{t} embedding rows") unless tokens.size == t
      @images.try(&.inject!(emb, cached_length))
      return forward_device(emb, tokens) if device_capable?
      raise "DFlash2 requires the Qwen4 device path" if @dflash
      forward_host(emb, tokens)
    end

    @@device : Bool = ENV.fetch("SHAINET_QWEN4_DEVICE", "1") != "0"

    # The device path keeps the wide residual on the card for the whole stack. SHAINET_QWEN4_DEVICE=0
    # forces the host path, which is the reference the device path is checked against.
    def device_capable? : Bool
      @@device && CUDA.fully_available? && CUDA.qwen4_kernels_available?
    end

    @dbufs = {} of {Symbol, Int32} => CudaMatrix

    private def dbuf(role : Symbol, rows : Int32, cols : Int32) : CudaMatrix
      # Draft and verify alternate small row counts on every step. Do not free
      # their buffers back and forth, or retain a workspace per prefill length.
      key = {role, rows <= GGUFMatrix::MULTIROW_MAX_ROWS ? rows : 0}
      if m = @dbufs[key]?
        return m if m.rows == rows && m.cols == cols
        m.free!
      end
      @dbufs[key] = CudaMatrix.new(rows, cols)
    end

    @dev_consts = {} of UInt64 => CudaMatrix

    # A host constant vector on the device, uploaded once (keyed by the array's identity).
    private def dconst(v : Array(Float32)) : Pointer(Float32)
      m = @dev_consts[v.object_id] ||= begin
        c = CudaMatrix.new(1, v.size)
        c.raw_data.to_unsafe.copy_from(v.to_unsafe, v.size)
        c.mark_host_modified!
        c.sync_to_device!("qwen4_const")
        c
      end
      m.device_ptr.not_nil!
    end

    private def to_host(m : CudaMatrix) : SimpleMatrix
      m.sync_from_device!("qwen4_out") if m.device_dirty?
      r = SimpleMatrix.new(m.rows, m.cols)
      r.data.to_unsafe.copy_from(m.raw_data.to_unsafe, m.rows * m.cols)
      r
    end

    private def upload(dst : CudaMatrix, src : Pointer(Float32))
      dst.raw_data.to_unsafe.copy_from(src, dst.rows * dst.cols)
      dst.mark_host_modified!
      dst.sync_to_device!("qwen4_in")
    end

    private def dev_tap(name : String, m : CudaMatrix)
      return unless Qwen4Stack.tap
      tap(name, to_host(m).data)
    end

    private def forward_device(emb : SimpleMatrix, tokens : Array(Int32)) : SimpleMatrix
      t = emb.rows
      w = @hc * @d
      start = @history.size
      @history.concat(tokens)
      @verify_start = start if GatedDeltaNetBlock.verify?

      res = dbuf(:res, t, w)
      host = Array(Float32).new(t * w, 0.0_f32)
      t.times do |r|
        @hc.times { |s| (host.to_unsafe + r * w + s * @d).copy_from(emb.data.to_unsafe + r * @d, @d) }
      end
      upload(res, host.to_unsafe)

      @layers.each_with_index do |l, il|
        if p = l.ple
          Profile.measure("qwen4.ple") do
            unless ple_forward_device(p, res, t, start)
              res.sync_from_device!("qwen4_ple") if res.device_dirty?
              ple_forward(p, res.raw_data, t, start)
              res.mark_host_modified!
              res.sync_to_device!("qwen4_ple")
            end
          end
          dev_tap("ple_out-#{il}", res)
        end
        mixed, wts = Profile.measure("qwen4.hc_mix") { hc_mix_device(l.attn_hc, res, t) }
        @dflash.try(&.capture(il, mixed))
        blk = Profile.measure(l.mixer.is_a?(GatedDeltaNetBlock) ? "qwen4.gdn" : "qwen4.attn") { mixer_device(l, mixed) }
        dev_tap(l.mixer.is_a?(GatedDeltaNetBlock) ? "linear_attn_out-#{il}" : "attn_output-#{il}", blk)
        Profile.measure("qwen4.hc_combine") { combine_device(res, blk, wts, t) }
        mixed, wts = Profile.measure("qwen4.hc_mix") { hc_mix_device(l.ffn_hc, res, t) }
        dev_tap("hc_mixed-#{il}", mixed)
        blk = moe_device(l, mixed)
        dev_tap("ffn_out-#{il}", blk)
        Profile.measure("qwen4.hc_combine") { combine_device(res, blk, wts, t) }
        dev_tap("l_last-#{il}", res)
      end

      @dflash.try(&.commit(start, t, t)) unless GatedDeltaNetBlock.verify?
      @last_wide = to_host(res) if @keep_wide
      mixed, _ = hc_mix_device(@head, res, t)
      @dflash.try(&.wait_for_result) if GatedDeltaNetBlock.verify?
      out_rows = to_host(mixed)
      tap("result_norm", out_rows.data)
      out_rows
    end

    # build_hc_mix on the device: {mixed [T, d], 2 * sigmoid(inject) [T, hc]}.
    private def hc_mix_device(m : HC, res : CudaMatrix, t : Int32) : {CudaMatrix, CudaMatrix}
      w = @hc * @d
      xn = dbuf(:xn, t, w)
      CUDA.qwen4_hc_norm(res.device_ptr.not_nil!, dconst(m.norm), xn.device_ptr.not_nil!, t * @hc, @d, @hc, @eps) ||
        raise "qwen4_hc_norm failed"
      xn.mark_device_dirty!
      # The output head has no injection columns. Sharing its buffer with
      # the layers would free and reallocate both shapes on every step.
      li = dbuf(m.inject? ? :li : :head_li, t, m.down.cols)
      m.down.gemv_into(xn, li)
      lo = dbuf(:lo, t, m.lo)
      wts = dbuf(:wts, t, @hc)
      CUDA.qwen4_hc_lo(li.device_ptr.not_nil!, lo.device_ptr.not_nil!, wts.device_ptr.not_nil!, t, m.lo, @hc,
        m.down.cols, 1.0_f32 / @hc, m.inject?) || raise "qwen4_hc_lo failed"
      lo.mark_device_dirty!
      wts.mark_device_dirty!
      gate = dbuf(:gate, t, w)
      m.up.gemv_into(lo, gate)
      mixed = dbuf(:mixed, t, @d)
      CUDA.qwen4_hc_mixed(xn.device_ptr.not_nil!, gate.device_ptr.not_nil!, mixed.device_ptr.not_nil!, t, @hc, @d) ||
        raise "qwen4_hc_mixed failed"
      mixed.mark_device_dirty!
      {mixed, wts}
    end

    private def combine_device(res : CudaMatrix, blk : CudaMatrix, wts : CudaMatrix, t : Int32)
      CUDA.qwen4_hc_combine(res.device_ptr.not_nil!, blk.device_ptr.not_nil!, wts.device_ptr.not_nil!, t, @hc, @d) ||
        raise "qwen4_hc_combine failed"
      res.mark_device_dirty!
    end

    # The token mixer with a device input. Falls back to the host path, through a copy, when a block
    # declines its device path.
    private def mixer_device(l : Layer, x : CudaMatrix) : CudaMatrix
      mixer = l.mixer
      case mixer
      when GatedDeltaNetBlock
        if r = mixer.mix_device(x)
          return r
        end
        host_out = mixer.mix(to_host(x))
      else
        mixer = mixer.as(LlamaBlock)
        dst = dbuf(:attn_out, x.rows, @d)
        if qsa = l.qsa
          return dst if attend_qsa(mixer, qsa, x, dst)
        elsif mixer.attend_cached_device(x, dst)
          return dst
        end
        host_out = mixer.attend_cached(to_host(x))
      end
      dst = dbuf(:mixer_host, x.rows, @d)
      upload(dst, host_out.data.to_unsafe)
      dst
    end

    @@qsa_prefill : Bool = ENV.fetch("SHAINET_QWEN4_QSA_PREFILL", "1") != "0"

    # Dense prefix, then the sparse suffix over each row's selected cells.
    private def attend_qsa(block : LlamaBlock, qsa : QSA, x : CudaMatrix, dst : CudaMatrix) : Bool
      t = x.rows
      start = block.cached_length
      raise "QSA indexer out of step: #{qsa.positions} keys for #{start} cached positions" unless qsa.positions == start
      kr = dbuf(:qsa_k, t, qsa.dim)
      qsa.k_proj.gemv_into(x, kr)
      split = 0
      while split < t && !qsa.sparse?(start + split)
        split += 1
      end
      unless @dflash && GatedDeltaNetBlock.verify? && qsa.append_device!(kr, dconst(qsa.k_norm))
        kr.sync_from_device!("qsa_k") if kr.device_dirty?
        qsa.append!(kr.raw_data)
      end
      return block.attend_cached_device(x, dst) if split == t
      if split > 0
        xs = dbuf(:qsa_xs, split, @d)
        ds = dbuf(:qsa_ds, split, @d)
        copy_rows(xs, 0, x, 0, split)
        raise "QSA: dense attention declined" unless block.attend_cached_device(xs, ds)
        copy_rows(dst, 0, ds, 0, split)
      end
      qd = dbuf(:qsa_q, t, qsa.heads * qsa.dim)
      qsa.q_proj.gemv_into(x, qd)
      sparse = t - split
      if sparse > GGUFMatrix::MULTIROW_MAX_ROWS && CUDA.qwen4_selected_attention_available?
        sels = qsa.select_device(qd, split, start, dconst(qsa.q_norm)) if @@qsa_prefill
        sels ||= qsa.select_rows(to_host(qd), split, t, start)
        xs = split == 0 ? x : dbuf(:qsa_xsp, sparse, @d)
        copy_rows(xs, 0, x, split, sparse) unless split == 0
        ds = split == 0 ? dst : dbuf(:qsa_dsp, sparse, @d)
        raise "QSA: batched sparse attention declined" unless block.attend_cached_device_rows_selected(xs, ds, sels)
        copy_rows(dst, split, ds, 0, sparse) unless split == 0
        dst.mark_device_dirty!
        return true
      end

      # Score the whole verify suffix together but keep the decoder projections single-row:
      # batched GEMV would quantize the activations and change the verified cache and logits.
      sel = if sparse <= GGUFMatrix::MULTIROW_MAX_ROWS && block.qsa_decode_capable?
              qsa.select_device(qd, split, start, dconst(qsa.q_norm))
            end
      if @dflash && sel && split.zero? && GatedDeltaNetBlock.verify?
        return true if block.attend_verify_selected(x, dst, sel)
      end
      qd.sync_from_device!("qsa_q") if !sel && qd.device_dirty?
      xr = t == 1 ? x : dbuf(:qsa_xr, 1, @d)
      dr = t == 1 ? dst : dbuf(:qsa_dr, 1, @d)
      w = qsa.heads * qsa.dim
      (split...t).each do |r|
        cells = sel ? sel.row(r - split) : qsa.select(qd.raw_data[r * w, w], start + r)
        copy_rows(xr, 0, x, r, 1) unless t == 1
        raise "QSA: sparse attention declined" unless block.attend_cached_device_selected(xr, dr, cells)
        copy_rows(dst, r, dr, 0, 1) unless t == 1
      end
      dst.mark_device_dirty!
      true
    end

    private def copy_rows(dst : CudaMatrix, dst_row : Int32, src : CudaMatrix, src_row : Int32, n : Int32)
      cols = src.cols
      CUDA.memcpy((dst.device_ptr.not_nil! + dst_row * cols).as(Pointer(Void)),
        (src.device_ptr.not_nil! + src_row * cols).as(Pointer(Void)), n.to_u64 * cols * 4, CUDA::MemcpyKind::DeviceToDevice)
      dst.mark_device_dirty!
    end

    private def shared_expert(l : Layer, x : CudaMatrix) : CudaMatrix
      sh = dbuf(:shared, x.rows, @d)
      x.rows == 1 ? l.shared.forward_device(x, sh) : l.shared.forward_device_batch(x, sh)
    end

    # Routed experts plus the sigmoid-gated shared expert, on the device.
    private def moe_device(l : Layer, x : CudaMatrix) : CudaMatrix
      t = x.rows
      shared = nil.as(CudaMatrix?)
      moe_out = Profile.measure("qwen4.moe_routed") do
        pairs = l.moe.forward_device_pairs(x) { shared = shared_expert(l, x) }
        if pairs
          pairs
        elsif t == 1 && l.moe.device_row_capable?
          l.moe.forward_device_row(x)
        else
          l.moe.forward_device_batch(x) || begin
            d = dbuf(:moe_host, t, @d)
            upload(d, l.moe.forward(to_host(x)).data.to_unsafe)
            d
          end
        end
      end
      Profile.measure("qwen4.moe_shared") do
        sh = shared || shared_expert(l, x)
        CUDA.qwen4_shared_gate_add(moe_out.device_ptr.not_nil!, sh.device_ptr.not_nil!, x.device_ptr.not_nil!,
          dconst(l.shared_gate), t, @d) || raise "qwen4_shared_gate_add failed"
      end
      moe_out.mark_device_dirty!
      moe_out
    end

    private def forward_host(emb : SimpleMatrix, tokens : Array(Int32)) : SimpleMatrix
      t = emb.rows
      w = @hc * @d
      start = @history.size
      @history.concat(tokens)

      # The wide residual starts as hc copies of the embedding.
      res = Array(Float32).new(t * w, 0.0_f32)
      t.times do |r|
        src = emb.data.to_unsafe + r * @d
        @hc.times { |s| (res.to_unsafe + r * w + s * @d).copy_from(src, @d) }
      end

      @layers.each_with_index do |l, il|
        if p = l.ple
          Profile.measure("qwen4.ple") { ple_forward(p, res, t, start) }
          tap("ple_out-#{il}", res)
        end
        mixed, inject = Profile.measure("qwen4.hc_mix") { hc_mix(l.attn_hc, res, t) }
        tap("hc_mixed_attn-#{il}", mixed.data)
        blk = case m = l.mixer
              when GatedDeltaNetBlock then Profile.measure("qwen4.gdn") { m.mix(mixed) }
              else
                cells = nil
                if q = l.qsa
                  Profile.measure("qwen4.qsa") do
                    q.append!(gpu_matmul(mixed, q.k_proj))
                    if q.k_proj.is_a?(GGUFHostMatrix) && q.sparse?(start + t - 1)
                      queries = gpu_matmul(mixed, q.q_proj)
                      picked = Array(Array(Int32)?).new(t, nil)
                      # Each row selects from the pooled keys alone, so rows are independent.
                      CPUKernels.parallel(t, (q.n_pooled.to_i64 + 1) * q.heads * q.dim) do |first, last|
                        (first...last).each do |r|
                          picked[r] = q.select(queries.data[r * queries.cols, queries.cols], start + r) if q.sparse?(start + r)
                        end
                      end
                      cells = picked
                    end
                  end
                end
                Profile.measure("qwen4.attn") { m.as(LlamaBlock).attend_cached(mixed, cells) }
              end
        tap(l.mixer.is_a?(GatedDeltaNetBlock) ? "linear_attn_out-#{il}" : "attn_output-#{il}", blk.data)
        Profile.measure("qwen4.hc_combine") { hc_combine(res, blk, inject.not_nil!, t) }
        mixed, inject = Profile.measure("qwen4.hc_mix") { hc_mix(l.ffn_hc, res, t) }
        tap("hc_mixed-#{il}", mixed.data)
        blk = Profile.measure("qwen4.moe") { moe_forward(l, mixed) }
        tap("ffn_out-#{il}", blk.data)
        Profile.measure("qwen4.hc_combine") { hc_combine(res, blk, inject.not_nil!, t) }
        tap("l_last-#{il}", res)
      end

      if @keep_wide
        wide = SimpleMatrix.new(t, w)
        wide.data.to_unsafe.copy_from(res.to_unsafe, t * w)
        @last_wide = wide
      end
      mixed, _ = Profile.measure("qwen4.hc_mix") { hc_mix(@head, res, t) }
      tap("result_norm", mixed.data)
      mixed
    end

    # Grouped RMSNorm of each stream times the [hc * d] gamma, into a [T, hc * d] matrix.
    private def stream_norm(res : Array(Float32), t : Int32, gamma : Array(Float32)) : SimpleMatrix
      w = @hc * @d
      xn = SimpleMatrix.new(t, w)
      src = res.to_unsafe
      dst = xn.data.to_unsafe
      g = gamma.to_unsafe
      CPUKernels.parallel(t * @hc, @d.to_i64 * 2) do |first, last|
        (first...last).each do |rs|
          base = rs * @d
          s = rs % @hc
          ss = 0.0_f64
          @d.times { |i| v = src[base + i]; ss += v.to_f64 * v }
          inv = (1.0 / Math.sqrt(ss / @d + @eps)).to_f32
          gb = s * @d
          @d.times { |i| dst[base + i] = src[base + i] * inv * g[gb + i] }
        end
      end
      xn
    end

    private def sigmoid(x : Float32) : Float32
      (1.0 / (1.0 + Math.exp(-x.to_f64))).to_f32
    end

    # build_hc_mix: {mixed [T, d], inject [T * hc] or nil}.
    private def hc_mix(m : HC, res : Array(Float32), t : Int32) : {SimpleMatrix, Array(Float32)?}
      w = @hc * @d
      xn = stream_norm(res, t, m.norm)
      li = gpu_matmul(xn, m.down) # [T, lo (+ hc)]
      lc = li.cols
      scale = 1.0_f32 / @hc
      lo = SimpleMatrix.new(t, m.lo)
      inject = m.inject? ? Array(Float32).new(t * @hc, 0.0_f32) : nil
      t.times do |r|
        m.lo.times do |j|
          v = li.data[r * lc + j] * scale
          lo.data[r * m.lo + j] = v * sigmoid(v)
        end
        if inj = inject
          @hc.times { |s| inj[r * @hc + s] = li.data[r * lc + m.lo + s] * scale }
        end
      end
      gate = gpu_matmul(lo, m.up) # [T, hc * d]
      mixed = SimpleMatrix.new(t, @d)
      xd = xn.data.to_unsafe
      gd = gate.data.to_unsafe
      md = mixed.data.to_unsafe
      CPUKernels.parallel(t, w.to_i64 * 8) do |first, last|
        (first...last).each do |r|
          @d.times do |i|
            acc = 0.0_f32
            @hc.times do |s|
              k = r * w + s * @d + i
              acc += xd[k] * sigmoid(gd[k])
            end
            md[r * @d + i] = acc * scale
          end
        end
      end
      {mixed, inject}
    end

    # build_hc_combine: every stream adds the block output scaled by 2 * sigmoid(inject).
    private def hc_combine(res : Array(Float32), blk : SimpleMatrix, inject : Array(Float32), t : Int32)
      w = @hc * @d
      rp = res.to_unsafe
      op = blk.data.to_unsafe
      CPUKernels.parallel(t, w.to_i64) do |first, last|
        (first...last).each do |r|
          @hc.times do |s|
            wt = 2.0_f32 * sigmoid(inject[r * @hc + s])
            base = r * w + s * @d
            @d.times { |i| rp[base + i] += op[r * @d + i] * wt }
          end
        end
      end
    end

    private def moe_forward(l : Layer, x : SimpleMatrix) : SimpleMatrix
      blk = Profile.measure("qwen4.moe_routed") { l.moe.forward(x) }
      sh = Profile.measure("qwen4.moe_shared") { l.shared.forward(x) }
      Profile.measure("qwen4.moe_shared_gate") do
        g = l.shared_gate
        CPUKernels.parallel(x.rows, @d.to_i64 * 2) do |first, last|
          (first...last).each do |r|
            dot = 0.0_f64
            @d.times { |i| dot += x.data[r * @d + i].to_f64 * g[i] }
            gate = (1.0 / (1.0 + Math.exp(-dot))).to_f32
            @d.times { |i| blk.data[r * @d + i] += sh.data[r * @d + i] * gate }
          end
        end
      end
      blk
    end

    # The PLE table rows for the token at `pos`: n-gram hashes of it and its predecessors.
    private def ple_rows(p : PLE, pos : Int32) : Array(Int64)
      ctx = Array(Int64).new(p.ngram, p.eos.to_i64)
      ctx[0] = @history[pos].to_i64
      cut = false
      (1...p.ngram).each do |s|
        tok = pos - s >= 0 ? @history[pos - s] : -1
        cut ||= tok < 0 || tok == p.eos
        ctx[s] = cut ? p.eos.to_i64 : tok.to_i64
      end
      rows = Array(Int64).new(p.n_heads, 0_i64)
      (2..p.ngram).each do |n|
        mixed = ctx[0].to_u64! &* p.multipliers[0]
        (1...n).each { |j| mixed ^= ctx[j].to_u64! &* p.multipliers[j] }
        base = (n - 2) * p.heads_per_ngram
        p.heads_per_ngram.times do |g|
          h = base + g
          rows[h] = (mixed % p.vocab_sizes[h] + p.offsets[h]).to_i64
        end
      end
      rows
    end

    # Rows per device PLE pass: its buffers are [rows, hc * d] (8 MB each at 256 rows of Qwen4's 8192).
    PLE_DEVICE_ROWS = 256
    # "1" retains the original FP32 device path. "ordered" mirrors the
    # host's mixed-precision reductions for short windows.
    @@ple_decode : Bool = ENV["SHAINET_QWEN4_PLE_DECODE"]? == "1"
    @@ple_ordered : Bool = ENV.fetch("SHAINET_QWEN4_PLE_DECODE", "ordered") == "ordered"

    private def ple_projections(p : PLE, emb : SimpleMatrix) : {CudaMatrix, CudaMatrix}
      emb_d = dbuf(:ple_emb, emb.rows, emb.cols)
      upload(emb_d, emb.data.to_unsafe)
      ple_projections(p, emb_d)
    end

    private def ple_projections(p : PLE, emb_d : CudaMatrix) : {CudaMatrix, CudaMatrix}
      key = dbuf(:ple_key, emb_d.rows, @hc * @d)
      value = dbuf(:ple_value, emb_d.rows, @d)
      GGUFMatrix.with_shared_input(emb_d) do
        p.key.gemv_into(emb_d, key)
        p.value.gemv_into(emb_d, value)
      end
      {key, value}
    end

    private def ple_inputs(p : PLE, start : Int32, rows : Int32) : SimpleMatrix
      hd = p.head_dim
      emb = SimpleMatrix.new(rows, p.n_heads * hd)
      rows.times do |r|
        ple_rows(p, start + r).each_with_index do |row, h|
          src = p.table + row * p.table_row_bytes
          dst = emb.data.to_unsafe + r * emb.cols + h * hd
          raise "PLE: no dequant for #{p.table_type}" unless CPUKernels.dequant_row(p.table_type.value.to_i32, src, dst, hd)
        end
      end
      emb
    end

    private def ple_short_inputs(p : PLE, start : Int32, rows : Int32) : SimpleMatrix | CudaMatrix
      unless p.table_type.iq4_nl? && p.head_dim == 128 && p.table_row_bytes == 72 && p.ngram == 3 && p.heads_per_ngram == 8
        return ple_inputs(p, start, rows)
      end
      emb = dbuf(:ple_emb, rows, p.n_heads * p.head_dim)
      if (ram = p.table_ram) && CUDA.qwen4_route_available?
        raise "invalid PLE table metadata" unless p.multipliers.size >= 3 && p.offsets.size >= 16 && p.vocab_sizes.size >= 16
        prefix = Math.min(2, start)
        CUDA.qwen4_ple_iq4(ram.ptr, emb.device_ptr.not_nil!, rows, @history.to_unsafe + start - prefix, prefix, p.eos,
          p.multipliers.to_unsafe, p.offsets.to_unsafe, p.vocab_sizes.to_unsafe, ram.bytes)
      else
        # The GPU cannot dereference an ordinary mmap. Copy just the 72
        # compressed bytes per head, not 128 dequantized floats.
        packed = dbuf(:ple_packed, rows, p.n_heads * 72 // 4)
        dst = packed.raw_data.to_unsafe.as(Pointer(UInt8))
        rows.times do |r|
          ple_rows(p, start + r).each_with_index do |row, h|
            (dst + (r * p.n_heads + h) * 72).copy_from(p.table + row * 72, 72)
          end
        end
        packed.mark_host_modified!
        packed.sync_to_device!("ple_packed")
        CUDA.qwen4_ple_iq4(packed.device_ptr.not_nil!.as(Pointer(UInt8)), emb.device_ptr.not_nil!, rows,
          Pointer(Int32).null, 0, p.eos, p.multipliers.to_unsafe, p.offsets.to_unsafe, p.vocab_sizes.to_unsafe, 0_u64)
      end
      emb.mark_device_dirty!
      emb
    end

    private def ple_forward_device(p : PLE, res : CudaMatrix, t : Int32, start : Int32,
                                   decode : Bool = @@ple_decode, ordered : Bool = @@ple_ordered) : Bool
      n_hist = (p.kernel - 1) * p.dilation
      return false if n_hist == 0 || t == 0
      short = t < n_hist || GatedDeltaNetBlock.verify?
      w = @hc * @d
      if ordered && t <= GGUFMatrix::MULTIROW_MAX_ROWS && @d <= 2048 && CUDA.qwen4_ple_ordered_available?
        unless p.norm_key.size == w && p.norm_query.size == w && p.norm_conv.size == w &&
               p.conv.size == p.kernel * w && p.@width == w
          raise "invalid Qwen4 PLE dimensions"
        end
        key, value = ple_projections(p, ple_short_inputs(p, start, t))
        gated = dbuf(:ple_gated, t, w)
        CUDA.qwen4_ple_ordered(key.device_ptr.not_nil!, value.device_ptr.not_nil!, res.device_ptr.not_nil!,
          gated.device_ptr.not_nil!, p.device_history, dconst(p.norm_key), dconst(p.norm_query), dconst(p.norm_conv),
          dconst(p.conv), t, @hc, @d, p.kernel, p.dilation, @eps)
        p.staged!(t)
        p.commit!(t) unless GatedDeltaNetBlock.verify?
        res.mark_device_dirty!
        return true
      end
      return false if !decode && (short || t <= GGUFMatrix::MULTIROW_MAX_ROWS)
      return false if short && t > PLE_DEVICE_ROWS
      return false unless CUDA.qwen4_ple_device_available?
      hist = dbuf(:ple_hist, n_hist, w)
      upload(hist, p.hist.to_unsafe)
      r0 = 0
      while r0 < t
        n = Math.min(PLE_DEVICE_ROWS, t - r0)
        n = t - r0 if t - r0 - n < n_hist # the last pass must be able to hand over the history
        key, value = ple_projections(p, ple_inputs(p, start + r0, n))
        qn = dbuf(:ple_qn, n, w)
        gated = dbuf(:ple_gated, n, w)
        rp = res.device_ptr.not_nil! + r0.to_i64 * w
        kp = key.device_ptr.not_nil!
        ok = CUDA.qwen4_hc_norm(kp, dconst(p.norm_key), kp, n * @hc, @d, @hc, @eps) &&
             CUDA.qwen4_hc_norm(rp, dconst(p.norm_query), qn.device_ptr.not_nil!, n * @hc, @d, @hc, @eps) &&
             CUDA.qwen4_ple_gate(kp, qn.device_ptr.not_nil!, value.device_ptr.not_nil!, gated.device_ptr.not_nil!, n, @hc, @d) &&
             # The conv input, normed into the key buffer (the key is spent).
             CUDA.qwen4_hc_norm(gated.device_ptr.not_nil!, dconst(p.norm_conv), kp, n * @hc, @d, @hc, @eps) &&
             CUDA.qwen4_ple_conv(hist.device_ptr.not_nil!, kp, dconst(p.conv), gated.device_ptr.not_nil!, rp, n, w,
               p.kernel, p.dilation, n_hist)
        raise "PLE: device kernels failed" unless ok
        if short
          # A verify window may commit any prefix. Keep the new rows after the
          # previous history, just as the host path does, until commit_verify!.
          padded = Array(Float32).new((n_hist + t) * w, 0.0_f32)
          padded.to_unsafe.copy_from(p.hist.to_unsafe, n_hist * w)
          CUDA.memcpy((padded.to_unsafe + n_hist * w).as(Pointer(Void)), kp.as(Pointer(Void)),
            t.to_u64 * w * 4, CUDA::MemcpyKind::DeviceToHost)
          if GatedDeltaNetBlock.verify?
            p.verify_padded = padded
          else
            p.hist.to_unsafe.copy_from(padded.to_unsafe + t * w, n_hist * w)
          end
          res.mark_device_dirty!
          return true
        end
        # The history for the next pass: the last n_hist conv inputs (n >= n_hist).
        CUDA.memcpy(hist.device_ptr.not_nil!.as(Pointer(Void)), (kp + (n - n_hist).to_i64 * w).as(Pointer(Void)),
          n_hist.to_u64 * w * 4, CUDA::MemcpyKind::DeviceToDevice)
        r0 += n
      end
      CUDA.memcpy(p.hist.to_unsafe.as(Pointer(Void)), hist.device_ptr.not_nil!.as(Pointer(Void)), n_hist.to_u64 * w * 4,
        CUDA::MemcpyKind::DeviceToHost)
      res.mark_device_dirty!
      true
    end

    private def ple_forward(p : PLE, res : Array(Float32), t : Int32, start : Int32)
      w = @hc * @d
      emb = ple_inputs(p, start, t)

      # Reuse the projection buffers even when the reductions must stay
      # on the host for decode precision. Both products read the same input.
      if t <= GGUFMatrix::MULTIROW_MAX_ROWS && device_capable?
        kd, vd = ple_projections(p, emb)
        kd.sync_from_device!("qwen4_ple_key")
        vd.sync_from_device!("qwen4_ple_value")
        key, value = kd.raw_data, vd.raw_data
      else
        key = gpu_matmul(emb, p.key).data
        value = gpu_matmul(emb, p.value).data
      end
      kn = stream_norm(key, t, p.norm_key)
      qn = stream_norm(res, t, p.norm_query)
      inv_sqrt = 1.0 / Math.sqrt(@d.to_f64)

      gated = Array(Float32).new(t * w, 0.0_f32)
      t.times do |r|
        @hc.times do |s|
          base = r * w + s * @d
          dot = 0.0_f64
          @d.times { |i| dot += kn.data[base + i].to_f64 * qn.data[base + i] }
          sc = dot * inv_sqrt
          mag = Math.sqrt(Math.max(sc.abs, 1e-6))
          sg = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0)
          gate = (1.0 / (1.0 + Math.exp(-sg * mag))).to_f32
          @d.times { |i| gated[base + i] = value[r * @d + i] * gate }
        end
      end

      normalized = stream_norm(gated, t, p.norm_conv)
      # Depthwise causal conv over [history ; normalized], dilated by the n-gram size.
      hist_rows = (p.kernel - 1) * p.dilation
      padded = Array(Float32).new((hist_rows + t) * w, 0.0_f32)
      padded.to_unsafe.copy_from(p.hist.to_unsafe, hist_rows * w)
      (padded.to_unsafe + hist_rows * w).copy_from(normalized.data.to_unsafe, t * w)
      cw = p.conv
      rp = res.to_unsafe
      t.times do |r|
        w.times do |c|
          acc = 0.0_f32
          p.kernel.times { |k| acc += cw[c * p.kernel + k] * padded[(r + k * p.dilation) * w + c] }
          conv = acc * sigmoid(acc)
          rp[r * w + c] += gated[r * w + c] + conv
        end
      end
      if GatedDeltaNetBlock.verify?
        p.verify_padded = padded
      else
        p.hist.to_unsafe.copy_from(padded.to_unsafe + t * w, hist_rows * w)
      end
    end
  end

  # Qwen4's MTP draft head, with MTPHead's interface for Network's speculative decoding. Its hidden
  # state is the trunk's wide residual (hc streams), and a chained step reads the block's own wide
  # residual rather than its head-mixed output. Token x_p at position p pairs with the residual at
  # p - 1, as for Qwen3.5 (MTPHead#catch_up).
  class Qwen4MTP
    CATCH_UP_ROWS = 256

    getter stack : Qwen4Stack
    getter pending_h : SimpleMatrix

    def initialize(@stack : Qwen4Stack)
      @pending_h = SimpleMatrix.new(1, @stack.hc * @stack.d)
    end

    def width : Int32
      @stack.hc * @stack.d
    end

    def cached_length : Int32
      @stack.mtp_block.cached_length
    end

    def clear_cache!
      @stack.mtp_clear!
      @pending_h = SimpleMatrix.new(1, width)
    end

    def truncate!(positions : Int32, pending : SimpleMatrix)
      @stack.mtp_truncate!(positions)
      @pending_h = pending
    end

    def pending_h=(h : SimpleMatrix)
      @pending_h = h
    end

    def catch_up(tokens : Array(Int32), hidden : SimpleMatrix, embed : EmbeddingLayer) : Nil
      n = tokens.size
      return if n == 0
      raise ArgumentError.new("catch_up: #{n} tokens but #{hidden.rows} hidden rows") unless hidden.rows == n
      w = width
      h = SimpleMatrix.new(n, w)
      h.data.to_unsafe.copy_from(@pending_h.data.to_unsafe, w)
      (h.data.to_unsafe + w).copy_from(hidden.data.to_unsafe, (n - 1).to_i64 * w) if n > 1
      # In slices of CATCH_UP_ROWS, so a prefill slice does not size the head's buffers (its input is
      # [rows * hc, 2d]) and the VRAM it needs stays small and fixed.
      Profile.measure("mtp.catch_up") do
        emb = embed.embed_cpu(tokens)
        @stack.images.try(&.inject!(emb, cached_length))
        off = 0
        while off < n
          m = Math.min(CATCH_UP_ROWS, n - off)
          e = SimpleMatrix.new(m, @stack.d)
          e.data.to_unsafe.copy_from(emb.data.to_unsafe + off.to_i64 * @stack.d, m.to_i64 * @stack.d)
          part = SimpleMatrix.new(m, w)
          part.data.to_unsafe.copy_from(h.data.to_unsafe + off.to_i64 * w, m.to_i64 * w)
          @stack.mtp_advance(e, part)
          off += m
        end
      end
      last = SimpleMatrix.new(1, w)
      last.data.to_unsafe.copy_from(hidden.data.to_unsafe + (n - 1).to_i64 * w, w)
      @pending_h = last
    end

    # {rows for the LM head, h of the next chained step}.
    def draft_step(tokens : Array(Int32), h : SimpleMatrix, embed : EmbeddingLayer) : {SimpleMatrix, SimpleMatrix}
      Profile.measure("mtp.draft") { @stack.mtp_forward(embed.embed_cpu(tokens), h) }
    end

    class Snapshot
      getter kv : LlamaBlock::KVSnapshot
      getter pending_h : SimpleMatrix
      getter qsa : {Array(Float32), Int32, Array(Float32)}?

      def initialize(@kv, @pending_h, @qsa)
      end

      def bytes : Int64
        @kv.bytes + @pending_h.data.size.to_i64 * 4 + (@qsa.try { |q| (q[0].size + q[2].size).to_i64 * 4 } || 0_i64)
      end
    end

    def snapshot : Snapshot
      q = @stack.mtp_layer.not_nil!.qsa.try { |x| {x.raw.dup, x.n_pooled, x.pooled_host} }
      Snapshot.new(@stack.mtp_block.snapshot_kv, @pending_h.clone, q)
    end

    def can_restore?(snap : Snapshot) : Bool
      @stack.mtp_block.can_restore_kv?(snap.kv)
    end

    def restore!(snap : Snapshot) : Nil
      @stack.mtp_block.restore_kv!(snap.kv)
      if (q = @stack.mtp_layer.not_nil!.qsa) && (sq = snap.qsa)
        q.restore!(sq[0], sq[1], sq[2])
      end
      @pending_h = snap.pending_h.clone
    end
  end
end
