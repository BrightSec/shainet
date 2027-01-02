require "./swiglu_ff"

module SHAInet
  # Mixture-of-Experts feed-forward, Qwen3-MoE style.
  #
  # A small router projects each token to `num_experts` logits; the top-`top_k`
  # experts (by softmax weight) are evaluated and their outputs combined as a
  # weighted sum. Each expert is a SwiGLU FFN (see SwiGLUFF). Only `top_k` of
  # `num_experts` experts run per token, so a 128-expert / top-8 layer does the
  # work of ~8 dense FFNs while holding all 128 in memory.
  #
  # The router is kept in full precision (it is tiny and routing is sensitive to
  # quantization error); experts are quantizable to Q8/Q4 like any other weight.
  class MoEFF
    getter experts : Array(SwiGLUFF)
    property router : SimpleMatrix | CudaMatrix # [d_model, num_experts]
    getter num_experts : Int32
    getter top_k : Int32
    getter? norm_topk_prob : Bool
    getter d_model : Int32
    # When true, experts are quantized to host-resident Q4 (Q4HostMatrix) and
    # streamed to the GPU on demand, instead of living on the GPU. Lets large
    # MoE models fit small cards at the cost of PCIe bandwidth. The router stays
    # on the GPU regardless.
    property? offload_experts : Bool = false

    def initialize(@d_model : Int32, ff_hidden : Int32, @num_experts : Int32,
                   @top_k : Int32, @norm_topk_prob : Bool = true, @offload_experts : Bool = false)
      raise ArgumentError.new("num_experts must be positive") unless @num_experts > 0
      raise ArgumentError.new("top_k must be in 1..num_experts") unless 1 <= @top_k <= @num_experts
      @router = SimpleMatrix.new(@d_model, @num_experts)
      # Experts start as empty placeholders; the loader assigns real weights and
      # quantizes them per layer, so we never hold all experts' fp32 at once.
      @experts = Array(SwiGLUFF).new(@num_experts) { SwiGLUFF.new(@d_model, ff_hidden, allocate: false) }
    end

    def to_gpu!(quantize : Bool = false, bits : Int32 = 8)
      return unless CUDA.fully_available?
      # Router stays full precision (CudaMatrix); only experts are quantized
      # (and, when offload_experts is set, kept host-resident).
      @router = @router.as(SimpleMatrix).to_cuda if @router.is_a?(SimpleMatrix)
      @experts.each(&.to_gpu!(quantize, bits, @offload_experts))
    end

    # Router logits [tokens, num_experts] for the given activations.
    private def router_logits(x : SimpleMatrix) : SimpleMatrix
      r = @router
      if r.is_a?(CudaMatrix)
        xg = x.to_cuda
        prod = xg * r
        res = prod.to_simple
        xg.free!
        prod.free!
        res
      else
        x * r.as(SimpleMatrix)
      end
    end

    # Top-k (expert_index, weight) for row `t`: softmax over all experts, take
    # the top-k by probability, then (when norm_topk_prob) renormalize the
    # selected weights so they sum to 1 — matching the Qwen3-MoE router.
    private def top_k_gating(logits : SimpleMatrix | CudaMatrix, t : Int32,
                             sel = Array(Tuple(Int32, Float64)).new(@top_k)) : Array(Tuple(Int32, Float64))
      ne = @num_experts
      data = logits.is_a?(CudaMatrix) ? logits.raw_data : logits.data
      row = data.to_unsafe + t * logits.cols
      maxl = -Float64::INFINITY

      # Softmax is monotonic, so the top k by probability are the top k logits: one pass keeps the best
      # k in descending order instead of sorting all experts (a sort per token per layer was 18 us, over
      # a second of a 1500-token prefill on a 40-layer model). Strict comparisons keep the lower index
      # ahead of an equal value.
      k = Math.min(@top_k, ne)
      raise ArgumentError.new("top_k_gating supports up to 64 selected experts") if k > 64
      top = StaticArray(Int32, 64).new(0)
      n = 0
      ne.times do |e|
        v = row[e]
        maxl = v.to_f64 if v > maxl
        next if n == k && !(v > row[top[n - 1]])
        j = n == k ? k - 1 : n
        while j > 0 && v > row[top[j - 1]]
          top[j] = top[j - 1]
          j -= 1
        end
        top[j] = e
        n += 1 if n < k
      end
      # For normalized top-k the full softmax denominator cancels. Append one row to the
      # caller's buffer and normalize only that row, retaining Float64 until the upload.
      sum = 1.0
      unless norm_topk_prob?
        sum = 0.0
        ne.times { |e| sum += Math.exp(row[e].to_f64 - maxl) }
      end
      start = sel.size
      wsum = 0.0
      k.times do |i|
        w = Math.exp(row[top[i]].to_f64 - maxl) / sum
        sel << {top[i], w}
        wsum += w
      end
      if norm_topk_prob?
        wsum = 1.0 if wsum == 0.0
        k.times do |i|
          e, w = sel[start + i]
          sel[start + i] = {e, w / wsum}
        end
      end
      sel
    end

    # Prefer the device chain, then batch host GGUF experts. Decode and mixed
    # weights keep the per-token path.
    def forward(x : SimpleMatrix) : SimpleMatrix
      if result = forward_device_decode(x)
        return result
      end
      if result = forward_prefill_via_device(x)
        return result
      end
      logits = Profile.measure("ffn.router") { router_logits(x) }
      if x.cols == @d_model && @router.is_a?(SimpleMatrix) && host_experts?
        return forward_host_prefill(x, logits)
      end
      out = SimpleMatrix.zeros(x.rows, @d_model)
      row = SimpleMatrix.new(1, @d_model)
      x.rows.times do |t|
        gating = Profile.measure("ffn.topk") { top_k_gating(logits, t) }
        @d_model.times { |c| row[0, c] = x[t, c] }
        gating.each do |(e, w)|
          ey = @experts[e].forward(row) # [1, d_model]
          Profile.measure("ffn.combine") do
            @d_model.times { |c| out[t, c] = out[t, c] + w * ey[0, c] }
          end
        end
      end
      out
    end

    private def host_experts? : Bool
      @experts.all? do |ex|
        ex.gate_proj.is_a?(GGUFHostMatrix) && ex.up_proj.is_a?(GGUFHostMatrix) && ex.down_proj.is_a?(GGUFHostMatrix)
      end
    end

    # Bound retained expert outputs to 8 MiB (or one token's routes). All
    # workspace is local to this call, reused across experts and tiles.
    private def forward_host_prefill(x : SimpleMatrix, logits : SimpleMatrix) : SimpleMatrix
      out = SimpleMatrix.zeros(x.rows, @d_model)
      tile = (8 * 1024 * 1024 // sizeof(Float32) // @d_model // @top_k).clamp(1, Math.min(x.rows, 256))
      active = [] of Int32
      gating = Array(Tuple(Int32, Float64)).new(tile * @top_k)
      buckets = Array.new(@num_experts) { [] of Int32 }
      outputs = Array(SimpleMatrix?).new(@num_experts, nil)
      cursors = Array.new(@num_experts, 0)
      slots = [] of Int32
      (0...x.rows).step(tile) do |start|
        gating.clear
        buckets.each(&.clear)
        outputs.fill(nil)
        cursors.fill(0)
        Profile.measure("ffn.topk") do
          Math.min(tile, x.rows - start).times { |i| top_k_gating(logits, start + i, gating) }
          gating.each_with_index { |(e, _), i| buckets[e] << (start + i // @top_k) }
        end
        Profile.measure("ffn.experts") do
          active.clear
          buckets.each_with_index { |tokens, e| active << e unless tokens.empty? }
          # One expert per job: its projections then run on that worker alone.
          ff = @experts.first.gate_proj.cols
          cost = (tile * @top_k // Math.max(active.size, 1)).to_i64 * @d_model * ff * 3
          CPUKernels.parallel(active.size, cost) do |first, last|
            (first...last).each do |i|
              e = active[i]
              tokens = buckets[e]
              rows = SimpleMatrix.new(tokens.size, @d_model)
              tokens.each_with_index do |t, r|
                (rows.data.to_unsafe + r * @d_model).copy_from(x.data.to_unsafe + t * @d_model, @d_model)
              end
              outputs[e] = @experts[e].forward(rows)
            end
          end
        end
        # Replay the router's order, not expert order: the serial path rounds
        # back to Float32 after every weighted addition.
        Profile.measure("ffn.combine") do
          slots.clear
          gating.each do |(e, _)|
            slots << cursors[e]
            cursors[e] += 1
          end
          # Each token owns its output row and adds its own routes in order.
          CPUKernels.parallel(gating.size // @top_k, @d_model.to_i64 * @top_k * 2) do |first, last|
            (first...last).each do |j|
              t = start + j
              (j * @top_k...(j + 1) * @top_k).each do |i|
                e, w = gating[i]
                ey = outputs[e].not_nil!
                r = slots[i]
                @d_model.times { |c| out[t, c] = out[t, c] + w * ey[r, c] }
              end
            end
          end
        end
      end
      out
    end

    # Device-resident workspaces for the decode path, allocated once.
    @dev_x : CudaMatrix? = nil
    @dev_x_row : CudaMatrix? = nil
    @dev_out : CudaMatrix? = nil
    @dev_expert_out : CudaMatrix? = nil

    # Rows per batched expert GEMM during prefill. 128 measured best on a 4090 for a
    # 512-token prefill (2.26 ms/tok, against 2.32 at 64 and 2.38 at 32); the curve is
    # flat enough past 64 that this is not worth tuning per model.
    # SHAINET_MOE_TILE overrides it.
    # Rows per batched expert GEMM during prefill. This governs the SHAPE of every expert
    # GEMM, which is where the remaining headroom is: cuBLAS fp32 reaches 4393 GFLOP/s at
    # M=2048 against 792 at M=128, so a bigger M is worth having.
    #
    # 512 measured best on a 4090 at a 4096-token prefill, but only in combination with a
    # prefill chunk large enough to feed it -- the two are one knob in two halves:
    #
    #   chunk 2048 tile  128   33.3 s   8.12 ms/tok   (the old defaults)
    #   chunk 8192 tile  128   33.7 s   8.24          chunk alone changes nothing
    #   chunk 8192 tile  512   29.4 s   7.17          1.13x
    #   chunk 8192 tile 1024   29.4 s   7.17          saturated
    #
    # Chunk alone is flat because tokens-per-expert-per-chunk is chunk * top_k / experts:
    # at chunk 2048 that is 128, so a larger tile has nothing to fill it with.
    # SHAINET_MOE_TILE overrides it.
    #
    # Settable at runtime as well, so a sweep can compare tile sizes within ONE process. A
    # 30B takes about twelve minutes to load, which makes a per-value process prohibitive.
    @@tile_rows : Int32? = nil

    def self.tile_rows : Int32
      v = @@tile_rows
      return v if v
      v = (ENV["SHAINET_MOE_TILE"]? || "512").to_i
      v = 1 if v < 1
      @@tile_rows = v
      v
    end

    # Pass nil to forget the value and re-read the environment.
    def self.tile_rows=(value : Int32?)
      @@tile_rows = value
    end

    # Small device-side scratch for the gather/scatter kernels: the token indices of
    # one expert's slice, and their routing weights. CudaMatrix is Float32 only, so
    # the index side needs its own allocation.
    private class DeviceIndexBuffer
      getter ptr : Pointer(Int32)
      getter capacity : Int32

      def initialize(@capacity : Int32)
        raw = Pointer(Pointer(Void)).malloc(1)
        CUDA.malloc(raw, (@capacity.to_u64 * 4_u64).to_u64)
        @ptr = raw.value.as(Pointer(Int32))
      end

      def upload(host : Array(Int32), n : Int32)
        raise ArgumentError.new("index upload exceeds capacity") if n > @capacity
        CUDA.memcpy(@ptr.as(Pointer(Void)), host.to_unsafe.as(Pointer(Void)),
          (n.to_u64 * 4_u64).to_u64, CUDA::MemcpyKind::HostToDevice)
      end

      def release!
        unless @ptr.null?
          CUDA.free(@ptr.as(Pointer(Void)))
          @ptr = Pointer(Int32).null
        end
      end

      def finalize
        release!
      end
    end

    private class DeviceWeightBuffer
      getter ptr : Pointer(Float32)
      getter capacity : Int32

      def initialize(@capacity : Int32)
        raw = Pointer(Pointer(Void)).malloc(1)
        CUDA.malloc(raw, (@capacity.to_u64 * 4_u64).to_u64)
        @ptr = raw.value.as(Pointer(Float32))
      end

      def upload(host : Array(Float32), n : Int32)
        raise ArgumentError.new("weight upload exceeds capacity") if n > @capacity
        CUDA.memcpy(@ptr.as(Pointer(Void)), host.to_unsafe.as(Pointer(Void)),
          (n.to_u64 * 4_u64).to_u64, CUDA::MemcpyKind::HostToDevice)
      end

      def release!
        unless @ptr.null?
          CUDA.free(@ptr.as(Pointer(Void)))
          @ptr = Pointer(Float32).null
        end
      end

      def finalize
        release!
      end
    end

    @dev_idx : DeviceIndexBuffer? = nil
    @dev_w : DeviceWeightBuffer? = nil

    @@device_decode : Bool? = nil

    # Device-resident decode is the default; SHAINET_MOE_DEVICE=0 forces the host
    # path, which is how the A/B for this change is taken and how the fallback
    # stays exercised.
    def self.device_decode_enabled? : Bool
      flag = @@device_decode
      return flag unless flag.nil?
      flag = ENV.fetch("SHAINET_MOE_DEVICE", "1") != "0"
      @@device_decode = flag
      flag
    end

    # Pass nil to forget the decision and re-read the environment.
    def self.device_decode_enabled=(value : Bool?)
      @@device_decode = value
    end

    # True when the experts can run the device path, so a caller can keep the whole
    # block on the device.
    def device_row_capable? : Bool
      return false unless self.class.device_decode_enabled?
      return false unless CUDA.fully_available?
      return false unless @router.is_a?(CudaMatrix)
      first = @experts.first?
      !!(first && first.device_resident_capable?)
    end

    @@pairs : Bool = ENV.fetch("SHAINET_MOE_PAIRS", "1") != "0"
    PAIR_TYPES = {GGUF::GGMLType::IQ3_XXS, GGUF::GGMLType::IQ3_S, GGUF::GGMLType::IQ4_XS, GGUF::GGMLType::Q4_K}
    @pair_meta = Pointer(UInt8).null
    @pair_meta_bytes = 0_u64
    @pair_bufs = {} of Symbol => CudaMatrix
    @short_pair_bufs = {} of Symbol => CudaMatrix
    @pair_host = Bytes.empty
    @pair_gating = [] of Tuple(Int32, Float64)
    @pair_seen = Set(Int32).new
    private alias PairWeight = GGUFMatrix | GGUFCachedMatrix
    @pair_weights = [] of Tuple(PairWeight, PairWeight, PairWeight)
    getter route_cache : GGUFExpertCache?

    # Called once by the Qwen4 loader after binding all three projections of
    # every expert to the same immutable part-major pools.
    def enable_device_routing(cache : GGUFExpertCache) : Bool
      return false unless @@pairs && @top_k == 8 && norm_topk_prob? && cache.n_experts == @num_experts &&
                          cache.n_slots >= @top_k && cache.device_routable?(@d_model, @experts.first.gate_proj.cols) &&
                          (0...3).all? { |i| PAIR_TYPES.includes?(cache.part_type(i)) }
      @experts.each_with_index do |ex, e|
        {ex.gate_proj, ex.up_proj, ex.down_proj}.each_with_index do |w, part|
          case w
          when GGUFCachedMatrix
            return false unless w.cache.same?(cache) && w.expert == e && w.part == part
          when GGUFMatrix
            return false unless cache.full? && cache.view_resident(e, part).same?(w)
          else
            return false
          end
        end
      end
      @route_cache = cache
      true
    end

    private def pair_buffers(tokens : Int32)
      tokens == 2 && GGUFMatrix.decode_rows? ? @short_pair_bufs : @pair_bufs
    end

    private def pair_weight(w : SimpleMatrix | CudaMatrix | QuantizedWeight) : PairWeight?
      case w
      when GGUFMatrix       then w
      when GGUFCachedMatrix then w
      end
    end

    # Check the whole plan before touching any LRU: fallback must not count hits or evict.
    private def plan_pairs(distinct : Int32)
      @pair_weights.clear
      @pair_gating.each do |(e, _)|
        ex = @experts[e]
        gate = pair_weight(ex.gate_proj) || return
        up = pair_weight(ex.up_proj) || return
        down = pair_weight(ex.down_proj) || return
        weights = {gate, up, down}
        weights.each_with_index do |w, part|
          if w.is_a?(GGUFCachedMatrix)
            return unless w.expert == e && w.part == part && w.cache.n_slots >= distinct
          end
          if first = @pair_weights.first?
            return unless w.ggml_type == first[part].ggml_type
          else
            return unless PAIR_TYPES.includes?(w.ggml_type)
          end
        end
        @pair_weights << weights
      end
      @pair_weights.first.map(&.ggml_type)
    end

    # Each resolved expert becomes MRU. With at most n_slots distinct experts in the
    # plan, no subsequent miss can evict an already recorded pointer. Gate admission
    # loads all parts, so up/down in the same cache need only a resident lookup.
    private def pair_pointers(dst : Pointer(Pointer(UInt8)), np : Int32)
      @pair_weights.each_with_index do |weights, i|
        gate = weights[0]
        weights.each_with_index do |w, part|
          view = if w.is_a?(GGUFMatrix)
                   w
                 elsif part != 0 && gate.is_a?(GGUFCachedMatrix) && gate.cache.same?(w.cache)
                   w.cache.view_resident(w.expert, part)
                 else
                   w.resolve
                 end
          dst[part * np + i] = view.dev_ptr
        end
      end
    end

    # A few tokens (1-8) through the routed experts in five launches whatever the routing: gate and
    # up over every (token, expert) pair at once, the SwiGLU, down, and the weighted sum per token.
    # The per-expert paths launch three GEMVs per pair, and at 8 experts per token across 40 layers
    # the launches, not the weight reads, set the time. Nil when it does not apply (types without a
    # pair kernel, a cache too small to hold the whole routing at once); the caller falls back.
    def forward_device_pairs(x : CudaMatrix) : CudaMatrix?
      forward_device_pairs(x) { }
    end

    # The block runs only when routing uses a separate stream. It must not
    # depend on the selected experts or modify the input.
    def forward_device_pairs(x : CudaMatrix, &) : CudaMatrix?
      t = x.rows
      return unless @@pairs && 1 <= t <= GGUFMatrix::MULTIROW_MAX_ROWS
      return unless CUDA.moe_pairs_available? && @router.is_a?(CudaMatrix)
      kk = @top_k
      np = t * kk
      # xmap[P] | identity[P] | weights[P] | 3 * P pointers | optional miss list.
      ints = 3 * np * 4
      ptr_off = (ints + 7) & ~7
      bytes = (ptr_off + 3 * np * 8).to_u64
      cache = @route_cache
      cache = nil if cache && np > cache.n_slots
      need = cache ? bytes + (np + 1).to_u64 * 4 : bytes
      if need > @pair_meta_bytes
        pm = Pointer(Void).null
        return unless CUDA.malloc(pointerof(pm), need) == 0
        CUDA.free(@pair_meta.as(Pointer(Void))) unless @pair_meta.null?
        @pair_meta = pm.as(Pointer(UInt8))
        @pair_meta_bytes = need
      end
      xmap = @pair_meta.as(Pointer(Int32))
      if cache
        Profile.measure("ffn.device_route") do
          cache.route_pairs(device_router_logits(x, readback: false), xmap) { yield }
        end
        types = {cache.part_type(0), cache.part_type(1), cache.part_type(2)}
        ff = @experts.first.gate_proj.cols
      else
        types = host_pair_plan(x, np, ptr_off, bytes) || return
        ff = @pair_weights.first[0].cols
      end
      ident = xmap + np
      wts = (@pair_meta + 2 * np * 4).as(Pointer(Float32))
      wmap = (@pair_meta + ptr_off).as(Pointer(Pointer(UInt8)))

      store = pair_buffers(t)
      g = CudaMatrix.scratch(store, :g, np, ff)
      u = CudaMatrix.scratch(store, :u, np, ff)
      h = CudaMatrix.scratch(store, :h, np, ff)
      dn = CudaMatrix.scratch(store, :d, np, @d_model)
      res = CudaMatrix.scratch(store, :out, t, @d_model)
      ok = Profile.measure("ffn.pair_gemv") do
        CUDA.moe_gemv_pairs(types[0].value.to_i32, x.device_ptr.not_nil!, xmap, wmap, g.device_ptr.not_nil!, np, ff, @d_model) &&
          CUDA.moe_gemv_pairs(types[1].value.to_i32, x.device_ptr.not_nil!, xmap, wmap + np, u.device_ptr.not_nil!, np, ff, @d_model) &&
          begin
            CUDA.swiglu_forward(h.device_ptr.not_nil!, g.device_ptr.not_nil!, u.device_ptr.not_nil!, np * ff)
            true
          end &&
          CUDA.moe_gemv_pairs(types[2].value.to_i32, h.device_ptr.not_nil!, ident, wmap + 2 * np, dn.device_ptr.not_nil!, np, @d_model, ff) &&
          CUDA.moe_pairs_combine(res.device_ptr.not_nil!, dn.device_ptr.not_nil!, wts, t, kk, @d_model)
      end
      return unless ok
      res.mark_device_dirty!
      res
    end

    private def host_pair_plan(x : CudaMatrix, np : Int32, ptr_off : Int32, bytes : UInt64)
      t = x.rows
      kk = @top_k
      logits = Profile.measure("ffn.router") { device_router_logits(x) }
      Profile.measure("ffn.topk") do
        @pair_gating.clear
        t.times { |r| top_k_gating(logits, r, @pair_gating) }
      end
      @pair_host = Bytes.new(bytes) if @pair_host.size < bytes
      hp = @pair_host.to_unsafe
      types = Profile.measure("ffn.pair_resolve") do
        @pair_seen.clear if t > 1
        @pair_gating.each_with_index do |(e, wgt), i|
          @pair_seen << e if t > 1
          hp.as(Pointer(Int32))[i] = i // kk
          hp.as(Pointer(Int32))[np + i] = i
          hp.as(Pointer(Float32))[2 * np + i] = wgt.to_f32
        end
        plan = plan_pairs(t == 1 ? kk : @pair_seen.size) || return
        pair_pointers((hp + ptr_off).as(Pointer(Pointer(UInt8))), np)
        plan
      end
      return unless CUDA.memcpy(@pair_meta.as(Pointer(Void)), hp.as(Pointer(Void)), bytes, CUDA::MemcpyKind::HostToDevice) == 0
      types
    end

    # Device row in, device row out, with NO readback. This is the variant the block
    # chain uses: the FFN result feeds the block's residual add on the device, so the
    # single readback that forward_device_decode still pays disappears entirely.
    #
    # The returned matrix is a workspace owned by this layer, so consume it before the
    # next call.
    def forward_device_row(x : CudaMatrix) : CudaMatrix
      out_dev = (@dev_out ||= CudaMatrix.new(1, @d_model))
      expert_out = (@dev_expert_out ||= CudaMatrix.new(1, @d_model))

      logits = Profile.measure("ffn.router") { device_router_logits(x) }
      gating = Profile.measure("ffn.topk") { top_k_gating(logits, 0) }

      out_dev.zero!
      handle = CUDA.create_handle
      begin
        gating.each do |(e, w)|
          @experts[e].forward_device(x, expert_out)
          Profile.measure("ffn.dev_combine") do
            CUDA.axpy(handle, w, expert_out.device_ptr.not_nil!, out_dev.device_ptr.not_nil!, @d_model)
          end
        end
      ensure
        CUDA.destroy_handle(handle)
      end
      out_dev.mark_device_dirty!
      out_dev
    end

    # Decode (single token) forward that keeps the activation on the device across
    # every selected expert, so the step costs ONE host-to-device upload and ONE
    # readback instead of three readbacks per expert.
    #
    # Returns nil when the fast path does not apply (prefill, no CUDA, unquantized
    # experts, or a .so without the fused SwiGLU kernel), and the caller falls back
    # to the host path.
    #
    # Routing still round-trips: the top-k choice is a host decision, and the logits
    # are one small row per token rather than per expert, so it is not on the hot
    # path this exists to fix.
    private def forward_device_decode(x : SimpleMatrix) : SimpleMatrix?
      return unless x.rows == 1
      return unless self.class.device_decode_enabled?
      return unless CUDA.fully_available?
      return unless @router.is_a?(CudaMatrix)
      first = @experts.first?
      return unless first && first.device_resident_capable?

      xb = (@dev_x ||= CudaMatrix.new(1, @d_model))
      out_dev = (@dev_out ||= CudaMatrix.new(1, @d_model))
      expert_out = (@dev_expert_out ||= CudaMatrix.new(1, @d_model))

      # One upload, reused by the router GEMM and by every expert.
      Profile.measure("ffn.dev_upload") do
        xb.raw_data.to_unsafe.copy_from(x.data.to_unsafe, @d_model)
        xb.mark_host_modified!
        xb.sync_to_device!("moe_dev_in")
      end

      logits = Profile.measure("ffn.router") { device_router_logits(xb) }
      gating = Profile.measure("ffn.topk") { top_k_gating(logits, 0) }

      out_dev.zero!
      handle = CUDA.create_handle
      begin
        gating.each do |(e, w)|
          @experts[e].forward_device(xb, expert_out)
          # out += w * expert_out, on the device. The GEMV above only launched, so
          # this is ordered behind it on the default stream without a sync.
          Profile.measure("ffn.dev_combine") do
            CUDA.axpy(handle, w, expert_out.device_ptr.not_nil!, out_dev.device_ptr.not_nil!, @d_model)
          end
        end
      ensure
        CUDA.destroy_handle(handle)
      end

      out_dev.mark_device_dirty!
      result = SimpleMatrix.new(1, @d_model)
      # The single readback for the whole FFN, and the only sync point in it.
      Profile.measure("ffn.dev_readback") do
        out_dev.sync_from_device!("moe_dev_out")
        result.data.to_unsafe.copy_from(out_dev.raw_data.to_unsafe, @d_model)
      end
      result
    end

    # fp32 GPU path. Routing + expert evaluation happen through the SimpleMatrix
    # path; convert only at the boundary.
    def forward(x : CudaMatrix) : CudaMatrix
      if result = forward_device_prefill(x)
        return result
      end
      x.sync_from_device!("moe_in") if x.device_dirty?
      forward(x.to_simple).to_cuda
    end

    # Host-facing PREFILL entry. The prefill block chain is SimpleMatrix based
    # (LlamaBlock#forward_cached), so without this the FFN's expert matmuls each
    # bounce to the GPU and back on their own: profiling a 512-token prefill on
    # Qwen3-1.6B-A0.9B measured gemm.out_d2h at 61.7% of the time over 122880 calls
    # (tokens * experts_per_token * 3 matmuls * layers) against 6.7% for the kernels
    # those readbacks wait on.
    #
    # This uploads the activations ONCE, runs every expert on the device, and reads
    # the result back ONCE: two transfers per layer instead of 24 per token per
    # layer. Returns nil when the device path does not apply.
    private def forward_prefill_via_device(x : SimpleMatrix) : SimpleMatrix?
      return unless x.rows > 1
      return unless self.class.device_decode_enabled?
      return unless CUDA.fully_available?
      return unless @router.is_a?(CudaMatrix)
      first = @experts.first?
      return unless first && first.device_resident_capable?

      # Both buffers are SHARED WORKSPACES, not per-call allocations, so neither is
      # freed here: freeing them would hand a dangling pointer to the next layer. They
      # are released by release_prefill_workspaces!. Allocating them per call is what
      # left 134 MB per layer per call to Boehm's finalizers at 16k context.
      dev_in = row_workspace(@@prefill_in, x.rows)
      Profile.measure("ffn.prefill_h2d") do
        dev_in.raw_data.to_unsafe.copy_from(x.data.to_unsafe, x.rows * @d_model)
        dev_in.mark_host_modified!
        dev_in.sync_to_device!("moe_prefill_upload")
      end

      dev_out = forward_device_prefill(dev_in)
      return unless dev_out
      Profile.measure("ffn.prefill_d2h") { dev_out.to_simple }
    end

    # Prefill workspaces, keyed by row count and shared across ALL layers. Two
    # reasons they are class-level rather than per-instance:
    #
    #   - Allocating fresh per call left a [rows, d_model] matrix per layer per call
    #     to Boehm's finalizers. At 16k context that is 134 MB x 48 layers of
    #     allocation churn whose release is not prompt, and VRAM is the binding limit
    #     for context length (measured: 15600 MB of 16376 at 16k).
    #   - Per-instance caching would be worse still: 48 live copies of the same
    #     134 MB buffer.
    #
    # Only one layer runs at a time, so one set is enough. Same reasoning as
    # SwiGLUFF's batch workspaces.
    @@prefill_dst = Hash(Tuple(Int32, Int32), CudaMatrix).new
    @@prefill_in = Hash(Tuple(Int32, Int32), CudaMatrix).new
    @@gathered_shared = Hash(Tuple(Int32, Int32), CudaMatrix).new
    @@batch_out_shared = Hash(Tuple(Int32, Int32), CudaMatrix).new

    # Total VRAM held by the shared prefill workspaces. Exposed so the sharing claim
    # is assertable directly: N layers at one shape must cost ONE set of buffers, not
    # N sets.
    def self.prefill_workspace_bytes : UInt64
      total = 0_u64
      [@@prefill_dst, @@prefill_in, @@gathered_shared, @@batch_out_shared].each do |cache|
        cache.each_value { |m| total += (m.rows.to_u64 * m.cols.to_u64 * 4_u64) }
      end
      total
    end

    # Release every shared prefill workspace. Specs that bound VRAM need this, and so
    # does a caller switching context length: the old shapes are dead weight.
    def self.release_prefill_workspaces! : Nil
      [@@prefill_dst, @@prefill_in, @@gathered_shared, @@batch_out_shared].each do |cache|
        cache.each_value(&.free!)
        cache.clear
      end
    end

    # Public device-in/device-out entry for the multi-token block chain: same batched
    # prefill path the host wrapper uses, without the transfer either side of it.
    def forward_device_batch(x : CudaMatrix) : CudaMatrix?
      forward_device_prefill(x)
    end

    # Borrow the output workspace before zeroing it. Device routing requires
    # normalized top-8, so scores outside the shortlist do not affect the weights.
    private def prefill_top8(logits : CudaMatrix, dst : CudaMatrix, buckets) : Bool
      return false unless @route_cache && dst.cols >= 16 &&
                          CUDA.qwen4_prefill_top8(logits.device_ptr.not_nil!, dst.device_ptr.not_nil!, logits.rows, @num_experts)
      data = dst.raw_data.to_unsafe
      CUDA.memcpy(data.as(Pointer(Void)), dst.device_ptr.not_nil!.as(Pointer(Void)), logits.rows.to_u64 * 16 * 4,
        CUDA::MemcpyKind::DeviceToHost) == 0 || raise "Qwen4 prefill selection readback failed"
      ids = data.as(Pointer(Int32))
      return false if logits.rows.times.any? { |r| ids[r * 16] < 0 }
      weights = uninitialized Float64[8]
      logits.rows.times do |t|
        row = t * 16
        maxl = data[row + 8].to_f64
        sum = 0.0
        8.times do |j|
          weights[j] = Math.exp(data[row + 8 + j].to_f64 - maxl)
          sum += weights[j]
        end
        8.times { |j| buckets[ids[row + j]] << {t, weights[j] / sum} }
      end
      true
    end

    # Device-resident PREFILL: activations stay on the device across every expert.
    private def forward_device_prefill(x : CudaMatrix) : CudaMatrix?
      return unless x.rows > 1 # decode has its own tuned path
      return unless self.class.device_decode_enabled?
      return unless CUDA.fully_available?
      return unless CUDA.gather_kernels_available?
      return unless @router.is_a?(CudaMatrix)
      first = @experts.first?
      return unless first && first.device_resident_capable?

      rows = x.rows
      x.sync_to_device!("moe_prefill_in") unless x.device_dirty?

      dst = row_workspace(@@prefill_dst, rows)
      logits = Profile.measure("ffn.router") { device_router_logits(x, readback: false) }

      # Invert the routing: instead of "which experts does this token want", ask
      # "which tokens want this expert". A token's top-k choice is unchanged, so the
      # arithmetic is identical -- only the order the work is issued in differs.
      buckets = Array(Array(Tuple(Int32, Float64))).new(@num_experts) { [] of Tuple(Int32, Float64) }
      Profile.measure("ffn.topk") do
        unless prefill_top8(logits, dst, buckets)
          logits.sync_from_device!("moe_router")
          rows.times do |t|
            top_k_gating(logits, t).each { |(e, w)| buckets[e] << {t, w} }
          end
        end
      end

      if (cache = @route_cache) && cache.seed_pending?
        cache.seed_prefill(buckets.map(&.size))
      end

      dst.zero!

      if rows > GGUFMatrix::MULTIROW_MAX_ROWS && GGUFMoEGrouped.enabled? && grouped_capable?
        # One run per expert: the grouped GEMM tiles the rows itself.
        plan = [] of Tuple(Int32, Int32, Int32)
        all_idx = [] of Int32
        all_w = [] of Float32
        buckets.each_with_index do |toks, e|
          next if toks.empty?
          plan << {e, all_idx.size, toks.size}
          toks.each do |(t, w)|
            all_idx << t
            all_w << w.to_f32
          end
        end
        return dst if plan.empty?
        idx_dev = index_scratch(all_idx.size)
        w_dev = weight_scratch(all_w.size)
        Profile.measure("ffn.plan_upload") do
          idx_dev.upload(all_idx, all_idx.size)
          w_dev.upload(all_w, all_w.size)
        end
        return dst if GGUFMoEGrouped.forward(@experts, x, plan, idx_dev.ptr, w_dev.ptr, dst, @route_cache)
        raise "grouped MoE: workspace allocation failed"
      end

      # Tile so the workspaces are a fixed shape, and so one expert with a huge share
      # of the tokens does not size every buffer.
      tile_rows = self.class.tile_rows
      tile = rows < tile_rows ? rows : tile_rows

      # Build the whole layer's plan first, then upload the routing ONCE. Uploading per
      # slice meant a synchronous H2D copy per slice, and each of those drains the
      # pipeline the batched GEMMs are meant to keep full.
      plan = [] of Tuple(Int32, Int32, Int32) # {expert, offset, n}
      all_idx = [] of Int32
      all_w = [] of Float32
      buckets.each_with_index do |toks, e|
        next if toks.empty?
        toks.each_slice(tile) do |slice|
          plan << {e, all_idx.size, slice.size}
          slice.each do |(t, w)|
            all_idx << t
            all_w << w.to_f32
          end
        end
      end
      return dst if plan.empty?

      idx_dev = index_scratch(all_idx.size)
      w_dev = weight_scratch(all_w.size)
      Profile.measure("ffn.plan_upload") do
        idx_dev.upload(all_idx, all_idx.size)
        w_dev.upload(all_w, all_w.size)
      end

      xp = x.device_ptr.not_nil!
      op = dst.device_ptr.not_nil!

      plan.each do |(e, offset, n)|
        # The GEMM is sized to the REAL row count, so a short slice does not pay for a
        # padded tile. Buffers are cached per row count, and the tiling keeps that to a
        # handful of distinct shapes.
        gathered = slice_workspace(@@gathered_shared, n)
        batch_out = slice_workspace(@@batch_out_shared, n)
        idxp = idx_dev.ptr + offset

        Profile.measure("ffn.gather") do
          CUDA.gather_rows(gathered.device_ptr.not_nil!, xp, idxp, n, @d_model)
          gathered.mark_device_dirty!
        end

        # THE point of all of this: three GEMMs for the whole slice, where the
        # per-token path issued three GEMVs per token.
        @experts[e].forward_device_batch(gathered, batch_out)

        Profile.measure("ffn.scatter") do
          CUDA.scatter_add_rows(op, batch_out.device_ptr.not_nil!, idxp,
            w_dev.ptr + offset, n, @d_model)
        end
      end

      dst.mark_device_dirty!
      dst
    end

    # The host path consumes the product's mirror. Device routing instead queues
    # selection on the same stream, with no intermediate readback.
    private def device_router_logits(m : CudaMatrix, readback : Bool = true) : CudaMatrix
      r = @router.as(CudaMatrix)
      prod = CudaMatrix.scratch(pair_buffers(m.rows), :router, m.rows, r.cols)
      prod.gemm!(m, r, synchronize: false)
      prod.sync_from_device!("moe_router") if readback
      prod
    end

    @grouped : Bool? = nil

    # Whether prefill can run the experts as grouped int8 GEMMs (GGUFMoEGrouped). Decided once.
    private def grouped_capable? : Bool
      v = @grouped
      return v unless v.nil?
      @grouped = GGUFMoEGrouped.capable?(@experts)
    end

    # Shared, shape-keyed workspaces. The number of distinct shapes MUST be bounded:
    # keying by an exact per-call size is what leaked. Expert routing hands out slice
    # sizes anywhere in 1..tile, so a cache keyed on the exact size accumulates a
    # buffer per distinct size per layer. Summing n = 1..128 at 2048 columns is ~67 MB
    # per cache per layer, and with two caches over 48 layers that reached ~6.5 GB of
    # VRAM that was never released -- observed as an agent whose VRAM climbed
    # 94% -> 100% across two turns and then failed a 19 MB cudaMalloc.
    #
    # Slice buffers are therefore bucketed to the next power of two: at most 8 shapes
    # up to a 128-row tile, and the padding is never worse than 2x. The gather writes
    # only the real rows; the extra rows hold finite leftovers, are computed by the
    # GEMM, and are never scattered back.
    private def bucket(n : Int32) : Int32
      b = 1
      while b < n
        b <<= 1
      end
      b
    end

    private def shared_workspace(cache : Hash(Tuple(Int32, Int32), CudaMatrix), n : Int32) : CudaMatrix
      cache[{n, @d_model}] ||= CudaMatrix.new(n, @d_model)
    end

    private def slice_workspace(cache : Hash(Tuple(Int32, Int32), CudaMatrix), n : Int32) : CudaMatrix
      shared_workspace(cache, bucket(n))
    end

    # Row-count-keyed workspaces cannot be bucketed, because the result is read back
    # at exactly `rows`. Prompt lengths vary per turn, so the cache is CAPPED instead:
    # the least recently used shape is freed. Two entries covers a growing prompt plus
    # the shape a re-prefill lands on.
    MAX_ROW_SHAPES = 2

    private def row_workspace(cache : Hash(Tuple(Int32, Int32), CudaMatrix), rows : Int32) : CudaMatrix
      key = {rows, @d_model}
      if existing = cache[key]?
        # Refresh recency: re-inserting moves it to the end of the iteration order.
        cache.delete(key)
        cache[key] = existing
        return existing
      end

      while cache.size >= MAX_ROW_SHAPES
        oldest = cache.first_key
        cache[oldest].free!
        cache.delete(oldest)
      end
      cache[key] = CudaMatrix.new(rows, @d_model)
    end

    # Grown to fit, never shrunk: the plan is rows * top_k entries, so it settles after
    # the first prefill of a given length.
    private def index_scratch(n : Int32) : DeviceIndexBuffer
      buf = @dev_idx
      if buf.nil? || buf.capacity < n
        buf.try(&.release!)
        buf = @dev_idx = DeviceIndexBuffer.new(n)
      end
      buf
    end

    private def weight_scratch(n : Int32) : DeviceWeightBuffer
      buf = @dev_w
      if buf.nil? || buf.capacity < n
        buf.try(&.release!)
        buf = @dev_w = DeviceWeightBuffer.new(n)
      end
      buf
    end
  end
end
