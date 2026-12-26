require "../dflash2_cuda"
require "../qwen4_graph"
require "../safetensors"
require "../text/sampler"

module SHAInet
  # RadixArk/Qwen4-35B-A3B-Dflash2. This sidecar has no tokenizer, embedding
  # or LM head. Only committed target features enter its sliding KV ring.
  class DFlash2
    # The backbone always predicts a full block. For less predictable agent
    # output, verifying a shorter prefix costs less work on rejected rows.
    DEFAULT_K = 3
    @@adaptive : Bool = ENV.fetch("SHAINET_DFLASH2_ADAPTIVE", "1") == "1"
    @@lookup : Bool = ENV.fetch("SHAINET_DFLASH2_LOOKUP", "1") != "0"
    @@sampling : Bool = ENV.fetch("SHAINET_DFLASH2_SAMPLING", "0") == "1"

    record Draft, ids : Array(Int32), distributions : Array(Sampler::Distribution)? = nil

    def self.adaptive?(max_drafts : Int32) : Bool
      @@adaptive && max_drafts == 3 && CUDA.dflash2_adaptive_available?
    end

    WIDTH   =   2048
    VOCAB   = 248320
    MASK    = 248077
    BLOCK   =      8
    WINDOW  =   2048
    TARGETS = {19, 23, 27, 31, 35}
    FEATURE = WIDTH * TARGETS.size
    PLANES  = 5 * 2
    KV_DIM  = 2 * 128

    CANDIDATES                 =   16
    private PROPOSAL_TEMPERATURE_SCALE = 0.75

    # Packed dflash2_scores output: candidate IDs, then transition scores.
    def self.score_words(rows : Int32) : Int32
      (rows + 1 + (rows - 1) * CANDIDATES) * CANDIDATES
    end

    private class Storage
      getter ptr = Pointer(UInt8).null
      property graph = Pointer(Void).null
      getter ready = Pointer(Void).null

      def initialize(bytes : UInt64)
        CUDA.malloc(pointerof(@ptr).as(Pointer(Pointer(Void))), bytes)
        if ENV["SHAINET_QWEN4_BLOCKING_WAIT"]? == "1"
          @ready = CUDA.event_create(blocking: true)
          raise "DFlash2 could not create blocking event" if @ready.null?
        end
      end

      def finalize
        CUDA.graph_destroy(@graph)
        CUDA.event_destroy(@ready)
        CUDA.free(@ptr.as(Pointer(Void))) unless @ptr.null?
      end
    end

    # Order is the native ABI, independent of the JSON and payload ordering.
    def self.layout
      shapes = {
        "candidate_selector.hidden_projection.weight" => [256, WIDTH],
        "candidate_selector.predecessor_codebook"     => [VOCAB, 256],
        "candidate_selector.successor_codebook"       => [VOCAB, 256],
        "fc.weight"                                   => [WIDTH, FEATURE],
        "hidden_norm.weight"                          => [WIDTH],
        "norm.weight"                                 => [WIDTH],
      }
      5.times do |i|
        p = "layers.#{i}"
        %w[attention_conv mlp_conv].each do |conv|
          shapes["#{p}.#{conv}.base_kernel"] = [2, 2, WIDTH]
          shapes["#{p}.#{conv}.kernel_projection.weight"] = [512, WIDTH]
        end
        %w[input_layernorm post_attention_layernorm].each { |name| shapes["#{p}.#{name}.weight"] = [WIDTH] }
        shapes["#{p}.mlp.down_proj.weight"] = [WIDTH, 6144]
        %w[gate up].each { |name| shapes["#{p}.mlp.#{name}_proj.weight"] = [6144, WIDTH] }
        %w[q k].each { |name| shapes["#{p}.self_attn.#{name}_norm.weight"] = [128] }
        %w[q k v o].each do |name|
          shapes["#{p}.self_attn.#{name}_proj.weight"] = [name.in?("k", "v") ? KV_DIM : WIDTH, WIDTH]
        end
      end
      shapes
    end

    def self.validate_config!(config : JSON::Any)
      df = config["dflash_config"]
      unless config["architectures"].as_a.map(&.as_s) == ["DFlash2DraftModel"] &&
             config["hidden_size"] == WIDTH && config["vocab_size"] == VOCAB &&
             config["num_hidden_layers"] == 5 && config["intermediate_size"] == 6144 &&
             config["num_attention_heads"] == 16 && config["num_key_value_heads"] == 2 &&
             config["head_dim"] == 128 && config["sliding_window"] == WINDOW &&
             config["is_causal"].as_bool && config["rope_theta"] == 10000000 &&
             config["rms_norm_eps"] == 1e-6 && config["partial_rotary_factor"] == 1.0 &&
             config["rope_is_neox_style"].as_bool && !config["use_gemma_norm"].as_bool &&
             df["attention_mode"] == "gqa" && df["target_layer_ids"].as_a.map(&.as_i) == TARGETS.to_a &&
             df["block_size"] == BLOCK && df["mask_token_id"] == MASK && df["selector_rank"] == 256 &&
             df["selector_top_k"] == 16 && df["conv_kernel_size"] == 2 && df["conv_group_size"] == 16 &&
             df["output_multiplier"] == 1.0 && df["final_logit_softcapping"].raw.nil? &&
             config["hidden_act"] == "silu" && !config["attention_bias"].as_bool &&
             config["layer_types"].as_a.map(&.as_s) == Array.new(5, "sliding_attention")
        raise ArgumentError.new("expected RadixArk/Qwen4-35B-A3B-Dflash2 config")
      end
    rescue ex : KeyError | TypeCastError
      raise ArgumentError.new("invalid DFlash2 config: #{ex.message}")
    end

    def self.load(dir : String) : self
      validate_config!(JSON.parse(File.read(File.join(dir, "config.json"))))
      file = SafeTensors::File.new(File.join(dir, "model.safetensors"))
      begin
        shapes = layout
        names = shapes.keys.sort!
        raise ArgumentError.new("unexpected DFlash2 tensor set") unless file.tensor_names.sort! == names
        size = names.sum(0_u64) do |name|
          info = file.tensors[name]
          unless info.dtype.bf16? && info.shape == shapes[name]
            raise ArgumentError.new("DFlash2 #{name}: expected BF16 #{shapes[name]}, got #{info.dtype} #{info.shape}")
          end
          (info.data_offset_end - info.data_offset_start).to_u64
        end
        raise "DFlash2 requires Ampere or newer CUDA and rebuilt ./build_cuda_kernels.sh kernels" unless CUDA.dflash2_available?
        new(file, names, size)
      ensure
        file.close
      end
    end

    @storage : Storage
    @weights = [] of Pointer(UInt8)
    @scratch : Pointer(UInt8)
    @taps : Pointer(Float32)
    @kv : Pointer(Float32)
    @selector : Pointer(Float32)
    @ids : Pointer(Int32)
    @emb : CudaMatrix
    @hidden : CudaMatrix
    @logits : CudaMatrix
    @mask_ready = false
    @graph_failed = false
    getter length = 0
    @captured = 0
    @capture_rows = 0

    private def initialize(file : SafeTensors::File, names : Array(String), size : UInt64)
      scratch = 32 * 1024 * 1024
      output_words = DFlash2.score_words(BLOCK - 1)
      @storage = Storage.new(size + scratch + 4_u64 * (WINDOW * FEATURE + PLANES * WINDOW * KV_DIM + 7 * 256 + output_words))
      dst = @storage.ptr
      buf = Bytes.new(4 * 1024 * 1024)
      names.each do |name|
        @weights << dst
        file.each_raw_chunk(name, buf) do |chunk|
          transfer(dst, chunk.to_unsafe, chunk.size, CUDA::MemcpyKind::HostToDevice)
          dst += chunk.size
        end
      end
      @scratch = dst
      @taps = (dst + scratch).as(Pointer(Float32))
      @kv = @taps + WINDOW * FEATURE
      @selector = @kv + PLANES * WINDOW * KV_DIM
      @ids = (@selector + 7 * 256).as(Pointer(Int32))
      @emb = CudaMatrix.new(BLOCK, WIDTH)
      @hidden = CudaMatrix.new(BLOCK - 1, WIDTH)
      @logits = CudaMatrix.new(BLOCK - 1, VOCAB)
    end

    private def transfer(dst, src, bytes, kind)
      CUDA.memcpy(dst.as(Pointer(Void)), src.as(Pointer(Void)), bytes.to_u64, kind) == 0 ||
        raise "DFlash2 device transfer failed"
    end

    # Only before an already synchronous readback. Sleep rather than spin
    # while the GPU drains the queued prediction or verification work.
    def wait_for_result
      event = @storage.ready
      return if event.null?
      CUDA.event_record(event) && CUDA.event_synchronize(event) || raise "DFlash2 result wait failed"
    end

    # Target layer i's completed state is the mixed attention input of i+1.
    # Long prefills only need the last window; the five strided copies stay on GPU.
    def capture(layer : Int32, mixed : CudaMatrix)
      slot = TARGETS.index(layer - 1)
      return unless slot
      raise "DFlash2 feature width mismatch" unless mixed.cols == WIDTH
      raise "DFlash2 features out of order" unless @captured == slot
      @capture_rows = mixed.rows if slot.zero?
      raise "DFlash2 feature row mismatch" unless mixed.rows == @capture_rows
      rows = Math.min(mixed.rows, WINDOW)
      CUDA.dflash2_capture(@taps + slot * WIDTH, mixed.device_ptr.not_nil! + (mixed.rows - rows) * WIDTH,
        WIDTH, FEATURE, rows)
      @captured += 1
    end

    def commit(start : Int32, rows : Int32, keep : Int32)
      raise "DFlash2 context out of step" unless @length == start && 0 < keep <= rows &&
                                                 rows == @capture_rows && @captured == TARGETS.size
      skip = Math.max(0, rows - WINDOW)
      raise "DFlash2 cannot reject a discarded prefix" if keep < rows && skip > 0
      offset = skip
      while offset < keep
        count = Math.min(256, keep - offset)
        CUDA.dflash2_commit(@weights.to_unsafe, @taps + (offset - skip) * FEATURE, @kv, @scratch, start + offset, count)
        offset += count
      end
      @length += keep
      @captured = 0
    end

    # Short matches often end just before a changing field or number.
    private LOOKUP_MIN =   12
    private LOOKUP_MAX =   64
    private LOOKBACK   = 4096

    # Match the committed suffix plus the new anchor against the same
    # sequence. Prefer the most recent tie and require a full continuation.
    def self.lookup(history : Array(Int32), anchor : Int32, k : Int32) : Array(Int32)?
      return unless 1 <= k < BLOCK
      first = Math.max(0, history.size - LOOKBACK)
      best = LOOKUP_MIN - 1
      start = -1
      (history.size - k - 1).downto(first + LOOKUP_MIN - 1) do |i|
        next unless history[i] == anchor
        length = 1
        while length < LOOKUP_MAX && i - length >= first && history[i - length] == history[history.size - length]
          length += 1
        end
        next unless length > best
        best = length
        start = i + 1
        break if length == LOOKUP_MAX
      end
      history[start, k] if start >= 0
    end

    getter lookup_hits = 0_u64

    def draft(anchor : Int32, k : Int32, embed : EmbeddingLayer, lm : QuantizedWeight, *, adaptive : Bool = false,
              history : Array(Int32)? = nil) : Array(Int32)
      propose(anchor, k, embed, lm, nil, adaptive: adaptive, history: history).ids
    end

    def propose(anchor : Int32, k : Int32, embed : EmbeddingLayer, lm : QuantizedWeight, sampler : Sampler?, *,
                adaptive : Bool = false, history : Array(Int32)? = nil) : Draft
      raise ArgumentError.new("DFlash2 draft needs one anchor and 1..7 proposals") unless 0 <= anchor < VOCAB && 1 <= k < BLOCK
      raise "uncommitted DFlash2 verify window" unless @captured.zero?
      if @@lookup && history && history.size == @length && (proposals = DFlash2.lookup(history, anchor, k))
        @lookup_hits += 1
        return Draft.new(proposals)
      end
      # Only the anchor changes between blocks. Prediction reads but never
      # modifies the embeddings; the other seven rows can stay on the card.
      unless @mask_ready
        mask = embed.embed_cpu([MASK])
        raise "DFlash2 embedding shape mismatch" unless mask.cols == WIDTH
        (1...BLOCK).each { |i| (@emb.raw_data.to_unsafe + i * WIDTH).copy_from(mask.data.to_unsafe, WIDTH) }
        @emb.mark_host_modified!
        @emb.sync_to_device!("dflash2_mask")
        @mask_ready = true
      end
      emb = embed.embed_cpu([anchor])
      raise "DFlash2 embedding shape mismatch" unless emb.cols == WIDTH
      transfer(@emb.device_ptr.not_nil!, emb.data.to_unsafe, WIDTH * 4, CUDA::MemcpyKind::HostToDevice)
      # All buffers are fixed for the lifetime of this sidecar. Short
      # prefixes use different attention reductions and stay on the eager path.
      replay = !@graph_failed && CUDA.draft_graph?(@length)
      if replay && @storage.graph.null?
        @storage.graph = CUDA.draft_capture(@weights.to_unsafe, @emb.device_ptr.not_nil!, @kv, @scratch,
          @hidden.device_ptr.not_nil!, @selector)
        @graph_failed = @storage.graph.null?
      end
      if replay && !@graph_failed
        CUDA.draft_replay(@storage.graph, @scratch, @length)
      else
        CUDA.dflash2_predict(@weights.to_unsafe, @emb.device_ptr.not_nil!, @kv, @scratch, @hidden.device_ptr.not_nil!,
          @selector, @length)
      end
      @hidden.mark_device_dirty!
      # Use the same multi-row head, including for a one-proposal tail, but
      # don't score masked rows beyond the requested verification width.
      unless lm.is_a?(GGUFMatrix) && lm.gemv_prefix(@hidden, @logits, k)
        lm.gemv_into(@hidden, @logits)
      end
      shorten = adaptive && k == 3 && CUDA.dflash2_adaptive_available?
      if @@sampling && sampler && sampler.top_k.in?(2..20) && sampler.repetition_penalty == 1.0 &&
         CUDA.dflash2_scores_available? && CUDA.dflash2_shortlist_available?
        CUDA.dflash2_scores(@logits.device_ptr.not_nil!, @selector, @weights[1], @weights[2], @scratch,
          @ids, anchor, VOCAB, k) || raise "DFlash2 transition scoring failed"
        packed = Array.new(DFlash2.score_words(k), 0)
        wait_for_result
        transfer(packed.to_unsafe, @ids, packed.size * 4, CUDA::MemcpyKind::DeviceToHost)
        return DFlash2.sample_path(packed, k, sampler, shorten)
      end
      unless CUDA.dflash2_select(@logits.device_ptr.not_nil!, @selector, @weights[1], @weights[2], @scratch,
               @ids, anchor, VOCAB, k, adaptive: shorten)
        raise "DFlash2 candidate selection failed"
      end
      result = Array.new(shorten ? k + 1 : k, 0)
      wait_for_result
      transfer(result.to_unsafe, @ids, result.size * 4, CUDA::MemcpyKind::DeviceToHost)
      if shorten
        count = result.pop
        raise "invalid DFlash2 verification width" unless count == 1 || count == 3
        result.truncate(0, count)
      end
      Draft.new(result)
    end

    # The first score vector follows the anchor. Later rows have a vector
    # for every candidate of the preceding row, in the original GPU order.
    def self.sample_path(packed : Array(Int32), rows : Int32, sampler : Sampler, adaptive : Bool) : Draft
      raise ArgumentError.new("invalid DFlash2 scores") unless rows.in?(1...BLOCK) && packed.size == score_words(rows)
      proposals = [] of Int32
      distributions = [] of Sampler::Distribution
      scores = SimpleMatrix.new(1, CANDIDATES)
      vector = 0
      mass = 1.0
      rows.times do |r|
        ids = packed[r * CANDIDATES, CANDIDATES]
        scores.data.to_unsafe.copy_from((packed.to_unsafe + (rows + vector) * CANDIDATES).as(Pointer(Float32)), CANDIDATES)
        # Keep the selector's unscaled confidence rule. Decide before
        # drawing token two so its distribution isn't conditioned on length.
        if adaptive && r < 2
          peak = scores.data.max.to_f64
          mass *= scores.data.sum { |v| Math.exp(v - peak) }
          break if r == 1 && (!mass.finite? || mass > 2.0)
        end
        # The sidecar's scores are flatter than the target's. Sharpen only
        # the proposal; acceptance always uses the actual distribution drawn.
        q = sampler.distribution(scores, 0, ids, temperature: sampler.temperature * PROPOSAL_TEMPERATURE_SCALE)
        # A degenerate draft row can still propose a deterministic token.
        q ||= Sampler::Distribution.new([ids.first], [1.0])
        id = q.draw(sampler.rng)
        distributions << q
        proposals << id
        vector = 1 + r * CANDIDATES + ids.index(id).not_nil!
      end
      Draft.new(proposals, distributions)
    end

    # Draft selection has finished using the scratch and logits buffers.
    # Transfer only the target scores and original token IDs needed by top-k.
    def shortlist(logits : CudaMatrix, count : Int32)
      rows = logits.rows
      raise ArgumentError.new("invalid target shortlist") unless logits.cols == VOCAB && rows.in?(1..BLOCK) && count.in?(1..20)
      dst = @logits.device_ptr.not_nil!
      CUDA.dflash2_shortlist(logits.device_ptr.not_nil!, @scratch, dst, VOCAB, rows, count) ||
        raise "DFlash2 target shortlist failed"
      n = rows * count
      packed = Bytes.new(n * 8)
      wait_for_result
      transfer(packed.to_unsafe, dst, packed.size, CUDA::MemcpyKind::DeviceToHost)
      scores = SimpleMatrix.new(rows, count)
      scores.data.to_unsafe.copy_from(packed.to_unsafe.as(Pointer(Float32)), n)
      ids = Array(Int32).new(n, 0)
      ids.to_unsafe.copy_from((packed.to_unsafe + n * 4).as(Pointer(Int32)), n)
      {scores, ids}
    end

    def clear!
      @length = @captured = 0
    end

    # Unlike the target KV, this ring overwrites old positions. A saved
    # prefix must own a copy, not just a cursor into the live ring.
    record Snapshot, length : Int32, data : Bytes do
      def bytes : Int64
        data.size.to_i64
      end

      def valid?(positions : Int32) : Bool
        length == positions && positions >= 0 && bytes == PLANES * Math.min(length, WINDOW) * KV_DIM * 4
      end
    end

    def snapshot : Snapshot
      bytes = Math.min(@length, WINDOW) * KV_DIM * 4
      data = Bytes.new(PLANES * bytes)
      unless bytes.zero?
        PLANES.times do |i|
          transfer(data.to_unsafe + i * bytes, @kv + i * WINDOW * KV_DIM, bytes, CUDA::MemcpyKind::DeviceToHost)
        end
      end
      Snapshot.new(@length, data)
    end

    def restore!(snap : Snapshot)
      bytes = Math.min(snap.length, WINDOW) * KV_DIM * 4
      raise ArgumentError.new("invalid DFlash2 snapshot") unless snap.valid?(snap.length)
      unless bytes.zero?
        PLANES.times do |i|
          transfer(@kv + i * WINDOW * KV_DIM, snap.data.to_unsafe + i * bytes, bytes, CUDA::MemcpyKind::HostToDevice)
        end
      end
      @length = snap.length
      @captured = 0
    end
  end
end
