require "./gguf"

module SHAInet
  module HFLoader
    # True when `path` is a GGUF of the Qwen4 MoE architecture (`qwen4exp`).
    def self.gguf_qwen4?(path : String) : Bool
      file = GGUF::File.open(path)
      file.meta_string("general.architecture") == "qwen4exp"
    rescue
      false
    ensure
      file.try(&.close)
    end

    # The model GGUF in a directory that holds one instead of a SafeTensors checkpoint: the single
    # .gguf, or the first shard of a split one. MTP sidecars and vision projectors are skipped. Nil
    # when the directory has a config.json, or no such file, or more than one model in it.
    def self.gguf_in_dir(dir : String) : String?
      return if ::File.exists?(::File.join(dir, "config.json"))
      files = Dir.glob(::File.join(dir, "*.gguf")).reject do |f|
        b = ::File.basename(f).downcase
        b.starts_with?("mtp-") || b.includes?("mmproj")
      end
      models = files.compact_map do |f|
        if m = f.match(/^(.*)-(\d{5})-of-(\d{5})\.gguf$/)
          m[2] == "00001" ? f : nil
        else
          f
        end
      end
      models.size == 1 ? models.first : nil
    end

    # The shards of a split GGUF (`name-00001-of-00003.gguf`), in order; just `path` otherwise.
    def self.gguf_shards(path : String) : Array(String)
      if m = path.match(/^(.*)-(\d{5})-of-(\d{5})\.gguf$/)
        n = m[3].to_i
        return (1..n).map { |i| "#{m[1]}-#{i.to_s.rjust(5, '0')}-of-#{m[3]}.gguf" }
      end
      [path]
    end

    # A tensor in one of the shards.
    private record Qwen4Tensor, file : GGUF::File, info : GGUF::TensorInfo

    # Load Qwen4-35B-A3B (GGUF `qwen4exp`) as a Network: embedding, a Qwen4Stack, and the LM head.
    #
    # CUDA caches experts in the VRAM left after the reserve. CPU inference
    # reads all projections, including the selected experts, from the mmap.
    def self.load_gguf_qwen4(path : String) : Network
      files = gguf_shards(path).map { |p| GGUF::File.open(p) }
      gf = files.first
      tensors = {} of String => Qwen4Tensor
      files.each { |f| f.tensors.each { |name, info| tensors[name] = Qwen4Tensor.new(f, info) } }
      a = "qwen4exp"
      raise "not a qwen4exp GGUF: #{gf.meta_string("general.architecture")}" unless gf.meta_string("general.architecture") == a
      u32 = ->(k : String) { gf.meta_u32("#{a}.#{k}") || raise "GGUF missing #{a}.#{k}" }
      arr = ->(k : String) { gf.metadata["#{a}.#{k}"]?.try(&.as(Array(GGUF::MetaValue))) || raise "GGUF missing #{a}.#{k}" }

      d = u32.call("embedding_length").to_i32
      n_all = u32.call("block_count").to_i32
      nextn = (gf.meta_u32("#{a}.nextn_predict_layers") || 0).to_i32
      n_layers = n_all - nextn
      n_heads = u32.call("attention.head_count").to_i32
      n_kv = u32.call("attention.head_count_kv").to_i32
      head_dim = u32.call("attention.key_length").to_i32
      eps = (gf.meta_f32("#{a}.attention.layer_norm_rms_epsilon") || 1e-6_f32)
      theta = (gf.meta_f32("#{a}.rope.freq_base") || 1e7_f32).to_f64
      rot = u32.call("rope.dimension_count").to_i32
      n_exp = u32.call("expert_count").to_i32
      top_k = u32.call("expert_used_count").to_i32
      ff_exp = u32.call("expert_feed_forward_length").to_i32
      ff_sh = u32.call("expert_shared_feed_forward_length").to_i32
      conv_k = u32.call("ssm.conv_kernel").to_i32
      state = u32.call("ssm.state_size").to_i32
      k_heads = u32.call("ssm.group_count").to_i32
      v_heads = u32.call("ssm.time_step_rank").to_i32
      hc = u32.call("hyper_connection.count").to_i32
      lo = u32.call("hyper_connection.low_rank").to_i32
      recurrent = arr.call("attention.recurrent_layers").map(&.as(Bool))
      ple_layers = (gf.metadata["#{a}.ple.layers"]?.try(&.as(Array(GGUF::MetaValue))) || [] of GGUF::MetaValue).map { |v| v.as(Int32 | UInt32 | Int64 | UInt64).to_i32 }
      ratios = (gf.metadata["#{a}.attention.compress_ratios"]?.try(&.as(Array(GGUF::MetaValue))) || [] of GGUF::MetaValue)
        .map { |v| v.as(Int32 | UInt32 | Int64 | UInt64).to_i32 }
      idx_heads = (gf.meta_u32("#{a}.attention.indexer.head_count") || 0).to_i32
      idx_dim = (gf.meta_u32("#{a}.attention.indexer.key_length") || 0).to_i32
      idx_top_k = (gf.meta_u32("#{a}.attention.indexer.top_k") || 0).to_i32
      max_context = (ENV["SHAINET_MAX_CONTEXT"]? || "32768").to_i
      Log.info { "gguf: qwen4exp #{n_layers} layers, d=#{d}, #{n_exp} experts top #{top_k}, hc=#{hc}, ctx #{max_context}" }

      t = ->(name : String) { tensors[name]? || raise "GGUF missing tensor #{name}" }
      cuda = CUDA.fully_available?
      weight = ->(name : String) { gguf_projection(t.call(name)) }
      f32 = ->(name : String) { x = t.call(name); read_gguf_f32_tensor(x.file, x.info) }

      net = Network.new
      net.add_layer(:input, 1)
      net.add_layer(:embedding, d, vocab_size: 1)
      emb_layer = net.hidden_layers.find(&.is_a?(EmbeddingLayer)).as(EmbeddingLayer)
      emb = t.call("token_embd.weight")
      lm = tensors["output.weight"]? || emb
      vocab = emb.info.shape[1].to_i32
      unless emb.info.shape == [d, vocab] && lm.info.shape == emb.info.shape
        raise ArgumentError.new("gguf: expected embedding and output weights of shape [#{d}, #{vocab}]")
      end
      speculate = cuda && (ENV["SHAINET_SPEC_K"]?.try(&.to_i?) || 1) > 0
      flash_dir = ENV["SHAINET_DFLASH2"]? if speculate
      if flash_dir
        raise ArgumentError.new("choose only one of SHAINET_MTP and SHAINET_DFLASH2") if ENV["SHAINET_MTP"]?
        unless d == DFlash2::WIDTH && vocab == DFlash2::VOCAB && n_layers == 40 && ENV["SHAINET_QWEN4_DEVICE"]? != "0"
          raise ArgumentError.new("DFlash2 requires Qwen4-35B-A3B with the device path enabled")
        end
        # Allocate before sizing the expert cache, and fail early on a bad checkpoint.
        flash = DFlash2.load(File.expand_path(flash_dir, home: true))
      end
      emb_layer.row_embedding = {emb.file.tensor_ptr(emb.info).not_nil!, emb.info.type, vocab, d}
      emb_layer.embeddings = SimpleMatrix.new(1, d)

      hc_mixer = ->(prefix : String, inject : Bool) do
        down = inject ? weight.call("#{prefix}_down_inject.weight") : weight.call("#{prefix}_down.weight")
        Qwen4Stack::HC.new(f32.call("#{prefix}_norm.weight"), down, weight.call("#{prefix}_up.weight"), lo, inject)
      end

      expert_tensors = [] of {MoEFF, Array(Qwen4Tensor)}
      ple_ram = nil.as(PinnedWeights?)
      if cuda && !ple_layers.empty? && ENV["SHAINET_QWEN4_PLE_RAM"]? == "1"
        table = t.call("per_layer_token_embd.weight")
        src = table.file.tensor_ptr(table.info).not_nil!
        if pin = PinnedWeights.allocate_bytes(table.info.byte_size)
          pin.ptr.copy_from(src, pin.bytes)
          ple_ram = pin
          Log.info { "gguf: qwen4exp PLE pinned #{pin.bytes // (1024 * 1024)} MiB" }
        else
          Log.warn { "gguf: could not pin Qwen4 PLE table; using mmap" }
        end
      end
      build_layer = ->(il : Int32) do
        p = "blk.#{il}"
        mixer = if recurrent[il]
                  qwen4_gdn(tensors, p, d, eps, v_heads, k_heads, state, conv_k)
                else
                  qwen4_attn(tensors, p, d, eps, n_heads, n_kv, head_dim, theta, rot, max_context)
                end
        moe = MoEFF.new(d, ff_exp, n_exp, top_k, true)
        router = read_gguf_f32_matrix(t.call("#{p}.ffn_gate_inp.weight").file, t.call("#{p}.ffn_gate_inp.weight").info, d, n_exp)
        moe.router = cuda ? router.to_cuda : router
        expert_tensors << {moe, %w[gate up down].map { |w| t.call("#{p}.ffn_#{w}_exps.weight") }}
        shared = SwiGLUFF.new(d, ff_sh, allocate: false)
        shared.gate_proj = weight.call("#{p}.ffn_gate_shexp.weight")
        shared.up_proj = weight.call("#{p}.ffn_up_shexp.weight")
        shared.down_proj = weight.call("#{p}.ffn_down_shexp.weight")
        layer = Qwen4Stack::Layer.new(hc_mixer.call("#{p}.hc_attn", true), hc_mixer.call("#{p}.hc_ffn", true),
          mixer, moe, shared, f32.call("#{p}.ffn_gate_inp_shexp.weight"))
        layer.ple = qwen4_ple(gf, tensors, p, d, hc, ple_ram) if ple_layers.includes?(il)
        # SHAINET_QWEN4_QSA=0 attends densely at every length, for A/B runs.
        if (kpool = ratios[il]? || 0) > 0 && tensors.has_key?("#{p}.indexer.k_proj.weight") && ENV["SHAINET_QWEN4_QSA"]? != "0"
          layer.qsa = Qwen4Stack::QSA.new(weight.call("#{p}.indexer.q_proj.weight"), weight.call("#{p}.indexer.k_proj.weight"),
            f32.call("#{p}.indexer.q_norm.weight"), f32.call("#{p}.indexer.k_norm.weight"),
            idx_heads, idx_dim, kpool, idx_top_k // kpool, rot, theta, eps)
        end
        layer
      end
      layers = Array(Qwen4Stack::Layer).new(n_layers) do |il|
        layer = build_layer.call(il)
        @@progress.try &.call(il + 1, n_layers)
        layer
      end
      # The MTP block (blk.<n_layers>), unless speculation is off. Its experts share the cache budget.
      mtp_layer = nil
      mp = "blk.#{n_layers}"
      if !flash_dir && nextn > 0 && speculate && tensors.has_key?("#{mp}.nextn.eh_proj.weight")
        mtp_layer = build_layer.call(n_layers)
      end
      head = Qwen4Stack::HC.new(f32.call("output_hc_norm.weight"), weight.call("output_hc_down.weight"),
        weight.call("output_hc_up.weight"), lo, false)

      lm_head = gguf_projection(lm)

      # VRAM the experts must leave free: the KV cache of the attention layers at max_context plus a
      # fixed part for the prefill workspaces (activations at Network.prefill_rows, the MoE gather
      # buffers, the GEMM scratch). SHAINET_QWEN4_RESERVE_MB overrides.
      n_attn = recurrent.first(n_layers).count(false) + (mtp_layer ? 1 : 0)
      kv = cuda ? 2_i64 * n_kv * LlamaBlock.resolve_kv_dtype.row_bytes(head_dim).to_i64 * n_attn * max_context : 0_i64
      # The QSA pooled keys: one [dim] row per block of kpool tokens, in buffers that grow by doubling.
      kpool_max = ratios.max? || 0
      kv += kpool_max > 0 ? 2_i64 * n_attn * (max_context // kpool_max) * idx_dim * 4 : 0_i64
      # Prefill slices: each one costs a copy of every uncached expert it routes to, whatever its
      # length, so long slices amortize the copies (and give the expert GEMMs more rows).
      # SHAINET_PREFILL_CHUNK overrides.
      chunk = ENV["SHAINET_PREFILL_CHUNK"]?.try(&.to_i?) || PREFILL_CHUNK
      Network.prefill_rows = chunk if cuda && Network.prefill_rows < chunk
      reserve = if env = ENV["SHAINET_QWEN4_RESERVE_MB"]?
                  env.to_i64 * 1024 * 1024
                else
                  # The prefill workspaces scale with the slice: the [rows, hc * d] residual and its
                  # mixer buffers, the GDN projections, the MoE gather/scatter rows. 512 MB plus a
                  # quarter MB per row (measured: 1024 rows fit in 768 MB), and 160 MB for the
                  # grouped expert GEMMs with their two expert copy buffers (GGUFMoEGrouped) and the
                  # batched QSA rows. The MTP head catches up 256 rows at a time
                  # (Qwen4MTP::CATCH_UP_ROWS) with buffers of its own.
                  # A wide verify leaves per-layer GDN and pair buffers live when the next
                  # agent turn prefills. Leave room for both and the dynamic vision projector.
                  kv + (672_i64 + chunk // 4 + (flash_dir ? 640 : mtp_layer ? 128 : 0)) * 1024 * 1024
                end
      if cuda
        Log.info { "gguf: qwen4exp reserve #{reserve // (1024 * 1024)} MB (KV #{kv // (1024 * 1024)} MB at #{max_context} tokens)" }
        qwen4_place_experts(expert_tensors, n_exp, reserve, !flash.nil?)
      else
        @@qwen4_caches.clear
        expert_tensors.each do |moe, parts|
          gate, up, down = parts.map do |part|
            info = part.info
            raise ArgumentError.new("invalid expert count in #{info.name}") unless info.shape.size == 3 && info.shape[2] == n_exp
            bytes = info.byte_size // n_exp
            ptr = part.file.tensor_ptr(info) || part.file.read_tensor_raw(info)
            # Keep one base per tensor: thousands of distinct pointers into
            # large mappings can exhaust Boehm's page blacklist.
            Array.new(n_exp) do |e|
              GGUFHostMatrix.new(info.shape[0].to_i32, info.shape[1].to_i32, info.type, ptr, bytes, offset: bytes * e)
            end
          end
          moe.experts.each_with_index do |ex, e|
            ex.gate_proj = gate[e]
            ex.up_proj = up[e]
            ex.down_proj = down[e]
          end
        end
        Log.info { "gguf: qwen4exp projections and experts on CPU" }
      end
      files.each(&.normal_access!)

      stack = Qwen4Stack.new(d, hc, eps, layers, head, flash)
      @@qwen4_mtp = nil
      if ml = mtp_layer
        stack.mtp_layer = ml
        stack.mtp_head = Qwen4Stack::HC.new(f32.call("#{mp}.nextn.hc_head_norm.weight"),
          weight.call("#{mp}.nextn.hc_head_down.weight"), weight.call("#{mp}.nextn.hc_head_up.weight"), lo, false)
        stack.mtp_eh = weight.call("#{mp}.nextn.eh_proj.weight")
        stack.mtp_enorm = f32.call("#{mp}.nextn.enorm.weight")
        stack.mtp_hnorm = f32.call("#{mp}.nextn.hnorm.weight")
        @@qwen4_mtp = Qwen4MTP.new(stack)
      end
      net.hidden_layers << stack
      stack.attention_blocks.each { |b| net.transformer_layers << b }
      net.qwen4 = stack
      net.add_layer(:output, vocab, activation_function: SHAInet.identity)
      net.output_layers.first.biases = SimpleMatrix.new(1, vocab)
      net.lm_head_q = lm_head
      net.quantize_weights = true
      GC.collect
      Log.info { "gguf: loaded qwen4exp from #{path}" }
      net
    end

    # A projection or a contiguous slice of its output rows.
    private def self.gguf_projection(x : Qwen4Tensor, row0 : Int32 = 0, rows : Int32? = nil) : QuantizedWeight
      info = x.info
      k = info.shape[0].to_i32
      n_all = info.shape.size > 1 ? info.shape[1].to_i32 : 1
      n = rows || n_all
      raise ArgumentError.new("invalid row range in #{info.name}") unless row0 >= 0 && n > 0 && row0 + n <= n_all
      bs, vs = GGUF::BLOCK_SIZE[info.type]
      row_bytes = ((k + vs - 1) // vs).to_u64 * bs
      ptr = (x.file.tensor_ptr(info) || raise "#{info.name} is not mmap-backed") + row0.to_u64 * row_bytes
      bytes = n.to_u64 * row_bytes
      if !CUDA.fully_available?
        GGUFHostMatrix.new(k, n, info.type, ptr, bytes)
      elsif GGUFMatrix.device_type_supported?(info.type)
        GGUFMatrix.new(k, n, info.type, ptr, bytes)
      elsif info.type.q8_0?
        qwen4_q8_0(k, n, ptr)
      else
        # F32 / F16 / BF16 control tensors stay full precision; anything else is dequantized.
        m = SimpleMatrix.new(k, n)
        buf = Pointer(Float32).malloc(k)
        n.times do |c|
          row = ptr + c.to_u64 * row_bytes
          raise "#{info.name}: no dequant for #{info.type}" unless CPUKernels.dequant_row(info.type.value.to_i32, row, buf, k)
          k.times { |i| m.data[i * n + c] = buf[i] }
        end
        DenseCudaWeight.from_simple(m)
      end
    end

    # GGUF Q8_0 rows (fp16 scale + 32 int8 per block) are exactly QuantizedCudaMatrix's layout with an
    # fp32 scale, so the conversion is lossless.
    private def self.qwen4_q8_0(k : Int32, n : Int32, ptr : Pointer(UInt8)) : QuantizedCudaMatrix
      qm = QuantizedCudaMatrix.new(k, n)
      blocks = qm.blocks
      raise "Q8_0 row of #{k} values is not whole blocks" unless k % 32 == 0
      q = Array(Int8).new(n * k, 0_i8)
      s = Array(Float32).new(n * blocks, 0.0_f32)
      row_bytes = (k // 32) * 34
      n.times do |c|
        row = ptr + c.to_i64 * row_bytes
        blocks.times do |b|
          blk = row + b * 34
          s[c * blocks + b] = half_to_f32(blk.as(Pointer(UInt16)).value)
          32.times { |j| q[c * k + b * 32 + j] = (blk + 2 + j).value.to_i8! }
        end
      end
      qm.upload(q, s)
    end

    private def self.qwen4_gdn(tensors : Hash(String, Qwen4Tensor), p : String, d : Int32, eps : Float32,
                               v_heads : Int32, k_heads : Int32, state : Int32, conv_k : Int32) : GatedDeltaNetBlock
      block = GatedDeltaNetBlock.new(d, 1, v_heads, k_heads, state, state, conv_k, eps.to_f64, allocate: false)
      block.k_head_tiled = true
      block.sigmoid_out_gate = true
      k_dim = k_heads * state
      v_dim = v_heads * state
      qkvz = tensors["#{p}.attn_qkv_gate.weight"]
      block.w_q = gguf_projection(qkvz, 0, k_dim)
      block.w_k = gguf_projection(qkvz, k_dim, k_dim)
      block.w_v = gguf_projection(qkvz, 2 * k_dim, v_dim)
      block.w_gate = gguf_projection(qkvz, 2 * k_dim + v_dim, v_dim)
      block.w_o = gguf_projection(tensors["#{p}.ssm_out.weight"])

      # [d, beta (v_heads) | alpha (v_heads)]
      ba = tensors["#{p}.ssm_beta_alpha.weight"]
      vals = read_gguf_f32_tensor(ba.file, ba.info)
      beta = SimpleMatrix.new(d, v_heads)
      alpha = SimpleMatrix.new(d, v_heads)
      v_heads.times do |h|
        d.times do |i|
          beta.data[i * v_heads + h] = vals[h * d + i]
          alpha.data[i * v_heads + h] = vals[(v_heads + h) * d + i]
        end
      end
      cuda = CUDA.fully_available?
      block.w_beta = cuda ? beta.to_cuda : beta
      block.w_alpha = cuda ? alpha.to_cuda : alpha

      a_t = tensors["#{p}.ssm_a"]
      dt_t = tensors["#{p}.ssm_dt.bias"]
      ssm_a = read_gguf_f32_tensor(a_t.file, a_t.info)
      dt = read_gguf_f32_tensor(dt_t.file, dt_t.info)
      v_heads.times do |h|
        raise "gguf: #{p}.ssm_a[#{h}] is #{ssm_a[h]}, expected negative" unless ssm_a[h] < 0
        block.a_log[h] = Math.log(-ssm_a[h].to_f64) # see load_gguf_linear_attn_layer
        block.dt_bias[h] = dt[h].to_f64
      end

      cv = tensors["#{p}.ssm_conv1d.weight"]
      conv = read_gguf_f32_tensor(cv.file, cv.info)
      cq = SimpleMatrix.new(k_dim, conv_k)
      ck = SimpleMatrix.new(k_dim, conv_k)
      cvv = SimpleMatrix.new(v_dim, conv_k)
      k_dim.times { |i| conv_k.times { |j| cq[i, j] = conv[i * conv_k + j]; ck[i, j] = conv[(k_dim + i) * conv_k + j] } }
      v_dim.times { |i| conv_k.times { |j| cvv[i, j] = conv[(2 * k_dim + i) * conv_k + j] } }
      reverse_taps!(cq, block.conv_q.weight)
      reverse_taps!(ck, block.conv_k.weight)
      reverse_taps!(cvv, block.conv_v.weight)

      nm = tensors["#{p}.ssm_norm.weight"]
      block.out_norm.gamma = read_gguf_f32_matrix(nm.file, nm.info, 1, state)
      block.out_norm.to_gpu! if cuda
      block
    end

    private def self.qwen4_attn(tensors : Hash(String, Qwen4Tensor), p : String, d : Int32, eps : Float32,
                                n_heads : Int32, n_kv : Int32, head_dim : Int32, theta : Float64,
                                rot : Int32, max_context : Int32) : LlamaBlock
      block = LlamaBlock.new(d, n_heads, 1, eps.to_f64, theta, n_kv, head_dim, allocate: false)
      block.rotary_dim = rot if rot < head_dim
      q = tensors["#{p}.attn_q.weight"]
      wq, wg = split_gguf_q_gate(q.file, q.info, n_heads, head_dim, CUDA.fully_available?)
      block.w_q = wq
      block.w_gate_attn = wg
      block.w_k = gguf_projection(tensors["#{p}.attn_k.weight"])
      block.w_v = gguf_projection(tensors["#{p}.attn_v.weight"])
      block.w_o = gguf_projection(tensors["#{p}.attn_output.weight"])
      qn = tensors["#{p}.attn_q_norm.weight"]
      kn = tensors["#{p}.attn_k_norm.weight"]
      block.q_norm = read_gguf_f32_tensor(qn.file, qn.info)
      block.k_norm = read_gguf_f32_tensor(kn.file, kn.info)
      block.kv_max_context = max_context
      block
    end

    private def self.qwen4_ple(gf : GGUF::File, tensors : Hash(String, Qwen4Tensor), p : String,
                               d : Int32, hc : Int32, ple_ram : PinnedWeights?) : Qwen4Stack::PLE
      a = "qwen4exp"
      table = tensors["per_layer_token_embd.weight"]
      raise "PLE table scale (FP8) is not supported" if tensors.has_key?("per_layer_token_embd.scale")
      head_dim = table.info.shape[0].to_i32
      bs, vs = GGUF::BLOCK_SIZE[table.info.type]
      row_bytes = ((head_dim + vs - 1) // vs).to_i64 * bs
      u64s = ->(k : String) { gf.metadata["#{a}.ple.#{k}"].as(Array(GGUF::MetaValue)).map { |v| v.as(UInt64 | UInt32 | Int32 | Int64).to_u64 } }
      f32 = ->(name : String) { x = tensors[name]; read_gguf_f32_tensor(x.file, x.info) }
      conv = f32.call("#{p}.ple_conv1d.weight")
      ngram = gf.meta_u32("#{a}.ple.ngram_size").not_nil!.to_i32
      kernel = gf.meta_u32("#{a}.ple.conv_kernel").not_nil!.to_i32
      Qwen4Stack::PLE.new(
        gguf_projection(tensors["#{p}.ple_key.weight"]), gguf_projection(tensors["#{p}.ple_value.weight"]),
        f32.call("#{p}.ple_norm_key.weight"), f32.call("#{p}.ple_norm_query.weight"), f32.call("#{p}.ple_norm_conv.weight"),
        conv, kernel, ngram,
        table.file.tensor_ptr(table.info).not_nil!, table.info.type, row_bytes, head_dim,
        gf.meta_u32("#{a}.ple.heads_per_ngram").not_nil!.to_i32, ngram,
        gf.meta_u32("#{a}.ple.eos_token_id").not_nil!.to_i32,
        u64s.call("layer_multipliers"), u64s.call("head_offsets"), u64s.call("head_vocab_sizes"), hc * d, ple_ram)
    end

    # Give every layer a device cache of its routed experts, all of the same share of the free VRAM:
    # all 256 when they fit, otherwise load misses from the mmap or a pinned
    # mirror (GGUFExpertCache). `reserve` is VRAM kept free for the KV cache and workspaces;
    # SHAINET_QWEN4_EXPERT_CACHE_MB caps the experts' share.
    private def self.qwen4_place_experts(layers : Array({MoEFF, Array(Qwen4Tensor)}), n_exp : Int32, reserve : Int64, dflash : Bool)
      return if layers.empty?
      free = CUDA.fully_available? ? (CUDA.memory_info.try(&.[:free]).try(&.to_i64) || 0_i64) : 0_i64
      budget = free - reserve
      if cap = ENV["SHAINET_QWEN4_EXPERT_CACHE_MB"]?.try(&.to_i64?)
        budget = Math.min(budget, cap * 1024 * 1024)
      end
      total = layers.sum { |(_, ts)| ts.sum(&.info.byte_size).to_i64 }
      frac = budget <= 0 ? 0.0 : Math.min(1.0, budget.to_f64 / total)
      min_slots = 16
      cached = 0_i64
      pin_mb = ENV.fetch("SHAINET_QWEN4_EXPERT_RAM_MB", "0").to_i64
      raise ArgumentError.new("SHAINET_QWEN4_EXPERT_RAM_MB must be nonnegative") if pin_mb < 0
      # Same number of pinned experts per layer, including the MTP head. Round
      # down to a whole expert in every layer so we never exceed the budget.
      pin_count = (Math.min(pin_mb * 1024 * 1024, total) // (total // n_exp)).to_i32
      device_route = ENV.fetch("SHAINET_QWEN4_DEVICE_ROUTING", "1") != "0"
      reuse = dflash && device_route && ENV.fetch("SHAINET_QWEN4_EXPERT_REUSE", "1") != "0"
      routed = 0
      @@qwen4_caches.clear
      layers.each do |(moe, ts)|
        slots = (frac * n_exp).floor.to_i.clamp(min_slots, n_exp)
        parts = ts.map do |x|
          GGUFExpertCache::Part.new(x.info.shape[0].to_i32, x.info.shape[1].to_i32, x.info.type,
            x.file.tensor_ptr(x.info).not_nil!, x.info.byte_size // n_exp.to_u64)
        end
        cache = GGUFExpertCache.new(parts, n_exp, slots, pin_count, reuse: reuse)
        if pin_count > 0 && !cache.full? && cache.pinned_bytes.zero?
          Log.warn { "gguf: could not pin Qwen4 experts; using mmap for remaining layers" }
          pin_count = 0
        end
        cached += cache.device_bytes.to_i64
        n_exp.times do |e|
          ex = moe.experts[e]
          w = Array(QuantizedWeight).new(3) do |i|
            # A full cache never misses, so its experts take the plain views and skip the lookup.
            cache.full? ? cache.view(e, i) : GGUFCachedMatrix.new(cache, e, i, parts[i].rows, parts[i].cols)
          end
          ex.gate_proj = w[0]
          ex.up_proj = w[1]
          ex.down_proj = w[2]
        end
        if device_route && moe.enable_device_routing(cache)
          routed += 1
        else
          cache.use_host_routing!
        end
        @@qwen4_caches << cache
      end
      Log.info do
        "gguf: qwen4exp experts: #{cached // (1024 * 1024)} of #{total // (1024 * 1024)} MB cached on the device " \
        "(#{(100.0 * cached / total).round(1)}%, #{(frac * n_exp).floor.to_i.clamp(min_slots, n_exp)} of #{n_exp} per layer), " \
        "#{@@qwen4_caches.sum(&.pinned_bytes) // (1024 * 1024)} MiB pinned in RAM, " \
        "#{routed}/#{layers.size} layers with device routing, #{@@qwen4_caches.count(&.reuse?)} with prompt seeding"
      end
    end

    # Rows per prefill slice. Every slice copies each uncached expert it routes to once, whatever its
    # length, so a long slice spends the copies over more tokens: on a 3200-token prompt 2048 rows
    # took 14.0 s against 20.1 s at 1024.
    PREFILL_CHUNK = 2048

    @@qwen4_caches = [] of GGUFExpertCache
    @@qwen4_mtp : Qwen4MTP? = nil

    # The MTP head load_gguf_qwen4 built from the file's NextN block, for load_gguf_mtp to hand out.
    # Attaching it makes the stack keep its wide residual, which the head reads.
    def self.qwen4_mtp_head : Qwen4MTP?
      if head = @@qwen4_mtp
        head.stack.keep_wide = true
      end
      @@qwen4_mtp
    end

    # {hits, misses, streamed} for the last Qwen4 model loaded.
    def self.qwen4_expert_cache_stats : {UInt64, UInt64, UInt64}
      {@@qwen4_caches.sum(&.hits), @@qwen4_caches.sum(&.misses), @@qwen4_caches.sum(&.streamed)}
    end

    # Weight payload only: excludes initial seeding, prefill staging and bus
    # overhead. Different layers can use different quantization formats.
    def self.qwen4_expert_fill_bytes : UInt64
      @@qwen4_caches.sum { |cache| cache.misses * (cache.device_bytes // cache.n_slots) }
    end
  end
end
