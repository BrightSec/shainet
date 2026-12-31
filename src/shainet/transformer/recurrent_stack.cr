module SHAInet
  # Depth recurrence is not time recurrence. Every pass consumes the same
  # token positions, but attends to its own history of those positions.
  class RecurrentStack < MatrixLayer
    include QuantizedProjection

    class Layer
      getter attention : Array(LlamaBlock)
      getter attn_out : RMSNorm
      getter ffn_out : RMSNorm

      def initialize(block : LlamaBlock, @attn_out, @ffn_out, steps : Int32)
        @attention = Array.new(steps) { |i| i.zero? ? block : LlamaBlock.new(block) }
      end

      def quantize!(bits : Int32, offload : Bool)
        block = @attention.first
        block.to_gpu!(quantize: true, bits: bits, offload: offload)
        @attn_out.to_gpu!
        @ffn_out.to_gpu!
        # Quantization replaces projection objects. Norms and the FFN are
        # shared objects and were updated in place by to_gpu!.
        @attention.each do |view|
          view.w_q, view.w_k = block.w_q, block.w_k
          view.w_v, view.w_o = block.w_v, block.w_o
        end
      end
    end

    # Ouro selects the first step whose cumulative exit probability crosses
    # the threshold. Later steps must still populate KV for the next token.
    record ExitGate, weights : Array(Float32), bias : Float32, threshold : Float64 do
      def select(states : Array(SimpleMatrix)) : SimpleMatrix
        result = states.last.clone
        result.rows.times do |r|
          remaining = 1.0
          (states.size - 1).times do |i|
            state = states[i]
            logit = bias.to_f64
            weights.each_with_index { |w, j| logit += w * state[r, j] }
            remaining *= 1.0 - 1.0 / (1.0 + Math.exp(-logit))
            if 1.0 - remaining >= threshold
              (result.data.to_unsafe + r * result.cols).copy_from(state.data.to_unsafe + r * state.cols, result.cols)
              break
            end
          end
        end
        result
      end
    end

    getter steps : Int32
    getter max_context : Int32
    getter attention_blocks : Array(LlamaBlock)
    @adapter : (SimpleMatrix | QuantizedWeight)?
    @scratch = {} of Symbol => CudaMatrix

    def initialize(@core : Array(Layer), @norm : RMSNorm, @steps, @max_context,
                   @exit_step : Int32? = nil, @gate : ExitGate? = nil,
                   @prelude = [] of Layer, @coda = [] of Layer, @adapter = nil,
                   @embed_scale : Float64 = 1.0, @init_std : Float64 = 0.0, @seed : UInt64 = 0_u64)
      super(@norm.size, SHAInet.none)
      @attention_blocks = @prelude.map(&.attention.first)
      @steps.times { |i| @core.each { |l| @attention_blocks << l.attention[i] } }
      @coda.each { |l| @attention_blocks << l.attention.first }
    end

    def quantize!(bits : Int32, offload : Bool)
      (@prelude + @core + @coda).each(&.quantize!(bits, offload))
      @norm.to_gpu!
      if adapter = @adapter
        @adapter = to_quant(adapter, bits, offload)
      end
    end

    def kv_bytes_per_token : UInt64
      @attention_blocks.sum(0_u64) { |b| 2_u64 * b.num_kv_heads * b.kv_dtype.row_bytes(b.head_dim) }
    end

    def huginn? : Bool
      !@adapter.nil?
    end

    def check_context!(rows : Int32, cached : Bool)
      start = cached ? @attention_blocks.first.cached_length : 0
      if rows <= 0 || rows > @max_context - start
        raise ArgumentError.new("recurrent context #{start} + #{rows} exceeds #{@max_context} or is empty")
      end
    end

    def forward_sequence(emb : SimpleMatrix, cached : Bool) : SimpleMatrix
      start = cached ? @attention_blocks.first.cached_length : 0
      if cached && @norm.device_capable? && LlamaBlock.block_device_enabled? &&
         LlamaBlock.prefill_attn_device_enabled? && CUDA.prefill_attn_kernels_available? &&
         @attention_blocks.first.block_device_capable?
        return forward_device(emb, start)
      end

      if adapter = @adapter
        input = layers(@prelude, emb * @embed_scale, 0, cached)
        x = initial_state(emb.rows, start)
        pair = SimpleMatrix.new(emb.rows, 2 * @size)
        pair.set_cols!(@size, input)
        @steps.times do |i|
          pair.set_cols!(0, x)
          x = layers(@core, gpu_matmul(pair, adapter), i, cached)
        end
        return @norm.forward(layers(@coda, @norm.forward(x), 0, cached))
      end

      x = emb
      selected = nil
      states = [] of SimpleMatrix
      @steps.times do |i|
        x = @norm.forward(layers(@core, x, i, cached))
        selected = x if @exit_step == i
        states << x if @gate
      end
      selected || @gate.try(&.select(states)) || x
    end

    private def layers(group, x : SimpleMatrix, step, cached)
      group.each do |layer|
        block = layer.attention[step]
        n = block.norm1.forward(x)
        a = cached ? block.attend_cached(n) : block.attention_full_cpu(n)
        # Huginn normalizes the sum; Ouro normalizes the branch before adding.
        x = @adapter ? layer.attn_out.forward(x + a) : x + layer.attn_out.forward(a)
        f = block.ffn.forward(block.norm2.forward(x))
        x = @adapter ? layer.ffn_out.forward(x + f) : x + layer.ffn_out.forward(f)
      end
      x
    end

    # Position-local sampling makes the same latents reproducible after
    # chunking, cache rewind or a snapshot restore without saving RNG state.
    private def initial_state(rows, start)
      state = SimpleMatrix.new(rows, @size)
      return state if @init_std.zero?
      rows.times do |r|
        rng = Random.new(@seed &+ (start + r).to_u64)
        @size.times do |j|
          loop do
            z = Math.sqrt(-2.0 * Math.log(1.0 - rng.rand)) * Math.cos(2.0 * Math::PI * rng.rand)
            next if z.abs > 3.0
            state[r, j] = z * @init_std * @embed_scale
            break
          end
        end
      end
      state
    end

    private def upload(x : SimpleMatrix, role : Symbol)
      buf = CudaMatrix.scratch(@scratch, role, x.rows, @size)
      buf.raw_data.to_unsafe.copy_from(x.data.to_unsafe, x.data.size)
      buf.mark_host_modified!
      buf.sync_to_device!("recurrent_input")
      buf
    end

    private def forward_device(emb, start)
      rows = emb.rows
      temp = CudaMatrix.scratch(@scratch, :pass, rows, @size)
      if adapter = @adapter
        input = upload(emb * @embed_scale, :input)
        layers_device(@prelude, input, 0)
        pair = CudaMatrix.scratch(@scratch, :pair, rows, 2 * @size)
        pair.set_cols!(@size, input)
        x = upload(initial_state(rows, start), :state)
        @steps.times do |i|
          pair.set_cols!(0, x)
          adapter.as(QuantizedWeight).gemv_into(pair, x)
          layers_device(@core, x, i)
        end
        @norm.forward_into(x, temp)
        layers_device(@coda, temp, 0)
        return @norm.forward_into(temp, x).to_simple
      end

      x = upload(emb, :input)
      selected = nil
      states = [] of SimpleMatrix
      @steps.times do |i|
        layers_device(@core, x, i)
        @norm.forward_into(x, temp)
        x, temp = temp, x
        selected = x.to_simple if @exit_step == i
        states << x.to_simple if @gate
      end
      selected || @gate.try(&.select(states)) || x.to_simple
    end

    private def layers_device(group, x, step)
      n = CudaMatrix.scratch(@scratch, :norm, x.rows, @size)
      branch = CudaMatrix.scratch(@scratch, :branch, x.rows, @size)
      group.each do |layer|
        block = layer.attention[step]
        block.norm1.forward_into(x, n)
        raise "recurrent attention unavailable" unless block.attend_cached_device(n, branch)
        residual!(x, branch, layer.attn_out, n)
        block.norm2.forward_into(x, n)
        ffn = block.ffn.as(SwiGLUFF)
        x.rows == 1 ? ffn.forward_device(n, branch) : ffn.forward_device_batch(n, branch)
        residual!(x, branch, layer.ffn_out, n)
      end
    end

    private def residual!(x, branch, norm, tmp)
      if @adapter
        CUDA.add_inplace(branch.device_ptr.not_nil!, x.device_ptr.not_nil!, x.rows * @size)
        branch.mark_device_dirty!
        norm.forward_into(branch, x)
      else
        norm.forward_into(branch, tmp)
        CUDA.add_inplace(x.device_ptr.not_nil!, tmp.device_ptr.not_nil!, x.rows * @size)
        x.mark_device_dirty!
      end
    end
  end
end
