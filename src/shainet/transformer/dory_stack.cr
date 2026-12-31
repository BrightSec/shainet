module SHAInet
  class DoryStack < MatrixLayer
    record Linear, weight : GGUFHostMatrix, bias : SimpleMatrix do
      def call(x : SimpleMatrix)
        weight.gemv(x).add_bias!(bias)
      end
    end

    record MLP, up : GGUFHostMatrix, down : GGUFHostMatrix do
      def forward(x : SimpleMatrix)
        h = up.gemv(x)
        h.data.map! { |v| v > 0 ? v * v : 0_f32 }
        down.gemv(h)
      end
    end

    record Adapter, down : GGUFHostMatrix, up : GGUFHostMatrix, gate : SimpleMatrix
    record Modulation, scale : SimpleMatrix, shift : SimpleMatrix, gate : SimpleMatrix, adapter : Adapter?
    record Layer, norm : RMSNorm, op : MLP | LlamaBlock | GatedDeltaProduct, modulation : Modulation? do
      def forward(x : SimpleMatrix, cached : Bool, start : Int32)
        h = norm.forward(x)
        if c = modulation
          h.mul_row_vector!(c.scale).add_bias!(c.shift)
          if a = c.adapter
            h.add!(a.up.gemv(a.down.gemv(h).mul_row_vector!(a.gate)))
          end
        end
        y = case m = op
            in MLP               then m.forward(h)
            in GatedDeltaProduct then m.forward(h, cached)
            in LlamaBlock
              if cached
                # In last_loop mode each pass sees the committed prefix
                # plus its own rows, replacing this chunk's previous KV.
                m.truncate_cache!(start) if m.cached_length > start
                m.attend_cached(h)
              else
                m.attention_full_cpu(h)
              end
            end
        y.mul_row_vector!(c.gate) if c
        y.add!(x)
      end
    end

    record Entry, norm : RMSNorm, scale : SimpleMatrix, shift : SimpleMatrix, mix : SimpleMatrix? do
      def apply(x, input)
        h = norm.forward(x).mul_row_vector!(scale).add_bias!(shift)
        if v = mix
          input.rows.times do |r|
            input.cols.times { |j| h[r, j] += input[r, j] * v[0, j] }
          end
        end
        h
      end
    end

    record Pass, layers : Array(Layer), entry : Entry?, exit_gate : SimpleMatrix
    record Snapshot, states : Array(GatedDeltaProduct::State), steps : Int32, last_loop : Bool, device : Bool do
      def bytes : Int64
        states.sum(0_i64, &.bytes)
      end
    end

    getter attention_blocks = [] of LlamaBlock
    getter max_context : Int32
    getter? last_loop : Bool
    getter device : DoryDevice?
    @products = [] of GatedDeltaProduct
    @saved : Snapshot?

    def initialize(@input_layers : Array(Layer), @passes : Array(Pass), @output_layers : Array(Layer),
                   @update : Linear, @alpha : Array(Float32), @max_context, @last_loop, @device : DoryDevice? = nil)
      super(@alpha.size, SHAInet.none)
      (@input_layers + @passes.flat_map(&.layers) + @output_layers).each do |layer|
        case op = layer.op
        when LlamaBlock
          @attention_blocks << op unless @attention_blocks.includes?(op)
        when GatedDeltaProduct
          @products << op
        end
      end
      raise ArgumentError.new("Dory2 requires an attention layer") if @attention_blocks.empty?
    end

    def steps : Int32
      @passes.size
    end

    def kv_bytes_per_token : UInt64
      @attention_blocks.sum(0_u64) do |b|
        width = @device ? b.kv_dtype.row_bytes(b.head_dim) : b.host_kv_row_bytes.to_u64
        2_u64 * b.num_kv_heads * width
      end
    end

    def check_context!(rows, cached)
      start = cached ? @attention_blocks.first.cached_length : 0
      unless rows > 0 && rows <= @max_context - start
        raise ArgumentError.new("invalid Dory2 context: #{start} + #{rows}, maximum #{@max_context}")
      end
      if cached && @attention_blocks.any? { |b| b.cached_length != start }
        raise "Dory2 caches out of sync; clear the cache before continuing"
      end
    end

    def forward_sequence(x : SimpleMatrix, cached : Bool) : SimpleMatrix
      start = cached ? @attention_blocks.first.cached_length : 0
      if cached && (device = @device)
        return device.forward(x, start, @input_layers, @passes, @output_layers, @update, @alpha)
      end
      input = @input_layers.reduce(x) { |h, layer| layer.forward(h, cached, start) }
      state = input
      @passes.each do |pass|
        pair = state + input
        h = pass.entry.try(&.apply(pair, input)) || pair
        pass.layers.each { |layer| h = layer.forward(h, cached, start) }
        logits = @update.call(pair)
        h.rows.times do |r|
          h.cols.times do |j|
            beta = @alpha[j] * pass.exit_gate[0, j] / (1.0 + Math.exp(-logits[r, j]))
            h[r, j] = state[r, j] + beta * (h[r, j] - state[r, j])
          end
        end
        state = h
      end
      @output_layers.reduce(state) { |h, layer| layer.forward(h, cached, start) }
    end

    def clear!
      @products.each(&.clear!)
      drop_saved!
    end

    def snapshot
      Snapshot.new(@products.map(&.snapshot), steps, last_loop?, !@device.nil?)
    end

    def compatible?(snap : Snapshot)
      snap.steps == steps && snap.last_loop == last_loop? && snap.device == !@device.nil? && snap.states.size == @products.size &&
        @products.each_with_index.all? do |op, i|
          saved = snap.states[i]
          saved.memory.data.size == op.state.memory.data.size && saved.history.data.size == op.state.history.data.size
        end
    end

    def restore!(snap : Snapshot)
      raise ArgumentError.new("incompatible Dory2 state") unless compatible?(snap)
      @products.each_with_index { |op, i| op.restore!(snap.states[i]) }
    end

    def save!
      @saved = snapshot
    end

    def rewind? : Bool
      saved = @saved || return false
      restore!(saved)
      true
    end

    def drop_saved!
      @saved = nil
    end
  end
end
