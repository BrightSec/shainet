module SHAInet
  # One token performs several delta-rule writes to a rectangular [key, value]
  # state. Decay applies only to the first write; the query reads the last.
  class GatedDeltaProduct
    record Weights, q : GGUFHostMatrix, k : GGUFHostMatrix, v : GGUFHostMatrix,
      z : GGUFHostMatrix, alpha : GGUFHostMatrix, beta : GGUFHostMatrix,
      output : GGUFHostMatrix, a : Array(Float32), dt : Array(Float32),
      conv : ShortConv, norm : Array(Float32)

    record State, memory : SimpleMatrix, history : SimpleMatrix do
      def bytes : Int64
        (memory.data.size.to_i64 + history.data.size) * sizeof(Float32)
      end
    end

    getter state : State
    @device_memory : CudaMatrix?
    @device_history : CudaMatrix?
    @key_width : Int32
    @value_width : Int32
    @heads : Int32
    @writes : Int32
    @scale : Float32

    def initialize(@w : Weights, @groups : Int32, @eps : Float32)
      @heads = @w.a.size
      @key_width = @w.q.cols // @groups
      @value_width = @w.output.rows // @heads
      @writes = @w.k.cols // @w.q.cols
      @scale = (1.0 / Math.sqrt(@key_width)).to_f32
      @state = new_state
    end

    private def new_state
      State.new(SimpleMatrix.new(@heads * @key_width, @value_width), @w.conv.new_state)
    end

    def clear!
      @device_memory.try(&.zero!)
      @device_history.try(&.zero!)
      @state.memory.data.fill(0_f32)
      @state.history.data.fill(0_f32)
    end

    def snapshot : State
      if memory = @device_memory
        return State.new(memory.to_simple, @device_history.not_nil!.to_simple)
      end
      State.new(@state.memory.clone, @state.history.clone)
    end

    def restore!(saved : State)
      unless @state.memory.data.size == saved.memory.data.size && @state.history.data.size == saved.history.data.size
        raise ArgumentError.new("invalid GDP state shape")
      end
      @state.memory.data.to_unsafe.copy_from(saved.memory.data.to_unsafe, @state.memory.data.size)
      @state.history.data.to_unsafe.copy_from(saved.history.data.to_unsafe, @state.history.data.size)
      if memory = @device_memory
        restore_device(memory, saved.memory)
        restore_device(@device_history.not_nil!, saved.history)
      end
    end

    private def restore_device(dst, src)
      dst.raw_data.to_unsafe.copy_from(src.data.to_unsafe, src.data.size)
      dst.mark_host_modified!
      dst.sync_to_device!("dory_restore")
    end

    def forward_device(device : DoryDevice, x : CudaMatrix, result : CudaMatrix)
      memory = @device_memory ||= @state.memory.to_cuda
      history = @device_history ||= @state.history.to_cuda
      conv = device.buffer(:conv, x.rows, @w.conv.channels)
      gated = device.buffer(:gated, x.rows, @w.output.rows)
      CUDA.dory_gdp(gated.device_ptr.not_nil!, memory.device_ptr.not_nil!, history.device_ptr.not_nil!,
        conv.device_ptr.not_nil!, device.constant(@w.conv.weight),
        device.project(:v, @w.v, x).device_ptr.not_nil!, device.project(:k, @w.k, x).device_ptr.not_nil!,
        device.project(:q, @w.q, x).device_ptr.not_nil!, device.project(:z, @w.z, x).device_ptr.not_nil!,
        device.project(:alpha, @w.alpha, x).device_ptr.not_nil!, device.project(:beta, @w.beta, x).device_ptr.not_nil!,
        device.constant(@w.a), device.constant(@w.dt), device.constant(@w.norm),
        x.rows, @heads, @groups, @key_width, @value_width, @writes, @w.conv.kernel, @eps)
      memory.mark_device_dirty!
      history.mark_device_dirty!
      gated.mark_device_dirty!
      device.weight(@w.output).gemv_into(gated, result)
    end

    def forward(x : SimpleMatrix, cached : Bool) : SimpleMatrix
      state = cached ? @state : new_state
      mixed = SimpleMatrix.new(x.rows, @w.conv.channels)
      mixed.set_cols!(0, @w.v.gemv(x))
      mixed.set_cols!(@w.v.cols, @w.k.gemv(x))
      mixed.set_cols!(@w.v.cols + @w.k.cols, @w.q.gemv(x))
      conv, history = @w.conv.forward(mixed, state.history)
      @state = State.new(state.memory, history) if cached
      conv.data.map! { |v| v / (1_f32 + Math.exp(-v)) }
      alpha = @w.alpha.gemv(x)
      beta = @w.beta.gemv(x)
      z = @w.z.gemv(x)
      output = SimpleMatrix.new(x.rows, @w.output.rows)
      Profile.measure("dory.gdp_state") do
        cost = x.rows.to_i64 * @writes * @key_width * @value_width * (@heads // @groups) * 4
        CPUKernels.parallel(@groups, cost) do |first, last|
          (first...last).each { |group| update_group!(group, state.memory, conv, alpha, beta, z, output) }
        end
      end
      @w.output.gemv(output)
    end

    # A group owns all heads sharing its K/Q and output RMSNorm. Process
    # tokens in order within the group; groups touch disjoint state and rows.
    private def update_group!(group, state, conv, alpha, beta, z, output)
      heads = @heads // @groups
      width = heads * @value_width
      base = group * width
      output.rows.times do |t|
        row = conv.data.to_unsafe + t * conv.cols
        keys = row + @w.v.cols + group * @key_width
        query = keys + @w.k.cols
        (@writes + 1).times do |j|
          vec = keys + j * @groups * @key_width
          ss = 1e-6_f32
          @key_width.times { |i| ss += vec[i] * vec[i] }
          inv = 1_f32 / Math.sqrt(ss)
          @key_width.times { |i| vec[i] *= inv }
        end
        dst = output.data.to_unsafe + t * output.cols
        heads.times do |head|
          h = group * heads + head
          a = alpha[t, h] + @w.dt[h]
          decay = Math.exp(@w.a[h] * (Math.max(a, 0.0) + Math.log1p(Math.exp(-a.abs)))).to_f32
          memory = state.data.to_unsafe + h * @key_width * @value_width
          part = dst + h * @value_width
          @writes.times do |j|
            key = keys + j * @groups * @key_width
            value = row + (j * @heads + h) * @value_width
            strength = (1.0 / (1.0 + Math.exp(-beta[t, j * @heads + h]))).to_f32
            write!(memory, key, value, part, j.zero? ? decay : 1_f32, strength)
          end
          read!(memory, query, part)
          @value_width.times { |i| part[i] *= @scale }
        end
        ss = 0.0
        (base...base + width).each do |i|
          gate = z.data[t * output.cols + i]
          dst[i] *= gate / (1_f32 + Math.exp(-gate))
          ss += dst[i].to_f64 ** 2
        end
        inv = (1.0 / Math.sqrt(ss / width + @eps)).to_f32
        width.times { |i| dst[base + i] *= inv * @w.norm[base + i] }
      end
    end

    private def read!(memory, key, dst)
      dst.clear(@value_width)
      @key_width.times do |j|
        row = memory + j * @value_width
        @value_width.times { |i| dst[i] += key[j] * row[i] }
      end
    end

    private def write!(memory, key, value, scratch, decay, strength)
      read!(memory, key, scratch)
      @value_width.times { |i| scratch[i] = strength * (value[i] - decay * scratch[i]) }
      @key_width.times do |j|
        row = memory + j * @value_width
        @value_width.times { |i| row[i] = decay * row[i] + key[j] * scratch[i] }
      end
    end
  end
end
