module SHAInet
  # Per-model resources. Logical passes share packed weights and scratch,
  # never their GDP memories or convolution windows.
  class DoryDevice
    private NULL = Pointer(Float32).null
    @weights = {} of GGUFHostMatrix => DoryWeight
    @constants = {} of UInt64 => CudaMatrix
    @scratch = DoryWeight::Scratch.new
    @buffers = {} of Symbol => CudaMatrix

    def initialize
      unless CUDA.dory_available? && CUDA.block_device_kernels_available? && CUDA.attention_device_kernels_available? &&
             CUDA.prefill_attn_kernels_available? && LlamaBlock.prefill_attn_device_enabled? && !ENV["SHAINET_CPU_ATTENTION"]?
        raise ArgumentError.new("SHAINET_DORY_DEVICE=1 requires CUDA, Dory2 kernels and device attention")
      end
    end

    def weight(w : GGUFHostMatrix)
      @weights[w] ||= DoryWeight.new(w, @scratch)
    end

    def buffer(role, rows, cols)
      CudaMatrix.scratch(@buffers, role, rows, cols)
    end

    def project(role, w, x)
      weight(w).gemv_into(x, buffer(role, x.rows, w.cols))
    end

    def constant(x : SimpleMatrix)
      constant(x.data)
    end

    def constant(data : Array(Float32))
      buf = @constants[data.object_id] ||= begin
        m = CudaMatrix.new(1, data.size)
        m.raw_data.to_unsafe.copy_from(data.to_unsafe, data.size)
        m.sync_to_device!("dory_constant")
        m
      end
      buf.device_ptr.not_nil!
    end

    private def transform(x, scale = nil, shift = nil, residual = nil, mix = nil)
      CUDA.dory_transform(x.device_ptr.not_nil!, scale ? constant(scale) : NULL, shift ? constant(shift) : NULL,
        residual ? residual.device_ptr.not_nil! : NULL, mix ? constant(mix) : NULL, x.rows, x.cols)
      x.mark_device_dirty!
    end

    private def copy(x, role)
      y = buffer(role, x.rows, x.cols)
      unless CUDA.copy_device_to_device(y.device_ptr.not_nil!, x.device_ptr.not_nil!, x.rows.to_u64 * x.cols * 4) == 0
        raise "Dory2 device copy failed"
      end
      y.mark_device_dirty!
      y
    end

    private def layers!(layers, x, start)
      h = buffer(:norm, x.rows, x.cols)
      branch = buffer(:branch, x.rows, x.cols)
      layers.each do |layer|
        layer.norm.forward_into(x, h)
        if c = layer.modulation
          transform(h, c.scale, c.shift)
          if adapter = c.adapter
            small = project(:adapter, adapter.down, h)
            transform(small, adapter.gate)
            weight(adapter.up).gemv_into(small, branch)
            transform(h, residual: branch)
          end
        end
        case op = layer.op
        in DoryStack::MLP
          up = project(:up, op.up, h)
          transform(up)
          weight(op.down).gemv_into(up, branch)
        in LlamaBlock
          op.truncate_cache!(start) if op.cached_length > start
          raise "Dory2 device attention failed" unless op.attend_cached_device(h, branch)
        in GatedDeltaProduct
          op.forward_device(self, h, branch)
        end
        transform(x, residual: branch, mix: layer.modulation.try(&.gate))
      end
    end

    def forward(emb : SimpleMatrix, start, input_layers, passes, output_layers, update, alpha) : SimpleMatrix
      input = buffer(:input, emb.rows, emb.cols)
      input.raw_data.to_unsafe.copy_from(emb.data.to_unsafe, emb.data.size)
      input.mark_host_modified!
      input.sync_to_device!("dory_input")
      layers!(input_layers, input, start)
      state = copy(input, :state)
      passes.each do |pass|
        pair = copy(state, :pair)
        transform(pair, residual: input)
        logits = project(:update, update.weight, pair)
        if entry = pass.entry
          candidate = buffer(:entry, emb.rows, emb.cols)
          entry.norm.forward_into(pair, candidate)
          transform(candidate, entry.scale, entry.shift, entry.mix ? input : nil, entry.mix)
        else
          candidate = pair
        end
        layers!(pass.layers, candidate, start)
        CUDA.dory_blend(state.device_ptr.not_nil!, candidate.device_ptr.not_nil!, logits.device_ptr.not_nil!,
          constant(update.bias), constant(alpha), constant(pass.exit_gate), state.rows, state.cols)
        state.mark_device_dirty!
      end
      layers!(output_layers, state, start)
      state.to_simple
    end
  end
end
