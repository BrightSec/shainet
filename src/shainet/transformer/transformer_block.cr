require "../basic/matrix_layer"

module SHAInet
  # TransformerBlock implements multi-head self-attention followed by a
  # position-wise feed forward network. LayerNorm and dropout are applied
  # with residual connections around each sub layer.
  class TransformerBlock < MatrixLayer
    getter mha : MultiHeadAttention
    getter ffn : PositionWiseFF
    getter norm1 : LayerNorm
    getter norm2 : LayerNorm
    property positional_encoding : SimpleMatrix | CudaMatrix?
    property drop_percent : Int32
    property? training : Bool = false
    @attn_dropout_mask : SimpleMatrix | CudaMatrix? = nil
    @ff_dropout_mask : SimpleMatrix | CudaMatrix? = nil

    def initialize(d_model : Int32, num_heads : Int32, ff_hidden : Int32,
                   drop_percent : Int32 = 0, *, rng : Random? = nil)
      super(d_model, SHAInet.none, rng: rng)
      @mha = MultiHeadAttention.new(d_model, num_heads, rng: rng)
      @ffn = PositionWiseFF.new(d_model, ff_hidden, rng: rng)
      @norm1 = LayerNorm.new(d_model)
      @norm2 = LayerNorm.new(d_model)
      @positional_encoding = nil
      @drop_percent = drop_percent
    end

    # Convert all internal matrices to GPU
    def to_gpu!
      if CUDA.fully_available?
        @mha.to_gpu!
        @ffn.to_gpu!
        @norm1.to_gpu!
        @norm2.to_gpu!
        if pe = @positional_encoding
          @positional_encoding = pe.is_a?(CudaMatrix) ? pe : pe.to_cuda
        end
        super
      end
    end

    # GPU path - all CudaMatrix operations
    def forward(x : CudaMatrix, pe : CudaMatrix? = nil, mask : CudaMatrix? = nil) : CudaMatrix
      input = if enc = (pe || (@positional_encoding ? @positional_encoding.as(CudaMatrix) : nil))
                # Check dimensions and provide better error message
                if enc.cols != x.cols
                  raise "positional encoding feature dimension mismatch: expected d_model=#{x.cols}, got #{enc.cols}"
                end

                if x.rows <= enc.rows
                  # Slice PE to match sequence length via device memcpy
                  pe_slice = CudaMatrix.new(x.rows, enc.cols)
                  bytes = (x.rows * enc.cols * 4).to_u64
                  CUDA.copy_device_to_device(pe_slice.device_ptr.not_nil!, enc.device_ptr.not_nil!, bytes)
                  pe_slice.mark_device_dirty!
                  x + pe_slice
                else
                  # Sequence longer than available PE - just use input
                  x
                end
              else
                x
              end

      attn = @mha.forward(input, mask)
      @attn_dropout_mask = @training && @drop_percent > 0 ? dropout_branch!(attn) : nil
      attn.add!(input)
      normed = @norm1.forward(attn).as(CudaMatrix)
      ff = @ffn.forward(normed)
      @ff_dropout_mask = @training && @drop_percent > 0 ? dropout_branch!(ff) : nil
      ff.add!(normed)
      @norm2.forward(ff).as(CudaMatrix)
    end

    # CPU path - all SimpleMatrix operations
    def forward(x : SimpleMatrix, pe : SimpleMatrix? = nil, mask : SimpleMatrix? = nil) : SimpleMatrix
      input = if enc = (pe || (@positional_encoding ? @positional_encoding.as(SimpleMatrix) : nil))
                # Check dimensions and provide better error message
                if enc.cols != x.cols
                  raise "positional encoding feature dimension mismatch: expected d_model=#{x.cols}, got #{enc.cols}"
                end

                if x.rows <= enc.rows
                  # Slice PE to match sequence length, then add
                  pe_slice = enc.slice_rows(0, x.rows)
                  x + pe_slice
                else
                  # Sequence longer than available PE - just use input
                  x
                end
              else
                x
              end

      attn = @mha.forward(input, mask)
      @attn_dropout_mask = @training && @drop_percent > 0 ? dropout_branch!(attn) : nil
      attn.add!(input)
      normed = @norm1.forward(attn).as(SimpleMatrix)
      ff = @ffn.forward(normed)
      @ff_dropout_mask = @training && @drop_percent > 0 ? dropout_branch!(ff) : nil
      ff.add!(normed)
      final_result = @norm2.forward(ff)
      final_result.as(SimpleMatrix)
    end

    # GPU path backward - all CudaMatrix operations
    def backward(d_out : CudaMatrix) : CudaMatrix
      d_norm2 = @norm2.backward(d_out)
      d_ff_branch = d_norm2.as(CudaMatrix).clone
      apply_mask!(d_ff_branch, @ff_dropout_mask.as(CudaMatrix)) if @ff_dropout_mask
      d_ff = @ffn.backward(d_ff_branch).as(CudaMatrix)
      d_ff.add!(d_norm2.as(CudaMatrix))
      d_norm1 = @norm1.backward(d_ff).as(CudaMatrix)
      d_attn_branch = d_norm1.clone
      apply_mask!(d_attn_branch, @attn_dropout_mask.as(CudaMatrix)) if @attn_dropout_mask
      d_attn = @mha.backward(d_attn_branch).as(CudaMatrix)
      d_attn.add!(d_norm1.as(CudaMatrix))
      d_attn
    end

    # CPU path backward - all SimpleMatrix operations
    def backward(d_out : SimpleMatrix) : SimpleMatrix
      d_norm2 = @norm2.backward(d_out)
      d_ff_branch = d_norm2.as(SimpleMatrix).clone
      apply_mask!(d_ff_branch, @ff_dropout_mask.as(SimpleMatrix)) if @ff_dropout_mask
      d_ff = @ffn.backward(d_ff_branch).as(SimpleMatrix)
      d_ff.add!(d_norm2.as(SimpleMatrix))
      d_norm1 = @norm1.backward(d_ff)
      d_attn_branch = d_norm1.as(SimpleMatrix).clone
      apply_mask!(d_attn_branch, @attn_dropout_mask.as(SimpleMatrix)) if @attn_dropout_mask
      d_attn = @mha.backward(d_attn_branch).as(SimpleMatrix)
      d_attn.add!(d_norm1.as(SimpleMatrix))
      d_attn
    end

    private def dropout_branch!(branch : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("drop_percent must be between 0 and 100") unless 0 <= @drop_percent <= 100
      scale = @drop_percent == 100 ? 0.0 : 1.0 / (1.0 - @drop_percent / 100.0)
      mask = SimpleMatrix.new(branch.rows, branch.cols)
      branch.rows.times do |r|
        branch.cols.times do |c|
          mask[r, c] = Random.rand < @drop_percent / 100.0 ? 0.0 : scale
          branch[r, c] *= mask[r, c]
        end
      end
      mask
    end

    private def dropout_branch!(branch : CudaMatrix) : CudaMatrix
      mask = dropout_branch!(SimpleMatrix.ones(branch.rows, branch.cols)).to_cuda
      apply_mask!(branch, mask)
      mask
    end

    private def apply_mask!(gradient : SimpleMatrix, mask : SimpleMatrix)
      gradient.rows.times do |r|
        gradient.cols.times { |c| gradient[r, c] *= mask[r, c] }
      end
    end

    private def apply_mask!(gradient : CudaMatrix, mask : CudaMatrix)
      gradient.sync_to_device!("dropout_gradient") unless gradient.device_dirty?
      mask.sync_to_device!("dropout_mask") unless mask.device_dirty?
      CUDA.apply_gradient(gradient.device_ptr.not_nil!, gradient.device_ptr.not_nil!,
        mask.device_ptr.not_nil!, gradient.rows * gradient.cols)
      gradient.mark_device_dirty!
    end

    def apply_gradients(lr : Float64)
      # Determine device type from weights
      if @weights.is_a?(CudaMatrix)
        # GPU path
        @ffn.apply_gradients(lr) # PositionWiseFF uses standard apply_gradients method
        @mha.apply_gradients(lr, CudaMatrix)
      else
        # CPU path
        @ffn.apply_gradients(lr) # PositionWiseFF uses standard apply_gradients method
        @mha.apply_gradients(lr, SimpleMatrix)
      end
      @norm1.apply_gradients(lr)
      @norm2.apply_gradients(lr)
    end

    # Override MatrixLayer's update_weights to prevent conflicts
    # TransformerBlock manages its own weight updates through apply_gradients
    def update_weights(learning_rate : Float64)
      # No-op: weights are updated via apply_gradients in update_transformer_layers
    end

    def zero_gradients
      @ffn.zero_gradients # PositionWiseFF uses standard zero_gradients method
      # Determine device type from weights
      if @weights.is_a?(CudaMatrix)
        # GPU path
        @mha.zero_gradients(CudaMatrix)
      else
        # CPU path
        @mha.zero_gradients(SimpleMatrix)
      end
      @norm1.zero_gradients
      @norm2.zero_gradients
    end
  end

  alias TransformerLayer = TransformerBlock
end
