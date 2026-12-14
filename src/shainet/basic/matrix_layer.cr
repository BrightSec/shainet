require "../math/simple_matrix"
require "../math/cuda_matrix"

module SHAInet
  class MatrixLayer
    # Base layer properties
    getter activation_function : ActivationFunction

    property weights : SimpleMatrix | CudaMatrix
    property biases : SimpleMatrix | CudaMatrix
    property g_w : SimpleMatrix | CudaMatrix
    property g_b : SimpleMatrix | CudaMatrix

    getter l_size : Int32
    getter size : Int32

    # Stored forward pass data for backpropagation
    @input : SimpleMatrix | CudaMatrix?
    @activations : SimpleMatrix | CudaMatrix?
    @sigma_primes : SimpleMatrix | CudaMatrix?
    @forward_workspace : CudaMatrix?
    @grad_workspace : CudaMatrix?

    # Adam optimizer state variables (first and second moment estimates)
    @m_w : SimpleMatrix | CudaMatrix? # First moment estimate for weights
    @m_b : SimpleMatrix | CudaMatrix? # First moment estimate for biases
    @v_w : SimpleMatrix | CudaMatrix? # Second moment estimate for weights
    @v_b : SimpleMatrix | CudaMatrix? # Second moment estimate for biases
    @sgd_w : SimpleMatrix | CudaMatrix?
    @sgd_b : SimpleMatrix | CudaMatrix?

    def initialize(in_size : Int32, @size : Int32)
      @l_size = @size
      @activation_function = SHAInet.sigmoid
      # Use CudaMatrix when CUDA is fully available, otherwise SimpleMatrix
      mat_klass = CUDA.fully_available? ? CudaMatrix : SimpleMatrix
      @weights = mat_klass.new(in_size, @size).random_fill!
      @biases = mat_klass.new(1, @size).random_fill!
      # Gradients start UNALLOCATED (0x0) and are materialized by the first
      # backward pass. Inference never touches them, and they are not small: the
      # 30B's output projection is 2048x151936, so an eagerly allocated g_w costs
      # 1.245 GB of host RAM that pure inference never reads.
      @g_w = SimpleMatrix.zeros(0, 0)
      @g_b = SimpleMatrix.zeros(0, 0)
      @input = nil
      @activations = nil
      @sigma_primes = nil
      @forward_workspace = nil
      @grad_workspace = nil
    end

    # Constructor for compatibility with Layer API
    def initialize(@size : Int32, @activation_function : ActivationFunction = SHAInet.sigmoid, *, rng : Random? = nil)
      @l_size = @size
      # Use CudaMatrix when CUDA is fully available, otherwise SimpleMatrix
      mat_klass = CUDA.fully_available? ? CudaMatrix : SimpleMatrix
      @weights = mat_klass.new(1, @size).random_fill!(rng: rng)
      @biases = mat_klass.new(1, @size).random_fill!(rng: rng)
      @g_w = SimpleMatrix.zeros(0, 0) # materialized by the first backward pass
      @g_b = SimpleMatrix.zeros(0, 0)
      @input = nil
      @activations = nil
      @sigma_primes = nil
      @forward_workspace = nil
      @grad_workspace = nil
    end

    # Constructor with custom activation function
    def initialize(in_size : Int32, @size : Int32, @activation_function : ActivationFunction)
      @l_size = @size
      # Use CudaMatrix when CUDA is fully available, otherwise SimpleMatrix
      mat_klass = CUDA.fully_available? ? CudaMatrix : SimpleMatrix
      @weights = mat_klass.new(in_size, @size).random_fill!
      @biases = mat_klass.new(1, @size).random_fill!
      @g_w = SimpleMatrix.zeros(0, 0) # materialized by the first backward pass
      @g_b = SimpleMatrix.zeros(0, 0)
      @input = nil
      @activations = nil
      @sigma_primes = nil
      @forward_workspace = nil
      @grad_workspace = nil
    end

    # True once the gradient buffers have been materialized, i.e. once a backward
    # pass has run. Pure inference leaves this false and pays nothing for them.
    def gradients_allocated? : Bool
      @g_w.rows == @weights.rows && @g_w.cols == @weights.cols
    end

    # Allocate the gradient buffers to match the current weights and biases.
    # Called at the top of every backward pass; a no-op once allocated. Sizing off
    # @weights rather than the constructor's in_size is what makes this correct
    # after connect_ltl replaces the weights with their real shape.
    def materialize_gradients!
      return if gradients_allocated?
      mat_klass = @weights.is_a?(CudaMatrix) ? CudaMatrix : SimpleMatrix
      @g_w = mat_klass.zeros(@weights.rows, @weights.cols)
      @g_b = mat_klass.zeros(@biases.rows, @biases.cols)
    end

    def inspect
      Log.info { "MatrixLayer(#{@size})" }
    end

    # Convert layer matrices to GPU
    def to_gpu!
      if CUDA.fully_available?
        @weights = @weights.as(SimpleMatrix).to_cuda unless @weights.is_a?(CudaMatrix)
        @biases = @biases.as(SimpleMatrix).to_cuda unless @biases.is_a?(CudaMatrix)
        # Skip unallocated (0x0) gradients: to_cuda on an empty matrix would ask
        # the driver for a zero-byte allocation, which fails.
        if gradients_allocated?
          @g_w = @g_w.as(SimpleMatrix).to_cuda unless @g_w.is_a?(CudaMatrix)
          @g_b = @g_b.as(SimpleMatrix).to_cuda unless @g_b.is_a?(CudaMatrix)
        end
        @input = @input.as(SimpleMatrix).to_cuda if @input && @input.is_a?(SimpleMatrix)
        @activations = @activations.as(SimpleMatrix).to_cuda if @activations && @activations.is_a?(SimpleMatrix)
        @sigma_primes = @sigma_primes.as(SimpleMatrix).to_cuda if @sigma_primes && @sigma_primes.is_a?(SimpleMatrix)
        @sgd_w = @sgd_w.as(SimpleMatrix).to_cuda if @sgd_w && @sgd_w.is_a?(SimpleMatrix)
        @sgd_b = @sgd_b.as(SimpleMatrix).to_cuda if @sgd_b && @sgd_b.is_a?(SimpleMatrix)
      end
    end

    # Convert layer matrices to CPU
    def to_cpu!
      if @weights.is_a?(CudaMatrix)
        @weights = @weights.as(CudaMatrix).to_simple
        @biases = @biases.as(CudaMatrix).to_simple
        # Unallocated gradients are already a host 0x0 placeholder, so there is
        # nothing to bring back.
        @g_w = @g_w.as(CudaMatrix).to_simple if @g_w.is_a?(CudaMatrix)
        @g_b = @g_b.as(CudaMatrix).to_simple if @g_b.is_a?(CudaMatrix)
        @input = @input.as(CudaMatrix).to_simple if @input && @input.is_a?(CudaMatrix)
        @activations = @activations.as(CudaMatrix).to_simple if @activations && @activations.is_a?(CudaMatrix)
        @sigma_primes = @sigma_primes.as(CudaMatrix).to_simple if @sigma_primes && @sigma_primes.is_a?(CudaMatrix)
        @sgd_w = @sgd_w.as(CudaMatrix).to_simple if @sgd_w && @sgd_w.is_a?(CudaMatrix)
        @sgd_b = @sgd_b.as(CudaMatrix).to_simple if @sgd_b && @sgd_b.is_a?(CudaMatrix)
      end
    end

    # GPU path - all CudaMatrix operations
    def forward(input : CudaMatrix) : CudaMatrix
      @input = input

      # Weights and biases should already be CudaMatrix in GPU path
      w = @weights.as(CudaMatrix)
      b = @biases.as(CudaMatrix)

      # Linear transformation using workspace
      fw = CudaMatrix.get_workspace(input.rows, w.cols, "layer_fwd")
      @forward_workspace = fw
      fw.gemm!(input, w)
      fw.add_bias!(b)
      linear_result = fw

      # Apply activation function and store derivatives for backprop
      if @activations && @activations.is_a?(CudaMatrix)
        act = @activations.as(CudaMatrix)
        if act.rows != linear_result.rows || act.cols != linear_result.cols
          CudaMatrix.return_workspace(act)
          @activations = CudaMatrix.get_workspace(linear_result.rows, linear_result.cols, "layer_act")
        end
      else
        CudaMatrix.return_workspace(@activations.as(CudaMatrix)) if @activations && @activations.is_a?(CudaMatrix)
        @activations = CudaMatrix.get_workspace(linear_result.rows, linear_result.cols, "layer_act")
      end
      activations_cuda = @activations.as(CudaMatrix)
      activations_cuda.copy_from!(linear_result)

      if @sigma_primes && @sigma_primes.is_a?(CudaMatrix)
        sp = @sigma_primes.as(CudaMatrix)
        if sp.rows != linear_result.rows || sp.cols != linear_result.cols
          @sigma_primes = CudaMatrix.new(linear_result.rows, linear_result.cols)
        end
      else
        @sigma_primes = CudaMatrix.new(linear_result.rows, linear_result.cols)
      end
      sigma_primes_cuda = @sigma_primes.as(CudaMatrix)

      # Ensure all matrices are synced to GPU
      linear_result.sync_to_device!("matrix_layer_forward") unless linear_result.device_dirty?

      size = linear_result.rows * linear_result.cols

      case @activation_function
      when SHAInet.sigmoid
        CUDA.sigmoid_forward(
          activations_cuda.device_ptr.not_nil!,
          sigma_primes_cuda.device_ptr.not_nil!,
          linear_result.device_ptr.not_nil!,
          size
        )
        # Mark results as dirty on device
        activations_cuda.mark_device_dirty!
        sigma_primes_cuda.mark_device_dirty!
      when SHAInet.none
        # Identity function: input passes through unchanged, derivatives are all 1.0
        CudaMatrix.return_workspace(activations_cuda)
        @activations = linear_result
        # linear_result IS @forward_workspace, and it is now this layer's activations
        # AND this method's return value. Ownership has moved, so drop the workspace
        # handle: otherwise the ensure block below returns it to the pool while the
        # caller is still reading it, the next get_workspace of this shape pops the
        # same buffer and zero!s it, and two owners then race to free it. That was
        # the intermittent SIGSEGV on the training path.
        @forward_workspace = nil
        @sigma_primes = CudaMatrix.ones(linear_result.rows, linear_result.cols)
        @sigma_primes.as(CudaMatrix).mark_device_dirty!
      else
        # For other activation functions, fall back to CPU
        linear_result.rows.times do |i|
          linear_result.cols.times do |j|
            val = linear_result[i, j]
            activation_val, derivative_val = @activation_function.call(val)
            @activations.not_nil![i, j] = activation_val
            @sigma_primes.not_nil![i, j] = derivative_val
          end
        end
      end
      @activations.as(CudaMatrix)
    ensure
      if fw = @forward_workspace
        CudaMatrix.return_workspace(fw)
        @forward_workspace = nil
      end
    end

    # CPU path - all SimpleMatrix operations.
    #
    # The returned matrix is this layer's activation buffer, reused (overwritten)
    # by the next call while the shape holds. Network#run hands callers a copy.
    def forward(input : SimpleMatrix) : SimpleMatrix
      @input = input
      w = @weights.as(SimpleMatrix)
      b = @biases.as(SimpleMatrix)

      act = cpu_buf(@activations, input.rows, w.cols)
      sp = cpu_buf(@sigma_primes, input.rows, w.cols)
      @activations = act
      @sigma_primes = sp

      # Linear transformation: input * weights + bias
      input.matmul_into!(w, act)
      act.add_bias!(b)

      # Activation and its derivative. ReLU and identity are inlined with the same
      # results the Procs give (`value < 0` test, derivative 0 or 1).
      n = act.rows * act.cols
      ap = act.data.to_unsafe
      spp = sp.data.to_unsafe
      f = @activation_function
      if f == SHAInet.relu
        n.times do |k|
          if ap[k] < 0
            ap[k] = 0_f32
            spp[k] = 0_f32
          else
            spp[k] = 1_f32
          end
        end
      elsif f == SHAInet.identity || f == SHAInet.none
        n.times { |k| spp[k] = 1_f32 }
      else
        n.times do |k|
          activation_val, derivative_val = f.call(ap[k].to_f64)
          ap[k] = activation_val.to_f32
          spp[k] = derivative_val.to_f32
        end
      end
      act
    end

    # A host buffer of the given shape: `m` itself when it already fits, else a new one.
    private def cpu_buf(m, rows : Int32, cols : Int32) : SimpleMatrix
      if m.is_a?(SimpleMatrix) && m.rows == rows && m.cols == cols && m.data.size == rows * cols
        m
      else
        SimpleMatrix.new(rows, cols)
      end
    end

    # GPU path backward - all CudaMatrix operations
    def backward(grad : CudaMatrix) : CudaMatrix
      return grad if @input.nil? || @sigma_primes.nil?

      materialize_gradients!
      input = @input.as(CudaMatrix)
      sigma_primes = @sigma_primes.as(CudaMatrix)

      # Apply activation derivative: grad ⊙ σ'
      local_grad = CudaMatrix.get_workspace(grad.rows, grad.cols, "layer_local_grad")
      local_grad.copy_from!(grad)

      # Use GPU kernel for gradient computation
      grad.sync_to_device!("matrix_layer_backward") unless grad.device_dirty?
      sigma_primes.sync_to_device!("matrix_layer_backward") unless sigma_primes.device_dirty?

      size = local_grad.rows * local_grad.cols
      CUDA.apply_gradient(
        local_grad.device_ptr.not_nil!,
        grad.device_ptr.not_nil!,
        sigma_primes.device_ptr.not_nil!,
        size
      )

      local_grad.mark_device_dirty!

      # Accumulate weight gradients: ∂L/∂W += input^T * local_grad
      gw = CudaMatrix.get_workspace(@g_w.rows, @g_w.cols, "layer_grad")
      @grad_workspace = gw
      begin
        gw.gemm!(input.transpose, local_grad)
        @g_w.as(CudaMatrix).add!(gw)
      ensure
        CudaMatrix.return_workspace(gw)
        @grad_workspace = nil
      end

      # Accumulate bias gradients: ∂L/∂b += sum(local_grad, axis=0)
      g_b_cuda = @g_b.as(CudaMatrix)
      local_grad.sync_to_device!("matrix_layer_bias_grad") unless local_grad.device_dirty?
      g_b_cuda.sync_to_device!("matrix_layer_bias_grad") unless g_b_cuda.device_dirty?

      CUDA.accumulate_bias_grad(
        g_b_cuda.device_ptr.not_nil!,
        local_grad.device_ptr.not_nil!,
        local_grad.rows,
        local_grad.cols
      )

      g_b_cuda.mark_device_dirty!

      # Return gradient for previous layer: local_grad * W^T
      grad_input = CudaMatrix.get_workspace(local_grad.rows, @weights.rows, "layer_prev_grad")
      grad_input.gemm!(local_grad, @weights.as(CudaMatrix).transpose)

      grad_input
    ensure
      CudaMatrix.return_workspace(local_grad) if local_grad
    end

    @local_grad_ws : SimpleMatrix?
    @grad_in_ws : SimpleMatrix?
    @wt_ws : SimpleMatrix?

    # CPU path backward - all SimpleMatrix operations. Reuses its buffers once they
    # exist and makes no transposed copy of W for one-row batches. The returned
    # gradient is a buffer overwritten by the next call.
    def backward(grad : SimpleMatrix) : SimpleMatrix
      return grad unless lg = accumulate_param_gradients(grad)
      w = @weights.as(SimpleMatrix)

      # Gradient for the previous layer: local_grad * W^T. A multi-row batch goes
      # through a reused W^T buffer so the row-major kernel vectorises; one row uses
      # the dot-product form, where the transpose would cost more than it saves.
      # Both sum in the same order as before.
      gi = cpu_buf(@grad_in_ws, lg.rows, w.rows)
      @grad_in_ws = gi
      if lg.rows >= 4
        wt = cpu_buf(@wt_ws, w.cols, w.rows)
        @wt_ws = wt
        w.transpose_into!(wt)
        lg.matmul_into!(wt, gi)
      else
        lg.mul_bt_into!(w, gi)
      end
      gi
    end

    # Backward for the first layer of a network: accumulates the weight and bias
    # gradients like `backward` but skips the gradient for the previous layer,
    # which nothing reads.
    def backward_params_only(grad : SimpleMatrix) : Nil
      accumulate_param_gradients(grad)
    end

    # The hot loops convert with the unchecked `to_f32!` (same bits for in-range
    # values, ±Inf where `to_f32` raised OverflowError); `check_gradients_finite!`
    # checks the result once per batch. Returns the local gradient, or nil before a forward.
    private def accumulate_param_gradients(grad : SimpleMatrix) : SimpleMatrix?
      return if @input.nil? || @sigma_primes.nil?

      materialize_gradients!
      input = @input.as(SimpleMatrix)
      sigma_primes = @sigma_primes.as(SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless sigma_primes.rows == grad.rows && sigma_primes.cols == grad.cols

      # Apply activation derivative: grad ⊙ σ'
      lg = cpu_buf(@local_grad_ws, grad.rows, grad.cols)
      @local_grad_ws = lg
      n = grad.rows * grad.cols
      raise ArgumentError.new("size mismatch") unless grad.data.size >= n
      gp = grad.data.to_unsafe
      spp = sigma_primes.data.to_unsafe
      lp = lg.data.to_unsafe
      n.times { |k| lp[k] = (gp[k].to_f64 * spp[k].to_f64).to_f32! }

      # Accumulate weight gradients in place: ∂L/∂W += input^T * local_grad
      @g_w.as(SimpleMatrix).add_at_b!(input, lg)

      # Accumulate bias gradients: ∂L/∂b += sum(local_grad, axis=0)
      g_b = @g_b.as(SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless g_b.data.size >= lg.cols
      gb = g_b.data.to_unsafe
      lg.rows.times do |i|
        row = lp + i * lg.cols
        lg.cols.times { |j| gb[j] = (gb[j].to_f64 + row[j].to_f64).to_f32! }
      end
      lg
    end

    # Update weights using accumulated gradients - supports multiple optimizers
    def update_weights(learning_rate : Float64, training_type : Symbol | String = :sgdm,
                       momentum : Float64 = 0.0,
                       beta1 : Float64 = 0.9, beta2 : Float64 = 0.999,
                       epsilon : Float64 = 1e-8, time_step : Int32 = 1,
                       alpha : Float64 = 0.001, weight_decay : Float64 = 0.0)
      # update_weights is reachable WITHOUT this layer having run backward (the
      # transformer training path does exactly that), so the gradients must be
      # materialized here too, not only in backward. Applying all-zero gradients is
      # the same no-op the eagerly-allocated version performed.
      materialize_gradients!
      case training_type.to_s
      when "sgdm"
        update_weights_sgd(learning_rate, momentum)
      when "adam", "adamw"
        update_weights_adam(alpha, beta1, beta2, epsilon, time_step, weight_decay, training_type.to_s == "adamw")
      when "rprop"
        # Rprop not yet implemented for matrix layers, fall back to SGD
        update_weights_sgd(learning_rate, momentum)
      else
        update_weights_sgd(learning_rate, momentum)
      end
      check_finite! if @weights.is_a?(SimpleMatrix)
    end

    # The CPU training loops convert with the unchecked `to_f32!`, which gives ±Inf
    # where `to_f32` raised OverflowError. `Network` calls this on every layer before
    # any optimizer step, so a diverging fit raises the same error with the last
    # good weights intact.
    def check_gradients_finite! : Nil
      {@g_w, @g_b}.each do |m|
        next unless m.is_a?(SimpleMatrix)
        raise OverflowError.new("non-finite gradient in MatrixLayer (fit diverged)") unless all_finite?(m)
      end
    end

    # After the step: an overflow inside the update itself (Adam moments, weight +
    # step) is left in the state, as a mid-loop raise left partial state before.
    private def check_finite!
      {@weights, @biases, @m_w, @v_w, @m_b, @v_b, @sgd_w, @sgd_b}.each do |m|
        next unless m.is_a?(SimpleMatrix)
        raise OverflowError.new("non-finite value in MatrixLayer training state (fit diverged)") unless all_finite?(m)
      end
    end

    # Max of the exponent bits, branch-free so it vectorises; all ones means Inf or NaN.
    private def all_finite?(m : SimpleMatrix) : Bool
      cnt = Math.min(m.rows * m.cols, m.data.size)
      p = m.data.to_unsafe.as(UInt32*)
      e = 0_u32
      cnt.times { |k| e = Math.max(e, p[k] & 0x7f800000_u32) }
      e != 0x7f800000_u32
    end

    # SGD with momentum weight update
    private def update_weights_sgd(learning_rate : Float64, momentum : Float64 = 0.0)
      if momentum != 0.0
        mat_klass = @weights.is_a?(CudaMatrix) ? CudaMatrix : SimpleMatrix
        @sgd_w ||= mat_klass.zeros(@weights.rows, @weights.cols)
        @sgd_b ||= mat_klass.zeros(@biases.rows, @biases.cols)
        velocity_w = @sgd_w.not_nil!
        velocity_b = @sgd_b.not_nil!
        if @weights.is_a?(CudaMatrix)
          [{velocity_w, @g_w}, {velocity_b, @g_b}].each do |velocity, gradient|
            velocity.rows.times do |r|
              velocity.cols.times do |c|
                velocity[r, c] = momentum * velocity[r, c] + gradient[r, c]
              end
            end
          end
          @weights.as(CudaMatrix).weight_update!(velocity_w.as(CudaMatrix), learning_rate)
          @biases.as(CudaMatrix).weight_update!(velocity_b.as(CudaMatrix), learning_rate)
        else
          momentum_step!(velocity_w.as(SimpleMatrix), @g_w.as(SimpleMatrix), momentum)
          momentum_step!(velocity_b.as(SimpleMatrix), @g_b.as(SimpleMatrix), momentum)
          cpu_step!(@weights.as(SimpleMatrix), velocity_w.as(SimpleMatrix), learning_rate)
          cpu_step!(@biases.as(SimpleMatrix), velocity_b.as(SimpleMatrix), learning_rate)
        end
        return
      end
      if @weights.is_a?(CudaMatrix)
        # GPU path: W := W - lr * ∂L/∂W
        @weights.as(CudaMatrix).weight_update!(@g_w.as(CudaMatrix), learning_rate)
        @biases.as(CudaMatrix).weight_update!(@g_b.as(CudaMatrix), learning_rate)
      else
        # CPU path: W := W - lr * ∂L/∂W, in place
        cpu_step!(@weights.as(SimpleMatrix), @g_w.as(SimpleMatrix), learning_rate)
        cpu_step!(@biases.as(SimpleMatrix), @g_b.as(SimpleMatrix), learning_rate)
      end
    end

    # v := momentum * v + g, in place (same Float64 math and rounding as before).
    private def momentum_step!(v : SimpleMatrix, g : SimpleMatrix, momentum : Float64)
      cnt = v.rows * v.cols
      raise ArgumentError.new("size mismatch") unless v.data.size >= cnt && g.data.size >= cnt
      vp = v.data.to_unsafe
      gp = g.data.to_unsafe
      cnt.times { |k| vp[k] = (momentum * vp[k].to_f64 + gp[k].to_f64).to_f32 }
    end

    # p := p - lr * g, in place, rounded like the old `p - g * lr`
    # (the product goes to Float32 first, then the difference).
    private def cpu_step!(p : SimpleMatrix, g : SimpleMatrix, lr : Float64)
      cnt = p.rows * p.cols
      raise ArgumentError.new("size mismatch") unless p.data.size >= cnt && g.data.size >= cnt
      pp = p.data.to_unsafe
      gp = g.data.to_unsafe
      cnt.times { |k| pp[k] = (pp[k].to_f64 - (gp[k].to_f64 * lr).to_f32.to_f64).to_f32 }
    end

    # Adam optimizer weight update
    private def update_weights_adam(alpha : Float64, beta1 : Float64, beta2 : Float64,
                                    epsilon : Float64, time_step : Int32,
                                    weight_decay : Float64 = 0.0, use_adamw : Bool = false)
      # Initialize Adam state if not already done
      if @m_w.nil?
        if @weights.is_a?(CudaMatrix)
          @m_w = CudaMatrix.zeros(@weights.rows, @weights.cols)
          @m_b = CudaMatrix.zeros(@biases.rows, @biases.cols)
          @v_w = CudaMatrix.zeros(@weights.rows, @weights.cols)
          @v_b = CudaMatrix.zeros(@biases.rows, @biases.cols)
        else
          @m_w = SimpleMatrix.zeros(@weights.rows, @weights.cols)
          @m_b = SimpleMatrix.zeros(@biases.rows, @biases.cols)
          @v_w = SimpleMatrix.zeros(@weights.rows, @weights.cols)
          @v_b = SimpleMatrix.zeros(@biases.rows, @biases.cols)
        end
      end

      # Bias correction terms
      t = [time_step, 1].max
      bias_correction1 = 1.0 - beta1 ** t
      bias_correction2 = 1.0 - beta2 ** t

      if @weights.is_a?(CudaMatrix)
        update_weights_adam_gpu(alpha, beta1, beta2, epsilon, bias_correction1, bias_correction2, weight_decay, use_adamw)
      else
        update_weights_adam_cpu(alpha, beta1, beta2, epsilon, bias_correction1, bias_correction2, weight_decay, use_adamw)
      end
    end

    # GPU path Adam update
    private def update_weights_adam_gpu(alpha : Float64, beta1 : Float64, beta2 : Float64,
                                        epsilon : Float64, bias_correction1 : Float64,
                                        bias_correction2 : Float64, weight_decay : Float64, use_adamw : Bool)
      m_w = @m_w.as(CudaMatrix)
      m_b = @m_b.as(CudaMatrix)
      v_w = @v_w.as(CudaMatrix)
      v_b = @v_b.as(CudaMatrix)
      g_w = @g_w.as(CudaMatrix)
      g_b = @g_b.as(CudaMatrix)
      weights = @weights.as(CudaMatrix)
      biases = @biases.as(CudaMatrix)

      # Sync all matrices to device
      g_w.sync_to_device!("adam_update") unless g_w.device_dirty?
      g_b.sync_to_device!("adam_update") unless g_b.device_dirty?
      m_w.sync_to_device!("adam_update") unless m_w.device_dirty?
      m_b.sync_to_device!("adam_update") unless m_b.device_dirty?
      v_w.sync_to_device!("adam_update") unless v_w.device_dirty?
      v_b.sync_to_device!("adam_update") unless v_b.device_dirty?
      weights.sync_to_device!("adam_update") unless weights.device_dirty?
      biases.sync_to_device!("adam_update") unless biases.device_dirty?

      # CPU fallback for Adam since we don't have a CUDA Adam kernel yet
      # Sync from device, compute on CPU, sync back
      g_w.sync_from_device!("adam_cpu_fallback")
      g_b.sync_from_device!("adam_cpu_fallback")
      m_w.sync_from_device!("adam_cpu_fallback")
      m_b.sync_from_device!("adam_cpu_fallback")
      v_w.sync_from_device!("adam_cpu_fallback")
      v_b.sync_from_device!("adam_cpu_fallback")
      weights.sync_from_device!("adam_cpu_fallback")
      biases.sync_from_device!("adam_cpu_fallback")

      # Update weights using Adam
      weights.rows.times do |i|
        weights.cols.times do |j|
          grad = g_w.unsafe_get(i, j)

          # Update biased first moment estimate
          m = beta1 * m_w.unsafe_get(i, j) + (1.0 - beta1) * grad
          m_w.unsafe_set(i, j, m)

          # Update biased second raw moment estimate
          v = beta2 * v_w.unsafe_get(i, j) + (1.0 - beta2) * grad * grad
          v_w.unsafe_set(i, j, v)

          # Compute bias-corrected first moment estimate
          m_hat = m / bias_correction1

          # Compute bias-corrected second raw moment estimate
          v_hat = v / bias_correction2

          # Update weight
          w = weights.unsafe_get(i, j)
          if use_adamw
            w = w - alpha * (m_hat / (Math.sqrt(v_hat) + epsilon) + weight_decay * w)
          else
            w = w - alpha * m_hat / (Math.sqrt(v_hat) + epsilon)
          end
          weights.unsafe_set(i, j, w)
        end
      end

      # Update biases using Adam
      biases.rows.times do |i|
        biases.cols.times do |j|
          grad = g_b.unsafe_get(i, j)

          m = beta1 * m_b.unsafe_get(i, j) + (1.0 - beta1) * grad
          m_b.unsafe_set(i, j, m)

          v = beta2 * v_b.unsafe_get(i, j) + (1.0 - beta2) * grad * grad
          v_b.unsafe_set(i, j, v)

          m_hat = m / bias_correction1
          v_hat = v / bias_correction2

          b = biases.unsafe_get(i, j)
          if use_adamw
            b = b - alpha * (m_hat / (Math.sqrt(v_hat) + epsilon) + weight_decay * b)
          else
            b = b - alpha * m_hat / (Math.sqrt(v_hat) + epsilon)
          end
          biases.unsafe_set(i, j, b)
        end
      end

      # Sync back to device — mark host modified since unsafe_set doesn't set the flag
      weights.mark_host_modified!
      biases.mark_host_modified!
      m_w.mark_host_modified!
      m_b.mark_host_modified!
      v_w.mark_host_modified!
      v_b.mark_host_modified!
      weights.sync_to_device!("adam_update")
      biases.sync_to_device!("adam_update")
      m_w.sync_to_device!("adam_update")
      m_b.sync_to_device!("adam_update")
      v_w.sync_to_device!("adam_update")
      v_b.sync_to_device!("adam_update")
    end

    # CPU path Adam update: raw pointers, constants hoisted, same expressions
    # (and so the same rounding) as the per-element version. Unchecked `to_f32!`;
    # `update_weights` checks the result.
    private def update_weights_adam_cpu(alpha : Float64, beta1 : Float64, beta2 : Float64,
                                        epsilon : Float64, bias_correction1 : Float64,
                                        bias_correction2 : Float64, weight_decay : Float64, use_adamw : Bool)
      adam_cpu_step!(@weights.as(SimpleMatrix), @g_w.as(SimpleMatrix), @m_w.as(SimpleMatrix), @v_w.as(SimpleMatrix),
        alpha, beta1, beta2, epsilon, bias_correction1, bias_correction2, weight_decay, use_adamw)
      adam_cpu_step!(@biases.as(SimpleMatrix), @g_b.as(SimpleMatrix), @m_b.as(SimpleMatrix), @v_b.as(SimpleMatrix),
        alpha, beta1, beta2, epsilon, bias_correction1, bias_correction2, weight_decay, use_adamw)
    end

    private def adam_cpu_step!(p : SimpleMatrix, g : SimpleMatrix, m_s : SimpleMatrix, v_s : SimpleMatrix,
                               alpha : Float64, beta1 : Float64, beta2 : Float64, epsilon : Float64,
                               bias_correction1 : Float64, bias_correction2 : Float64,
                               weight_decay : Float64, use_adamw : Bool)
      cnt = p.rows * p.cols
      unless g.data.size >= cnt && m_s.data.size >= cnt && v_s.data.size >= cnt && p.data.size >= cnt
        raise ArgumentError.new("size mismatch")
      end
      pp = p.data.to_unsafe
      gp = g.data.to_unsafe
      mp = m_s.data.to_unsafe
      vp = v_s.data.to_unsafe
      one_minus_b1 = 1.0 - beta1
      one_minus_b2 = 1.0 - beta2
      cnt.times do |k|
        grad = gp[k].to_f64
        # Biased first and second moment estimates (stored as Float32, used as Float64)
        m = beta1 * mp[k].to_f64 + one_minus_b1 * grad
        v = beta2 * vp[k].to_f64 + one_minus_b2 * grad * grad
        mp[k] = m.to_f32!
        vp[k] = v.to_f32!
        m_hat = m / bias_correction1
        v_hat = v / bias_correction2
        w = pp[k].to_f64
        w = if use_adamw
              w - alpha * (m_hat / (Math.sqrt(v_hat) + epsilon) + weight_decay * w)
            else
              w - alpha * m_hat / (Math.sqrt(v_hat) + epsilon)
            end
        pp[k] = w.to_f32!
      end
    end

    # Reset gradients to zero
    def zero_gradients
      # Use GPU kernel for zeroing when CUDA is fully available
      if CUDA.fully_available? && @g_w.is_a?(CudaMatrix) && @g_b.is_a?(CudaMatrix)
        g_w_cuda = @g_w.as(CudaMatrix)
        g_b_cuda = @g_b.as(CudaMatrix)

        # Zero weight gradients
        w_size = @g_w.rows * @g_w.cols
        CUDA.zero_matrix(g_w_cuda.device_ptr.not_nil!, w_size)
        g_w_cuda.mark_device_dirty!

        # Zero bias gradients
        b_size = @g_b.rows * @g_b.cols
        CUDA.zero_matrix(g_b_cuda.device_ptr.not_nil!, b_size)
        g_b_cuda.mark_device_dirty!
      else
        # CPU: zero in place
        if (gw = @g_w).is_a?(SimpleMatrix) && (gb = @g_b).is_a?(SimpleMatrix)
          gw.data.fill(0_f32)
          gb.data.fill(0_f32)
        else
          @g_w = SimpleMatrix.zeros(@g_w.rows, @g_w.cols)
          @g_b = SimpleMatrix.zeros(@g_b.rows, @g_b.cols)
        end
      end
    end

    # Getter for activations (for testing and debugging)
    def activations
      @activations.not_nil!
    end
  end
end
