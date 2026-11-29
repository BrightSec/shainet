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
    def initialize(@size : Int32, @activation_function : ActivationFunction = SHAInet.sigmoid)
      @l_size = @size
      # Use CudaMatrix when CUDA is fully available, otherwise SimpleMatrix
      mat_klass = CUDA.fully_available? ? CudaMatrix : SimpleMatrix
      @weights = mat_klass.new(1, @size).random_fill!
      @biases = mat_klass.new(1, @size).random_fill!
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

    # CPU path - all SimpleMatrix operations
    def forward(input : SimpleMatrix) : SimpleMatrix
      @input = input

      # Weights and biases should already be SimpleMatrix in CPU path
      w = @weights.as(SimpleMatrix)
      b = @biases.as(SimpleMatrix)

      # Linear transformation: input * weights + bias
      linear_result = input * w
      linear_result.add_bias!(b)

      # Apply activation function and store derivatives for backprop
      @activations = linear_result.clone
      @sigma_primes = SimpleMatrix.new(linear_result.rows, linear_result.cols)

      # CPU activation computation
      linear_result.rows.times do |i|
        linear_result.cols.times do |j|
          val = linear_result[i, j]
          activation_val, derivative_val = @activation_function.call(val)
          @activations.not_nil![i, j] = activation_val
          @sigma_primes.not_nil![i, j] = derivative_val
        end
      end

      @activations.as(SimpleMatrix)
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

    # CPU path backward - all SimpleMatrix operations
    def backward(grad : SimpleMatrix) : SimpleMatrix
      return grad if @input.nil? || @sigma_primes.nil?

      materialize_gradients!
      input = @input.as(SimpleMatrix)
      sigma_primes = @sigma_primes.as(SimpleMatrix)

      # Apply activation derivative: grad ⊙ σ'
      local_grad = grad.clone

      # CPU gradient computation
      local_grad.rows.times do |i|
        local_grad.cols.times do |j|
          local_grad[i, j] = grad[i, j] * sigma_primes[i, j]
        end
      end

      # Accumulate weight gradients: ∂L/∂W += input^T * local_grad
      @g_w = @g_w.as(SimpleMatrix) + input.transpose * local_grad

      # Accumulate bias gradients: ∂L/∂b += sum(local_grad, axis=0)
      local_grad.rows.times do |i|
        local_grad.cols.times do |j|
          @g_b[0, j] += local_grad[i, j]
        end
      end

      # Return gradient for previous layer: local_grad * W^T
      local_grad * @weights.as(SimpleMatrix).transpose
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
    end

    # SGD with momentum weight update
    private def update_weights_sgd(learning_rate : Float64, momentum : Float64 = 0.0)
      if momentum != 0.0
        mat_klass = @weights.is_a?(CudaMatrix) ? CudaMatrix : SimpleMatrix
        @sgd_w ||= mat_klass.zeros(@weights.rows, @weights.cols)
        @sgd_b ||= mat_klass.zeros(@biases.rows, @biases.cols)
        velocity_w = @sgd_w.not_nil!
        velocity_b = @sgd_b.not_nil!
        [{velocity_w, @g_w}, {velocity_b, @g_b}].each do |velocity, gradient|
          velocity.rows.times do |r|
            velocity.cols.times do |c|
              velocity[r, c] = momentum * velocity[r, c] + gradient[r, c]
            end
          end
        end
        if @weights.is_a?(CudaMatrix)
          @weights.as(CudaMatrix).weight_update!(velocity_w.as(CudaMatrix), learning_rate)
          @biases.as(CudaMatrix).weight_update!(velocity_b.as(CudaMatrix), learning_rate)
        else
          @weights = @weights.as(SimpleMatrix) - velocity_w.as(SimpleMatrix) * learning_rate
          @biases = @biases.as(SimpleMatrix) - velocity_b.as(SimpleMatrix) * learning_rate
        end
        return
      end
      if @weights.is_a?(CudaMatrix)
        # GPU path: W := W - lr * ∂L/∂W
        @weights.as(CudaMatrix).weight_update!(@g_w.as(CudaMatrix), learning_rate)
        @biases.as(CudaMatrix).weight_update!(@g_b.as(CudaMatrix), learning_rate)
      else
        # CPU path: W := W - lr * ∂L/∂W
        @weights = @weights.as(SimpleMatrix) - @g_w.as(SimpleMatrix) * learning_rate
        @biases = @biases.as(SimpleMatrix) - @g_b.as(SimpleMatrix) * learning_rate
      end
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

    # CPU path Adam update
    private def update_weights_adam_cpu(alpha : Float64, beta1 : Float64, beta2 : Float64,
                                        epsilon : Float64, bias_correction1 : Float64,
                                        bias_correction2 : Float64, weight_decay : Float64, use_adamw : Bool)
      m_w = @m_w.as(SimpleMatrix)
      m_b = @m_b.as(SimpleMatrix)
      v_w = @v_w.as(SimpleMatrix)
      v_b = @v_b.as(SimpleMatrix)
      g_w = @g_w.as(SimpleMatrix)
      g_b = @g_b.as(SimpleMatrix)
      weights = @weights.as(SimpleMatrix)
      biases = @biases.as(SimpleMatrix)

      # Update weights using Adam
      weights.rows.times do |i|
        weights.cols.times do |j|
          grad = g_w[i, j]

          # Update biased first moment estimate
          m = beta1 * m_w[i, j] + (1.0 - beta1) * grad
          m_w[i, j] = m

          # Update biased second raw moment estimate
          v = beta2 * v_w[i, j] + (1.0 - beta2) * grad * grad
          v_w[i, j] = v

          # Compute bias-corrected first moment estimate
          m_hat = m / bias_correction1

          # Compute bias-corrected second raw moment estimate
          v_hat = v / bias_correction2

          # Update weight
          w = weights[i, j]
          if use_adamw
            w = w - alpha * (m_hat / (Math.sqrt(v_hat) + epsilon) + weight_decay * w)
          else
            w = w - alpha * m_hat / (Math.sqrt(v_hat) + epsilon)
          end
          weights[i, j] = w
        end
      end

      # Update biases using Adam
      biases.rows.times do |i|
        biases.cols.times do |j|
          grad = g_b[i, j]

          m = beta1 * m_b[i, j] + (1.0 - beta1) * grad
          m_b[i, j] = m

          v = beta2 * v_b[i, j] + (1.0 - beta2) * grad * grad
          v_b[i, j] = v

          m_hat = m / bias_correction1
          v_hat = v / bias_correction2

          b = biases[i, j]
          if use_adamw
            b = b - alpha * (m_hat / (Math.sqrt(v_hat) + epsilon) + weight_decay * b)
          else
            b = b - alpha * m_hat / (Math.sqrt(v_hat) + epsilon)
          end
          biases[i, j] = b
        end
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
        # CPU fallback - create new zero matrices
        @g_w = SimpleMatrix.zeros(@g_w.rows, @g_w.cols)
        @g_b = SimpleMatrix.zeros(@g_b.rows, @g_b.cols)
      end
    end

    # Getter for activations (for testing and debugging)
    def activations
      @activations.not_nil!
    end
  end
end
