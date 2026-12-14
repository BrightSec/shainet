require "./spec_helper"

private def pattern(rows, cols, seed)
  m = SHAInet::SimpleMatrix.new(rows, cols)
  rows.times { |i| cols.times { |j| m[i, j] = Math.sin(seed + i * 0.73 + j * 0.31) } }
  m
end

# The old i-j-k product: Float64 sum over k in order, one Float32 rounding.
private def reference_mul(a, b)
  out = SHAInet::SimpleMatrix.new(a.rows, b.cols)
  a.rows.times do |i|
    b.cols.times do |j|
      sum = 0.0
      a.cols.times { |k| sum += a[i, k] * b[k, j] }
      out[i, j] = sum
    end
  end
  out
end

private def bits(m : SHAInet::SimpleMatrix)
  m.data.map(&.unsafe_as(UInt32))
end

# Bit-for-bit, except a NaN only has to be a NaN: its sign bit may differ.
private def same_bits_nan_agnostic(got : SHAInet::SimpleMatrix, want : SHAInet::SimpleMatrix)
  got.data.size.should eq(want.data.size)
  got.data.each_with_index do |g, i|
    w = want.data[i]
    if w.nan?
      g.nan?.should be_true
    else
      g.unsafe_as(UInt32).should eq(w.unsafe_as(UInt32))
    end
  end
end

private def build_net(rng)
  net = SHAInet::Network.new(rng)
  net.add_layer(:input, 6)
  net.add_layer(:hidden, 5, SHAInet.relu)
  net.add_layer(:output, 3, SHAInet.identity)
  net.fully_connect
  net
end

describe "CPU fast paths" do
  it "matmul_into!, add_at_b! and mul_bt_into! match the old matrix expressions bit for bit" do
    a = pattern(7, 5, 1.0)
    b = pattern(5, 9, 2.0)
    bits(a * b).should eq(bits(reference_mul(a, b)))

    g = pattern(5, 9, 3.0)
    lg = pattern(7, 9, 4.0)
    expected = g + reference_mul(a.transpose, lg)
    bits(g.add_at_b!(a, lg)).should eq(bits(expected))

    w = pattern(5, 9, 5.0)
    dest = SHAInet::SimpleMatrix.new(7, 5)
    bits(lg.mul_bt_into!(w, dest)).should eq(bits(reference_mul(lg, w.transpose)))
  end

  it "matches the old expressions on Inf and signed zeros (NaN results only as NaN)" do
    inf = Float32::INFINITY
    # Rows give Inf/-Inf/NaN (Inf * 0), signed zeros, and finite and subnormal values.
    a = SHAInet::SimpleMatrix.new(4, 3)
    [inf, 1, 0, -0.0, -0.0, -0.0, 1, -inf, 2, 1.5, -2.25, 1e-40].each_with_index { |v, k| a.data[k] = v.to_f32 }
    b = SHAInet::SimpleMatrix.new(3, 4)
    [1, 0, -1, 2, 2, 3, 1, -1, 0.5, -0.0, 1, 1].each_with_index { |v, k| b.data[k] = v.to_f32 }
    want = reference_mul(a, b)
    same_bits_nan_agnostic(a * b, want)
    want.data.any?(&.nan?).should be_true
    want.data.any?(&.infinite?).should be_true
    want.data.any? { |v| v.finite? && v != 0 }.should be_true
    want.data.any? { |v| v == 0 }.should be_true

    lg = SHAInet::SimpleMatrix.new(4, 4)
    [1, -inf, 0, 2, -0.0, 0.5, 1, 0, 3, 1, -1, inf, 0.25, -0.0, 2, 1].each_with_index { |v, k| lg.data[k] = v.to_f32 }
    g = SHAInet::SimpleMatrix.new(3, 4)
    [0.5, -0.0, inf, 1, 0, 2, -1, 0.0, 1, 1, 1, -inf].each_with_index { |v, k| g.data[k] = v.to_f32 }
    expected = g.clone + reference_mul(a.transpose, lg)
    same_bits_nan_agnostic(g.add_at_b!(a, lg), expected)

    dest = SHAInet::SimpleMatrix.new(4, 3)
    same_bits_nan_agnostic(lg.mul_bt_into!(b, dest), reference_mul(lg, b.transpose))
  end

  it "hands run callers a copy, not the reused layer buffer" do
    net = build_net(Random.new(1))
    first = net.run(SHAInet::SimpleMatrix.from_a([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]), stealth: true)
    kept = first.data.dup
    net.run(SHAInet::SimpleMatrix.from_a([[0.9, -0.2, 0.3, 0.0, 0.5, -0.6]]), stealth: true)
    first.data.map(&.unsafe_as(UInt32)).should eq(kept.map(&.unsafe_as(UInt32)))
  end

  it "makes init and the training shuffle reproducible with an rng" do
    data = Array.new(12) { |i| [Array.new(6) { |j| ((i * 7 + j) % 5) / 5.0 }, Array.new(3) { |j| ((i + j) % 2).to_f64 }] }
    nets = [build_net(Random.new(42)), build_net(Random.new(42)), build_net(Random.new(43))]
    nets.each do |net|
      net.train(data: data, training_type: :adam, cost_function: :mse, epochs: 3,
        mini_batch_size: 4, log_each: 1_000_000, error_threshold: -1.0)
    end
    weights = nets.map { |n| n.output_layers.first.weights.as(SHAInet::SimpleMatrix).data }
    weights[0].map(&.unsafe_as(UInt32)).should eq(weights[1].map(&.unsafe_as(UInt32)))
    weights[0].map(&.unsafe_as(UInt32)).should_not eq(weights[2].map(&.unsafe_as(UInt32)))
  end

  it "still raises OverflowError when a fit diverges (checked once per batch)" do
    # Forward stays in Float32 range (~1e20); the weight gradient (~1e39) does not.
    data = Array.new(4) { [Array.new(6, 1e21), [0.0, 0.0, 0.0]] }
    [:sgdm, :adam].each do |opt|
      net = build_net(Random.new(1))
      expect_raises(OverflowError) do
        net.train(data: data, training_type: opt, cost_function: :mse, epochs: 1,
          mini_batch_size: 4, log_each: 1_000_000, error_threshold: -1.0)
      end
    end
  end

  it "raises on a gradient overflow before any optimizer step, keeping the last good weights" do
    data = Array.new(4) { [Array.new(6, 1e21), [0.0, 0.0, 0.0]] }
    [:sgdm, :adam].each do |opt|
      net = build_net(Random.new(1))
      layers = (net.hidden_layers + net.output_layers).map(&.as(SHAInet::MatrixLayer))
      before = layers.map { |l| [bits(l.weights.as(SHAInet::SimpleMatrix)), bits(l.biases.as(SHAInet::SimpleMatrix))] }
      expect_raises(OverflowError, /gradient/) do
        net.train(data: data, training_type: opt, cost_function: :mse, epochs: 1,
          mini_batch_size: 4, log_each: 1_000_000, error_threshold: -1.0)
      end
      after = layers.map { |l| [bits(l.weights.as(SHAInet::SimpleMatrix)), bits(l.biases.as(SHAInet::SimpleMatrix))] }
      after.should eq(before)
    end
  end

  it "an overflow only in the output layer's gradients leaves every layer's weights untouched" do
    # Hidden biases of 1e10 and targets of 1e30: the output layer's g_w (h * delta,
    # ~1e40) overflows, while every hidden gradient (x * delta-sized values) stays finite.
    data = Array.new(4) { [Array.new(6, 1.0), Array.new(3, 1e30)] }
    [:sgdm, :adam].each do |opt|
      net = build_net(Random.new(1))
      layers = (net.hidden_layers + net.output_layers).map(&.as(SHAInet::MatrixLayer))
      b = layers.first.biases.as(SHAInet::SimpleMatrix)
      b.cols.times { |j| b[0, j] = 1e10 }
      before = layers.map { |l| [bits(l.weights.as(SHAInet::SimpleMatrix)), bits(l.biases.as(SHAInet::SimpleMatrix))] }
      expect_raises(OverflowError, /gradient/) do
        net.train(data: data, training_type: opt, cost_function: :mse, epochs: 1,
          mini_batch_size: 4, log_each: 1_000_000, error_threshold: -1.0)
      end
      after = layers.map { |l| [bits(l.weights.as(SHAInet::SimpleMatrix)), bits(l.biases.as(SHAInet::SimpleMatrix))] }
      after.should eq(before)
      # The case really is output-only: the hidden layer's gradients are finite.
      hidden = layers.first
      {hidden.g_w, hidden.g_b}.each { |g| g.as(SHAInet::SimpleMatrix).data.all?(&.finite?).should be_true }
      layers.last.g_w.as(SHAInet::SimpleMatrix).data.all?(&.finite?).should be_false
    end
  end

  it "backward_params_only accumulates the same gradients as backward" do
    nets = [build_net(Random.new(5)), build_net(Random.new(5))]
    x = SHAInet::SimpleMatrix.from_a([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    grads = nets.map_with_index do |net, i|
      layer = net.hidden_layers.first.as(SHAInet::MatrixLayer)
      layer.zero_gradients
      layer.forward(x)
      g = SHAInet::SimpleMatrix.from_a([[0.5, -1.0, 0.25, 2.0, -0.75]])
      i == 0 ? layer.backward(g) : layer.backward_params_only(g)
      [bits(layer.g_w.as(SHAInet::SimpleMatrix)), bits(layer.g_b.as(SHAInet::SimpleMatrix))]
    end
    grads[1].should eq(grads[0])
    grads[0][0].any? { |b| b != 0 }.should be_true
  end
end
