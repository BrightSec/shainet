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
    (a * b).data.should eq(reference_mul(a, b).data)

    g = pattern(5, 9, 3.0)
    lg = pattern(7, 9, 4.0)
    expected = g + reference_mul(a.transpose, lg)
    g.add_at_b!(a, lg).data.should eq(expected.data)

    w = pattern(5, 9, 5.0)
    dest = SHAInet::SimpleMatrix.new(7, 5)
    lg.mul_bt_into!(w, dest).data.should eq(reference_mul(lg, w.transpose).data)
  end

  it "hands run callers a copy, not the reused layer buffer" do
    net = build_net(Random.new(1))
    first = net.run(SHAInet::SimpleMatrix.from_a([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]), stealth: true)
    kept = first.data.dup
    net.run(SHAInet::SimpleMatrix.from_a([[0.9, -0.2, 0.3, 0.0, 0.5, -0.6]]), stealth: true)
    first.data.should eq(kept)
  end

  it "makes init and the training shuffle reproducible with an rng" do
    data = Array.new(12) { |i| [Array.new(6) { |j| ((i * 7 + j) % 5) / 5.0 }, Array.new(3) { |j| ((i + j) % 2).to_f64 }] }
    nets = [build_net(Random.new(42)), build_net(Random.new(42)), build_net(Random.new(43))]
    nets.each do |net|
      net.train(data: data, training_type: :adam, cost_function: :mse, epochs: 3,
        mini_batch_size: 4, log_each: 1_000_000, error_threshold: -1.0)
    end
    weights = nets.map { |n| n.output_layers.first.weights.as(SHAInet::SimpleMatrix).data }
    weights[0].should eq(weights[1])
    weights[0].should_not eq(weights[2])
  end
end
