require "./spec_helper"

describe SHAInet::EmbeddingLayer do
  it "rejects invalid IDs before CPU and device gathers and records only current tokens" do
    layer = SHAInet::EmbeddingLayer.new(3, 2)
    expect_raises(IndexError) { layer.embed_cpu([-1]) }
    expect_raises(IndexError) { layer.embed([3]) }
    expect_raises(IndexError) { layer.lookup(-1) }
    layer.embed_cpu([1, 1])
    layer.current_ids.should eq([1, 1])
    layer.embed_cpu([2])
    layer.current_ids.should eq([2])
  end

  it "scatter-adds upstream gradients for repeated IDs" do
    layer = SHAInet::EmbeddingLayer.new(3, 2)
    layer.embed_cpu([1, 1])
    layer.accumulate_gradient(SHAInet::SimpleMatrix.from_a([[2.0, -1.0], [3.0, 4.0]]))
    layer.gradients[1, 0].should be_close(5.0, 1e-5)
    layer.gradients[1, 1].should be_close(3.0, 1e-5)
    layer.gradients[0, 0].should eq(0.0)
    before = layer.embeddings[1, 0]
    layer.apply_gradients(0.1)
    layer.embeddings[1, 0].should be_close(before - 0.5, 1e-5)
  end

  it "returns consistent embeddings" do
    layer = SHAInet::EmbeddingLayer.new(5, 4)
    first = layer.embed(1)
    second = layer.embed(1)
    first.should eq(second)
    activations = Array(Float64).new(layer.l_size) { |i| layer.activations[0, i].to_f64 }
    activations.should eq(first)
  end

  it "updates embeddings during training" do
    # Create a layer directly to test embedding updates
    layer = SHAInet::EmbeddingLayer.new(3, 2)

    # Set some specific values for testing
    layer.embeddings[1, 0] = 0.5
    layer.embeddings[1, 1] = 0.5

    before = layer.lookup(1)
    puts "Before: #{before.inspect}, embeddings at 1: #{layer.embeddings[1, 0]}, #{layer.embeddings[1, 1]}"

    # Simulate embedding and gradient accumulation
    layer.embed(1)

    # Set gradients directly
    layer.gradients[1, 0] = 0.1
    layer.gradients[1, 1] = 0.1

    # Apply gradients with a learning rate
    layer.apply_gradients(0.1)

    after = layer.lookup(1)
    puts "After: #{after.inspect}, embeddings at 1: #{layer.embeddings[1, 0]}, #{layer.embeddings[1, 1]}"

    after.should_not eq(before)
  end
end
