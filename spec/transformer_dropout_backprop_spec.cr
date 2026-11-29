require "./spec_helper"

describe SHAInet::TransformerLayer do
  it "masks dropout branches in backward and disables dropout for inference" do
    layer = SHAInet::TransformerLayer.new(4, 2, 8, drop_percent: 100)
    input = SHAInet::SimpleMatrix.from_a([[0.1, 0.2, -0.4, 0.8], [-0.7, 0.2, 0.3, 0.1]])
    gradient = SHAInet::SimpleMatrix.from_a([[1.0, -2.0, 3.0, -4.0], [0.0, 1.0, 0.0, 1.0]])
    if SHAInet::CUDA.fully_available?
      input = input.to_cuda
      gradient = gradient.to_cuda
    end
    layer.training = true
    layer.forward(input)
    layer.backward(gradient)
    layer.ffn.g_w1.to_a.flatten.sum(&.abs).should be_close(0.0, 1e-6)
    layer.training = false
    layer.forward(input).to_a.should eq(layer.forward(input).to_a)
  end
end
