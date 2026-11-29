require "./spec_helper"
require "file_utils"

private def with_qwen_head_checkpoint(&)
  dir = ::File.tempname("hf-head")
  Dir.mkdir_p(dir)
  begin
    ::File.write(File.join(dir, "config.json"), <<-JSON)
      {"model_type":"qwen3_5","vocab_size":32,"hidden_size":32,"intermediate_size":64,
       "num_hidden_layers":0,"num_attention_heads":4,"num_key_value_heads":4,
       "rms_norm_eps":0.000001,"layer_types":[]}
      JSON
    tensors = {
      "model.language_model.embed_tokens.weight" => {32, 32},
      "model.language_model.norm.weight"         => {1, 32},
      "lm_head.weight"                           => {32, 32},
    }
    offset = 0
    header = JSON.build do |j|
      j.object do
        tensors.each do |name, shape|
          bytes = shape[0] * shape[1] * 4
          j.field name do
            j.object do
              j.field "dtype", "F32"
              j.field "shape", shape.to_a
              j.field "data_offsets", [offset, offset + bytes]
            end
          end
          offset += bytes
        end
      end
    end
    File.open(File.join(dir, "model.safetensors"), "w") do |f|
      f.write_bytes(header.bytesize.to_u64, IO::ByteFormat::LittleEndian)
      f << header
      tensors.each_value do |shape|
        (shape[0] * shape[1]).times { |i| f.write_bytes((i % 31 * 0.01).to_f32, IO::ByteFormat::LittleEndian) }
      end
    end
    yield dir
  ensure
    FileUtils.rm_rf(dir)
  end
end

# HFLoader.load dispatches on model_type. The qwen3_5 arm dropped `quantize` and `bits`, so a caller
# asking for Q4 got a full fp32 load: 33.9 GiB resident for a 9B, which the OOM killer ends on a
# 62 GB machine. examples/agent.cr goes through exactly this path, so the omission made the agent
# unusable with the model while every other entry point worked.
#
# Asserted by parsing the method's own signature rather than by loading a 19 GB checkpoint, so it
# runs in CI: what needs pinning is that the arguments are forwarded at all.

describe "HFLoader.load dispatch" do
  it "rejects GPT-2 before attempting to open checkpoint weights" do
    dir = ::File.tempname("hf-unsupported")
    Dir.mkdir_p(dir)
    begin
      ::File.write(::File.join(dir, "config.json"), %({"model_type":"gpt2"}))
      expect_raises(Exception, "Unsupported model_type: 'gpt2'") { SHAInet::HFLoader.load(dir) }
    ensure
      FileUtils.rm_rf(dir)
    end
  end

  it "honors requested Q8 precision for the actual Qwen output head" do
    pending!("requires CUDA") unless SHAInet::CUDA.fully_available?
    with_qwen_head_checkpoint do |dir|
      net = SHAInet::HFLoader.load(dir, quantize: true, bits: 8)
      net.lm_head_q.should be_a(SHAInet::QuantizedCudaMatrix)
    end
  end

  it "retains Q4 output-head loading when Q4 is requested" do
    pending!("requires CUDA") unless SHAInet::CUDA.fully_available?
    with_qwen_head_checkpoint do |dir|
      net = SHAInet::HFLoader.load(dir, quantize: true, bits: 4)
      net.lm_head_q.should be_a(SHAInet::Q4CudaMatrix)
    end
  end

  it "lists qwen3_5 as supported" do
    SHAInet::HFLoader::SUPPORTED_MODELS.should contain("qwen3_5")
  end

  it "forwards quantize and bits to the qwen3_5 loader" do
    src = ::File.read(::File.join(__DIR__, "..", "src", "shainet", "hf_loader.cr"))
    arm = src[src.index!(%(when "qwen3_5")), 400]
    call = arm[arm.index!("load_qwen35("), 120]
    call.should contain("quantize: quantize")
    call.should contain("bits: bits")
  end

  it "names qwen3_5 in the refusal for an unknown model_type" do
    # The refusal lists SUPPORTED_MODELS, so a user with a qwen3_5 checkpoint and a typo'd config
    # sees that the architecture is supported rather than concluding it is not.
    dir = ::File.tempname("hfdisp")
    Dir.mkdir_p(dir)
    begin
      ::File.write(::File.join(dir, "config.json"), %({"model_type":"not_a_real_arch"}))
      ex = expect_raises(Exception) { SHAInet::HFLoader.load(dir) }
      ex.message.to_s.should contain("qwen3_5")
    ensure
      FileUtils.rm_rf(dir)
    end
  end
end
