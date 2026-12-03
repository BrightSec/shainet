require "./spec_helper"

# A tokenizer.json shaped like Gemma's: U+2581 for spaces, byte fallback, added tokens.
private def tiny_tokenizer : SHAInet::SPMBPETokenizer
  vocab = {"<pad>" => 0, "<eos>" => 1, "<bos>" => 2, "<unk>" => 3,
           "▁" => 4, "h" => 5, "i" => 6, "t" => 7, "e" => 8, "r" => 9,
           "hi" => 10, "▁t" => 11, "he" => 12, "▁the" => 13, "re" => 14, "▁there" => 15,
           "<0xC3>" => 16, "<0xA9>" => 17}
  merges = [["h", "i"], ["▁", "t"], ["h", "e"], ["▁t", "he"], ["r", "e"], ["▁the", "re"]]
  data = {
    "model"        => {"type" => "BPE", "vocab" => vocab, "merges" => merges, "byte_fallback" => true},
    "added_tokens" => [{"id" => 20, "content" => "[S0]", "special" => true},
                       {"id" => 21, "content" => "<ins_bos>", "special" => true},
                       {"id" => 22, "content" => "<ins_eos>", "special" => true}],
  }
  SHAInet::SPMBPETokenizer.new(JSON.parse(data.to_json), add_bos: true, bos_token: "<bos>")
end

describe SHAInet::SPMBPETokenizer do
  it "normalizes spaces, merges by rank and splits added tokens out first" do
    tok = tiny_tokenizer
    tok.encode("hi there").should eq([10, 15])
    tok.encode("[S0]hi there", add_special_tokens: true).should eq([2, 20, 10, 15])
    tok.encode("[S0]<ins_bos>hi<ins_eos>hi").should eq([20, 21, 10, 22, 10])
  end

  it "falls back to bytes for characters outside the vocabulary and decodes them back" do
    tok = tiny_tokenizer
    ids = tok.encode("hi é")
    ids.should eq([10, 4, 16, 17])
    tok.decode(ids).should eq("hi é")
  end
end

describe SHAInet::BreezeTTS do
  it "builds the reference templates" do
    pos, neg = SHAInet::BreezeTTS.segments("Hello.")
    pos.should eq(["[S0]Hello."])
    neg.should be_nil

    pos, neg = SHAInet::BreezeTTS.segments("Hello.", "an old raspy man")
    pos.should eq(["[S0]<ins_bos>an old raspy man<ins_eos>Hello."])
    neg.should eq(["[S0]Hello."])

    codes = [[1, 2], [3, 4]]
    pos, neg = SHAInet::BreezeTTS.segments("Hello.", nil, "Ref line.", codes)
    pos.should eq(["[S0]Ref line.", codes, "[S0]Hello."])
    neg.should be_nil

    pos, neg = SHAInet::BreezeTTS.segments("Hello.", "angrily", "Ref line.", codes)
    pos.should eq(["[S0]Ref line.", codes, "[S0]<ins_bos>angrily<ins_eos>Hello."])
    neg.should eq(["[S0]Ref line.", codes, "[S0]Hello."])
  end

  it "computes llama3 RoPE frequencies as HFLoader does" do
    scaling = %({"rope_type":"llama3","factor":32.0,"low_freq_factor":0.001953125,"high_freq_factor":0.0078125,) +
              %("original_max_position_embeddings":16})
    cfg = JSON.parse(%({"head_dim":128,"rope_theta":500000,"rope_scaling":#{scaling}}))
    got = SHAInet::BreezeTTS.llama3_freqs(cfg)
    got.size.should eq(64)
    got[0].should be_close(1.0, 1e-6)                                  # wavelength 2*pi < 16/0.0078: untouched
    got[63].should be_close(1.0 / 500000 ** (126.0 / 128) / 32, 1e-12) # long wavelengths scaled by 1/factor
    plain = SHAInet::BreezeTTS.llama3_freqs(JSON.parse(%({"head_dim":4,"rope_theta":10000})))
    plain.should eq([1.0_f32, 0.01_f32])
  end

  it "rounds to bfloat16 as the model's embed_scale buffer does" do
    SHAInet::BreezeTTS.bf16_round(Math.sqrt(1152.0).to_f32).should eq(34.0_f32)
    SHAInet::BreezeTTS.bf16_round(1.0_f32).should eq(1.0_f32)
  end
end
