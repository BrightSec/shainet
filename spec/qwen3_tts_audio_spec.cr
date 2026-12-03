require "./spec_helper"

describe SHAInet::Qwen3TTSSpeakerEncoder do
  it "computes the same spectrum as a direct DFT" do
    n = 64
    re = Array(Float64).new(n) { |i| Math.sin(i * 0.37) + 0.5 * Math.cos(i * 1.9) }
    im = Array(Float64).new(n, 0.0)
    xr = re.dup
    SHAInet::Qwen3TTSSpeakerEncoder.fft!(re, im)
    n.times do |k|
      dr = 0.0
      di = 0.0
      n.times do |t|
        a = -2.0 * Math::PI * k * t / n
        dr += xr[t] * Math.cos(a)
        di += xr[t] * Math.sin(a)
      end
      re[k].should be_close(dr, 1e-9)
      im[k].should be_close(di, 1e-9)
    end
  end

  it "uses the Slaney mel scale (linear below 1 kHz, log above) and inverts it" do
    SHAInet::Qwen3TTSSpeakerEncoder.hz_to_mel(500.0).should be_close(7.5, 1e-9)
    SHAInet::Qwen3TTSSpeakerEncoder.hz_to_mel(1000.0).should be_close(15.0, 1e-9)
    [0.0, 440.0, 1000.0, 4000.0, 12000.0].each do |f|
      SHAInet::Qwen3TTSSpeakerEncoder.mel_to_hz(SHAInet::Qwen3TTSSpeakerEncoder.hz_to_mel(f)).should be_close(f, 1e-6)
    end
    w = SHAInet::Qwen3TTSSpeakerEncoder.slaney_mel(24000, 1024, 128, 0.0, 12000.0)
    w.size.should eq(128 * 513)
    w.all? { |v| v >= 0 }.should be_true
  end
end

describe SHAInet::WAV do
  it "reads back what it writes" do
    samples = Array(Float32).new(100) { |i| (Math.sin(i * 0.2) * 0.8).to_f32 }
    io = IO::Memory.new(SHAInet::WAV.encode(samples, 24000))
    back, rate = SHAInet::WAV.read(io)
    rate.should eq(24000)
    back.size.should eq(100)
    # Written as round(s * 32767), read as n / 32768: within one step plus that 1/32768 scale gap.
    back.each_with_index { |v, i| v.should be_close(samples[i], 2.0 / 32768) }
  end

  it "rejects what is not a WAV file" do
    expect_raises(ArgumentError, /RIFF/) { SHAInet::WAV.read(IO::Memory.new("hello world!")) }
  end

  it "resamples to the right length and keeps a tone's frequency" do
    sr_in = 48000
    tone = Array(Float32).new(4800) { |i| Math.sin(2 * Math::PI * 440 * i / sr_in).to_f32 }
    out = SHAInet::WAV.resample(tone, sr_in, 24000)
    out.size.should eq(2400)
    # Compare against the ideal tone away from the edges.
    (200...2200).each { |i| out[i].should be_close(Math.sin(2 * Math::PI * 440 * i / 24000), 0.05) }
  end
end

describe SHAInet::Qwen3TTS::Voice do
  it "round-trips through JSON and knows its mode" do
    v = SHAInet::Qwen3TTS::Voice.new([0.5_f32, -1.0_f32], "hello", [[1, 2], [3, 4]])
    back = SHAInet::Qwen3TTS::Voice.from_json(v.to_json)
    back.speaker_embedding.should eq([0.5_f32, -1.0_f32])
    back.ref_codes.should eq([[1, 2], [3, 4]])
    back.icl?.should be_true
    SHAInet::Qwen3TTS::Voice.new([0.0_f32]).icl?.should be_false
    SHAInet::Qwen3TTS::Voice.new([0.0_f32], "text", [] of Array(Int32)).icl?.should be_false
  end
end
