require "./spec_helper"

private def logits_row(values : Array(Float32)) : SHAInet::SimpleMatrix
  m = SHAInet::SimpleMatrix.new(1, values.size)
  values.each_with_index { |v, j| m.data[j] = v }
  m
end

describe SHAInet::Sampler do
  it "corrects sampled drafts to the target distribution across different shortlist supports" do
    # Temperature and nucleus filtering leave target masses 0.5, 0.3, 0.2.
    sampler = SHAInet::Sampler.new(temperature: 0.5, top_k: 4, top_p: 0.9, rng: Random.new(236))
    logits = logits_row([5, 3, 2, 1].map { |w| (0.5 * Math.log(w)).to_f32 })
    scores = SHAInet::Network::VerifyScores.new(logits, [42, 7, 22, 31])
    q = SHAInet::Sampler::Distribution.new([7, 42, 99], [0.6, 0.1, 0.3])
    counts = Hash(Int32, Int32).new(0)
    accepted = 0
    trials = 20_000
    trials.times do
      id = q.draw(sampler.rng)
      draft = SHAInet::DFlash2::Draft.new([id], [q])
      got = scores.sample(sampler, 0, draft).not_nil!
      counts[got] += 1
      accepted += 1 if got == id
    end
    counts.keys.sort!.should eq([7, 22, 42])
    {42 => 0.5, 7 => 0.3, 22 => 0.2}.each do |id, p|
      (counts[id] / trials).should be_close(p, 0.015)
    end
    (accepted / trials).should be_close(0.4, 0.015) # sum min(p, q)
  end

  it "handles certain acceptance, disjoint support, the bonus row and missing target scores" do
    sampler = SHAInet::Sampler.new(top_k: 2, rng: Random.new(42))
    q = SHAInet::Sampler::Distribution.new([15], [1.0])
    draft = SHAInet::DFlash2::Draft.new([15], [q])
    logits = SHAInet::SimpleMatrix.from_a([[0.0, -Float64::INFINITY], [0.0, -Float64::INFINITY]])
    scores = SHAInet::Network::VerifyScores.new(logits, [15, 0, 19, 0])
    scores.sample(sampler, 0, draft).should eq(15)
    scores.sample(sampler, 1, draft).should eq(19)
    logits.data[0] = Float32::NAN
    logits.data[1] = 1_f32
    scores.sample(sampler, 0, draft).should eq(0)
    logits.data[1] = Float32::INFINITY
    scores.sample(sampler, 0, draft).should be_nil
  end

  it "penalizes distinct tokens once within the requested window" do
    s = SHAInet::Sampler.new(repetition_penalty: 2.0)
    m = logits_row([4.0_f32, -4.0_f32])
    s.apply_repetition_penalty!(m, [0, 0, 1, 1], window: 4)
    m.data.should eq([2.0_f32, -8.0_f32])
    s.apply_repetition_penalty!(m, [0, 1, 0], window: 1)
    m.data.should eq([1.0_f32, -8.0_f32])
    expect_raises(ArgumentError) { SHAInet::Sampler.new(repetition_penalty: Float64::NAN) }
    expect_raises(ArgumentError) { SHAInet::Sampler.new(repetition_penalty: 0.0) }
  end

  it "samples finite logits in the presence of infinities" do
    m = logits_row([Float32::INFINITY, Float32::NAN, 1.0_f32, -Float32::INFINITY])
    SHAInet::Sampler.new(top_k: 4).sample(m).should eq(2)
  end

  it "keeps finite logits usable at very small positive temperatures" do
    m = logits_row([1.0_f32, 2.0_f32, 3.0_f32])
    SHAInet::Sampler.new(temperature: 1e-310, top_k: 3).sample(m).should eq(2)
    expect_raises(ArgumentError) { SHAInet::Sampler.new(temperature: Float64::INFINITY) }
  end

  describe ".greedy" do
    it "picks the argmax" do
      m = logits_row([0.1_f32, 3.2_f32, -1.0_f32, 2.9_f32])
      SHAInet::Sampler.greedy(m).should eq(1)
    end

    it "never selects NaN/Inf" do
      m = logits_row([Float32::NAN, Float32::INFINITY, 0.5_f32, -Float32::INFINITY])
      SHAInet::Sampler.greedy(m).should eq(2)
    end

    it "samples from the requested row" do
      m = SHAInet::SimpleMatrix.new(2, 3)
      [1.0_f32, 0.0_f32, 0.0_f32].each_with_index { |v, j| m.data[j] = v }
      [0.0_f32, 0.0_f32, 5.0_f32].each_with_index { |v, j| m.data[3 + j] = v }
      SHAInet::Sampler.greedy(m, 0).should eq(0)
      SHAInet::Sampler.greedy(m, 1).should eq(2)
    end
  end

  describe "top_p" do
    it "samples only from the smallest set reaching top_p" do
      # Probabilities ~0.84, 0.11, 0.04, ...: top_p 0.9 keeps the first two, never the rest.
      m = logits_row([4.0_f32, 2.0_f32, 1.0_f32, 0.5_f32, 0.0_f32])
      s = SHAInet::Sampler.new(temperature: 1.0, top_k: 5, top_p: 0.9, rng: Random.new(5))
      picks = Array.new(500) { s.sample(m) }
      picks.all? { |id| id <= 1 }.should be_true
      picks.includes?(1).should be_true
    end

    it "always keeps the top token, however small top_p is" do
      m = logits_row([1.0_f32, 0.9_f32, 0.8_f32])
      s = SHAInet::Sampler.new(temperature: 1.0, top_k: 3, top_p: 0.01, rng: Random.new(2))
      50.times { s.sample(m).should eq(0) }
    end

    it "rejects a top_p outside (0, 1]" do
      expect_raises(ArgumentError) { SHAInet::Sampler.new(top_p: 0.0) }
      expect_raises(ArgumentError) { SHAInet::Sampler.new(top_p: 1.5) }
    end
  end

  describe "#apply_presence_frequency!" do
    it "subtracts presence once and frequency per occurrence" do
      m = logits_row([5.0_f32, 5.0_f32, 5.0_f32])
      s = SHAInet::Sampler.new
      s.apply_presence_frequency!(m, {0 => 1, 1 => 3}, presence: 0.5, frequency: 0.25)
      m.data[0].should eq(4.25_f32) # 5 - 0.5 - 0.25
      m.data[1].should eq(3.75_f32) # 5 - 0.5 - 0.75
      m.data[2].should eq(5.0_f32)  # never generated
    end

    it "is a no-op when both are zero" do
      m = logits_row([1.0_f32, 2.0_f32])
      SHAInet::Sampler.new.apply_presence_frequency!(m, {0 => 4}, 0.0, 0.0)
      m.data[0].should eq(1.0_f32)
    end
  end

  describe "#sample" do
    it "is deterministic with a seeded RNG" do
      m = logits_row([1.0_f32, 2.0_f32, 3.0_f32, 0.5_f32, -2.0_f32])
      a = SHAInet::Sampler.new(temperature: 0.8, top_k: 3, rng: Random.new(42))
      b = SHAInet::Sampler.new(temperature: 0.8, top_k: 3, rng: Random.new(42))
      picks_a = Array.new(20) { a.sample(m) }
      picks_b = Array.new(20) { b.sample(m) }
      picks_a.should eq(picks_b)
    end

    it "with top_k = 1 is equivalent to greedy" do
      m = logits_row([0.3_f32, 1.7_f32, 1.69_f32, -0.4_f32, 0.9_f32])
      s = SHAInet::Sampler.new(temperature: 0.7, top_k: 1, rng: Random.new(1))
      10.times { s.sample(m).should eq(SHAInet::Sampler.greedy(m)) }
    end

    it "never selects a NaN logit" do
      m = logits_row([Float32::NAN, 2.0_f32, Float32::NAN, 1.5_f32, Float32::NAN])
      s = SHAInet::Sampler.new(temperature: 1.0, top_k: 5, rng: Random.new(7))
      200.times do
        id = s.sample(m)
        (id == 1 || id == 3).should be_true
      end
    end

    it "only samples from the top-k set" do
      # One dominant + k-1 close values; everything else far lower.
      vals = Array(Float32).new(100) { |j| j < 5 ? (10.0_f32 - j) : -50.0_f32 }
      m = logits_row(vals)
      s = SHAInet::Sampler.new(temperature: 1.0, top_k: 5, rng: Random.new(3))
      300.times { s.sample(m).should be < 5 }
    end
  end

  describe "#apply_repetition_penalty!" do
    it "divides positive logits and multiplies negative ones" do
      m = logits_row([2.0_f32, -2.0_f32, 0.0_f32, 4.0_f32])
      s = SHAInet::Sampler.new(repetition_penalty: 2.0)
      s.apply_repetition_penalty!(m, [0, 1, 3])
      m.data[0].should eq(1.0_f32)  # 2.0 / 2
      m.data[1].should eq(-4.0_f32) # -2.0 * 2
      m.data[2].should eq(0.0_f32)  # untouched
      m.data[3].should eq(2.0_f32)  # 4.0 / 2
    end

    it "is a no-op when penalty == 1.0" do
      m = logits_row([2.0_f32, -2.0_f32])
      s = SHAInet::Sampler.new(repetition_penalty: 1.0)
      s.apply_repetition_penalty!(m, [0, 1])
      m.data[0].should eq(2.0_f32)
      m.data[1].should eq(-2.0_f32)
    end

    it "only penalizes the last `window` ids" do
      m = logits_row([4.0_f32, 4.0_f32, 4.0_f32])
      s = SHAInet::Sampler.new(repetition_penalty: 2.0)
      s.apply_repetition_penalty!(m, [0, 1, 2], window: 1)
      m.data[0].should eq(4.0_f32) # outside window
      m.data[1].should eq(4.0_f32) # outside window
      m.data[2].should eq(2.0_f32) # penalized
    end
  end
end
