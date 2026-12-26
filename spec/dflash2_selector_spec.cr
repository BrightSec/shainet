require "./spec_helper"

private def dflash2_bf16(x : Float32)
  (x.unsafe_as(UInt32) >> 16).to_u16
end

private def dflash2_reference(logits, hidden, pred, succ, anchor)
  rows = hidden.size // 256
  vocab = logits.size // rows
  previous = anchor
  Array.new(rows) do |row|
    base = row * vocab
    top = [] of Int32
    vocab.times do |id|
      next if top.size == 16 && logits[base + id] <= logits[base + top.last]
      top << id
      top.sort_by! { |c| {-logits[base + c], c} }
      top.pop if top.size > 16
    end
    previous = top.max_by do |c|
      dot = 0.0_f32
      256.times do |j|
        p = (pred[previous * 256 + j].to_u32 << 16).unsafe_as(Float32)
        s = (succ[c * 256 + j].to_u32 << 16).unsafe_as(Float32)
        dot += p * hidden[row * 256 + j] * s
      end
      logits[base + c] + dot
    end
  end
end

private def dflash2_alloc(buffers, bytes)
  ptr = Pointer(Void).null
  SHAInet::CUDA.malloc(pointerof(ptr), bytes.to_u64)
  buffers << ptr
  ptr
end

private def dflash2_upload(buffers, data : Slice(T)) forall T
  bytes = data.size.to_u64 * sizeof(T)
  ptr = dflash2_alloc(buffers, bytes)
  SHAInet::CUDA.memcpy(ptr, data.to_unsafe.as(Pointer(Void)), bytes, SHAInet::CUDA::MemcpyKind::HostToDevice).should eq(0)
  ptr
end

private def dflash2_gpu(logits, hidden, pred, succ, anchor, adaptive = false, *, scores = false)
  buffers = [] of Pointer(Void)
  begin
    rows = hidden.size // 256
    vocab = logits.size // rows
    count = scores ? SHAInet::DFlash2.score_words(rows) : (adaptive ? rows + 1 : rows)
    output = dflash2_alloc(buffers, count * 4)
    args = {
      dflash2_upload(buffers, logits).as(Pointer(Float32)),
      dflash2_upload(buffers, hidden).as(Pointer(Float32)),
      dflash2_upload(buffers, pred).as(Pointer(UInt8)),
      dflash2_upload(buffers, succ).as(Pointer(UInt8)),
      dflash2_alloc(buffers, 32 * 1024 * 1024).as(Pointer(UInt8)),
      output.as(Pointer(Int32)), anchor, vocab, rows,
    }
    if scores
      SHAInet::CUDA.dflash2_scores(*args).should be_true
    else
      SHAInet::CUDA.dflash2_select(*args, adaptive: adaptive).should be_true
    end
    got = Array.new(count, 0)
    SHAInet::CUDA.memcpy(got.to_unsafe.as(Pointer(Void)), output, count.to_u64 * 4, SHAInet::CUDA::MemcpyKind::DeviceToHost).should eq(0)
    got
  ensure
    buffers.each { |ptr| SHAInet::CUDA.free(ptr) }
  end
end

describe "Qwen4 DFlash2 selector" do
  it "samples each proposal conditional on the sampled predecessor, not its sorted rank" do
    rows = 3
    packed = Array.new(SHAInet::DFlash2.score_words(rows), (-Float32::INFINITY).unsafe_as(Int32))
    (rows * 16).times { |i| packed[i] = 100 + i }
    # The first row picks slot 7, then slot 11, then slot 2.
    {0 => 7, 8 => 11, 28 => 2}.each do |vector, slot|
      packed[(rows + vector) * 16 + slot] = 1_f32.unsafe_as(Int32)
    end
    sampler = SHAInet::Sampler.new(top_k: 20, rng: Random.new(7))
    draft = SHAInet::DFlash2.sample_path(packed, rows, sampler, true)
    draft.ids.should eq([107, 127, 134])
    draft.distributions.not_nil!.map(&.ids).should eq([[107], [127], [134]])
    16.times { |i| packed[(rows + 8) * 16 + i] = 1_f32.unsafe_as(Int32) }
    SHAInet::DFlash2.sample_path(packed, rows, sampler, true).ids.should eq([107])
    SHAInet::DFlash2.sample_path(packed, rows, sampler, false).ids.size.should eq(3)
  end

  it "returns the exact transition-adjusted scores for every possible predecessor" do
    pending! "no sampled selector" unless SHAInet::CUDA.dflash2_available? && SHAInet::CUDA.dflash2_scores_available?
    { {1, 16}, {7, 4099} }.each do |rows, vocab|
      logits = Slice(Float32).new(rows * vocab) { |i| (i % vocab).to_f32 }
      hidden = Slice(Float32).new(rows * 256) { |i| i % 256 == 0 ? (i // 256 + 1).to_f32 : 0_f32 }
      pred = Slice(UInt16).new(vocab * 256) { |i| dflash2_bf16((i // 256 % 17).to_f32) }
      succ = Slice(UInt16).new(vocab * 256) { |i| dflash2_bf16((i // 256 % 13).to_f32) }
      got = dflash2_gpu(logits, hidden, pred, succ, 5, scores: true)
      rows.times do |r|
        16.times do |j|
          id = vocab - 1 - j
          got[r * 16 + j].should eq(id)
          (r.zero? ? 1 : 16).times do |i|
            from = r.zero? ? 5 : vocab - 1 - i
            vector = r.zero? ? 0 : 1 + (r - 1) * 16 + i
            value = id + (from % 17) * (r + 1) * (id % 13)
            got[(rows + vector) * 16 + j].unsafe_as(Float32).should eq(value.to_f32)
          end
        end
      end
    end
  end

  it "shortens uncertain prefixes using the transition-adjusted scores without changing proposal IDs" do
    pending! "no adaptive selector" unless SHAInet::CUDA.dflash2_available? && SHAInet::CUDA.dflash2_adaptive_available?
    vocab = 17
    logits = Slice(Float32).new(3 * vocab, 0_f32)
    hidden = Slice(Float32).new(3 * 256, 0_f32)
    pred = Slice(UInt16).new(vocab * 256, 0_u16)
    succ = Slice(UInt16).new(vocab * 256, 0_u16)
    # Tied candidates in the first or second row shorten verification.
    # A tied third row alone cannot discard two strong predecessors.
    logits[1] = 12_f32
    selected = dflash2_gpu(logits, hidden, pred, succ, 0, SHAInet::DFlash2.adaptive?(3))
    case ENV["SHAINET_DFLASH2_ADAPTIVE"]?
    when nil, "1" then selected.should eq([1, 0, 0, 1])
    when "0"      then selected.should eq([1, 0, 0])
    end
    SHAInet::DFlash2.adaptive?(7).should be_false
    logits[1] = 0_f32
    logits[vocab + 2] = 12_f32
    dflash2_gpu(logits, hidden, pred, succ, 0, true).should eq([0, 2, 0, 1])
    hidden[0] = 12_f32
    pred[0] = succ[256] = dflash2_bf16(1_f32)
    fixed = dflash2_gpu(logits, hidden, pred, succ, 0)
    fixed.should eq([1, 2, 0])
    dflash2_gpu(logits, hidden, pred, succ, 0, true).should eq(fixed + [3])
  end

  it "matches a rank-256 CPU walk for a single shortlist and seven odd-stride rows" do
    pending! "no DFlash2 CUDA kernel" unless SHAInet::CUDA.dflash2_available?
    rng = Random.new(741)
    # Dyadic values keep the dot products exact across reduction orders.
    [{16, 1}, {4099, 7}].each do |vocab, rows|
      logits = Slice(Float32).new(rows * vocab) { rng.rand(-64..64).to_f32 / 16 }
      hidden = Slice(Float32).new(rows * 256) { rng.rand(-8..8).to_f32 / 8 }
      pred = Slice(UInt16).new(vocab * 256) { dflash2_bf16(rng.rand(-8..8).to_f32 / 8) }
      succ = Slice(UInt16).new(vocab * 256) { dflash2_bf16(rng.rand(-8..8).to_f32 / 8) }
      anchor = vocab - 1
      want = dflash2_reference(logits, hidden, pred, succ, anchor)
      dflash2_gpu(logits, hidden, pred, succ, anchor).should eq(want)
    end
  end

  it "breaks full-vocabulary cutoff ties by token ID and transition ties by candidate order" do
    pending! "no DFlash2 CUDA kernel" unless SHAInet::CUDA.dflash2_available?
    vocab = 248_320
    anchor = vocab - 1
    logits = Slice(Float32).new(3 * vocab, -3.0_f32)
    hidden = Slice(Float32).new(3 * 256, 0.0_f32)
    pred = Slice(UInt16).new(vocab * 256, 0_u16)
    succ = Slice(UInt16).new(vocab * 256, 0_u16)

    # Only the lower ID at the cutoff may compete, despite a stronger excluded transition.
    15.times { |i| logits[anchor - i * 16_384] = 2.0_f32 }
    logits[2048] = logits[anchor - 1] = -1.0_f32
    hidden[255] = 1.0_f32
    pred[anchor * 256 + 255] = dflash2_bf16(1.0_f32)
    succ[2048 * 256 + 255] = dflash2_bf16(4.0_f32)
    succ[(anchor - 1) * 256 + 255] = dflash2_bf16(8.0_f32)

    logits[vocab + 30] = 3.0_f32
    logits[vocab + 3] = 1.0_f32
    hidden[256] = 1.0_f32
    pred[2048 * 256] = dflash2_bf16(1.0_f32)
    succ[3 * 256] = dflash2_bf16(2.0_f32)
    logits[2 * vocab] = -0.0_f32
    logits[2 * vocab + 1] = 0.0_f32

    want = dflash2_reference(logits, hidden, pred, succ, anchor)
    want.should eq([2048, 30, 0])
    dflash2_gpu(logits, hidden, pred, succ, anchor).should eq(want)
  end
end
