require "./spec_helper"

private def shortlist_alloc(buffers, bytes)
  ptr = Pointer(Void).null
  SHAInet::CUDA.malloc(pointerof(ptr), bytes.to_u64)
  buffers << ptr
  ptr
end

private def check_dflash2_shortlist(logits : SHAInet::SimpleMatrix, count : Int32)
  buffers = [] of Pointer(Void)
  size = logits.rows * count
  result = Slice(Int32).new(2 * size)
  result_bytes = result.size.to_u64 * sizeof(Int32)
  begin
    bytes = logits.data.size.to_u64 * sizeof(Float32)
    input = shortlist_alloc(buffers, bytes)
    scratch = shortlist_alloc(buffers, 32 * 1024 * 1024)
    output = shortlist_alloc(buffers, result_bytes)
    SHAInet::CUDA.memcpy(input, logits.data.to_unsafe.as(Pointer(Void)), bytes, SHAInet::CUDA::MemcpyKind::HostToDevice).should eq(0)
    SHAInet::CUDA.dflash2_shortlist(
      input.as(Pointer(Float32)), scratch.as(Pointer(UInt8)), output.as(Pointer(Float32)),
      logits.cols, logits.rows, count
    ).should be_true
    SHAInet::CUDA.memcpy(result.to_unsafe.as(Pointer(Void)), output, result_bytes, SHAInet::CUDA::MemcpyKind::DeviceToHost).should eq(0)
  ensure
    buffers.each { |ptr| SHAInet::CUDA.free(ptr) }
  end

  logits.rows.times do |row|
    base = row * logits.cols
    top = [] of Int32
    logits.cols.times do |id|
      score = logits.data[base + id]
      next unless score.finite?
      next if top.size == count && score <= logits.data[base + top.last]
      top << id
      top.sort_by! { |i| {-logits.data[base + i], i} }
      top.pop if top.size > count
    end
    result[size + row * count].should eq(SHAInet::Sampler.greedy(logits, row))
    count.times do |i|
      index = row * count + i
      score = i < top.size ? logits.data[base + top[i]] : -Float32::INFINITY
      result[index].should eq(score.unsafe_as(Int32))
      result[size + index].should eq(top[i]? || 0)
    end
  end
end

describe "DFlash2 target shortlist" do
  it "merges all 122 tiles for eight full-vocabulary rows and breaks cutoff ties by ID" do
    pending! "no DFlash2 shortlist kernel" unless SHAInet::CUDA.dflash2_shortlist_available?
    vocab = 248_320
    logits = SHAInet::SimpleMatrix.new(8, vocab)
    rng = Random.new(235)
    logits.data.map! { rng.rand(-8192..8192).to_f32 }
    19.times { |i| logits.data[vocab - 1 - i * 8192] = 10_000.0_f32 }
    logits.data[2047] = logits.data[2048] = logits.data[vocab - 2] = 9000.0_f32
    check_dflash2_shortlist(logits, 20)
  end

  it "skips non-finite scores and pads short or empty rows without losing signed zeros" do
    pending! "no DFlash2 shortlist kernel" unless SHAInet::CUDA.dflash2_shortlist_available?
    logits = SHAInet::SimpleMatrix.new(3, 20, Float32::NAN)
    logits.data[0] = Float32::INFINITY
    logits.data[1] = -Float32::INFINITY
    logits.data[2] = -0.0_f32
    logits.data[3] = 0.0_f32
    logits.data[19] = -1.0_f32
    logits.data[40] = -2.0_f32
    check_dflash2_shortlist(logits, 20)
  end

  it "matches greedy and partial lists on single and batched odd-stride inputs" do
    pending! "no DFlash2 shortlist kernel" unless SHAInet::CUDA.dflash2_shortlist_available?
    [{1, 1}, {3, 7}, {2, 17}].each do |rows, count|
      logits = SHAInet::SimpleMatrix.new(rows, 4099, -5.0_f32)
      logits.data[0] = Float32::INFINITY
      logits.data[4098] = 4.0_f32
      logits.data[4097] = Float32::NAN
      check_dflash2_shortlist(logits, count)
    end
  end
end
