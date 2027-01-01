require "./spec_helper"

private alias Kernels = SHAInet::CPUKernels
private alias Format = SHAInet::GGUF::GGMLType

private def kernel_block(type : Format) : Bytes
  bytes = SHAInet::GGUF::BLOCK_SIZE[type][0]
  block = Bytes.new(bytes) { |i| ((i * 73 + i // 3 * 31 + 17) % 256).to_u8 }
  if type.iq1_m?
    [0, 0, 12, 3].each_with_index do |v, i|
      block[49 + i * 2] = ((block[49 + i * 2] & 15) | (v << 4)).to_u8
    end
  else
    offset = type.q2_k? ? 80 : (type.q6_k? ? 208 : 0)
    block[offset, 2].copy_from(Bytes[0, 60]) # fp16 1
    if type.q2_k? || type.q4_k? || type.q5_k?
      block[offset + 2, 2].copy_from(Bytes[0, 56]) # fp16 0.5
    end
  end
  block
end

describe SHAInet::CPUKernels do
  it "decodes NVFP4 subblocks, including subnormal scales and the separate tensor scale" do
    block = Bytes.new(36, 0xf7_u8)
    block[0, 4].copy_from(Bytes[56, 64, 1, 0])
    row = Slice(Float32).new(64)
    Kernels.dequant_row(40, block.to_unsafe, row.to_unsafe, 64).should be_true
    [1_f32, 2_f32, 1_f32 / 512, 0_f32].each_with_index do |scale, group|
      row[group * 16].should eq(6 * scale)
      row[group * 16 + 8].should eq(-6 * scale)
    end
    weight = SHAInet::GGUFHostMatrix.new(64, 1, Format::NVFP4, block.to_unsafe, 36_u64, block, scale: 0.25_f32)
    x = SHAInet::SimpleMatrix.new(2, 64)
    x[0, 0] = x[1, 24] = 1_f32
    weight.gemv(x).data.should eq([1.5_f32, -3_f32])
  end

  it "matches unpacked projections for fused decode, four-row tiles and trailing tokens" do
    n, k = 37, 2048
    x = SHAInet::SimpleMatrix.new(7, k)
    x.data.map_with_index! { |_, i| (Math.sin(i * 0.13) * 0.75).to_f32 }
    {Format::NVFP4, Format::BF16}.each do |type|
      bytes, values = SHAInet::GGUF::BLOCK_SIZE[type]
      stride = k // values * bytes
      # Deliberately misalign the first row. Each FP4 block has four
      # different scales and all 16 codes appear in both nibble positions.
      packed = Bytes.new(n * stride + 1)
      buf = packed.to_unsafe + 1
      (n * stride).times do |i|
        buf[i] = if type.bf16?
                   i.even? ? (i * 29).to_u8! : (60 + (i // 2) % 6).to_u8
                 elsif i % 36 < 4
                   ((i * 13 + 3) % 127).to_u8
                 else
                   (i * 71 + 17).to_u8!
                 end
      end
      weight = SHAInet::GGUFHostMatrix.new(k, n, type, buf, (n * stride).to_u64, packed)
      decoded = Slice(Float32).new(k * n)
      n.times do |c|
        Kernels.dequant_row(type.value.to_i32, buf + c * stride, decoded.to_unsafe + c * k, k).should be_true
      end
      fp32 = SHAInet::GGUFHostMatrix.new(k, n, Format::F32, decoded.to_unsafe.as(UInt8*), decoded.bytesize.to_u64)
      batch = weight.gemv(x)
      x.rows.times do |r|
        input = x.slice_rows(r, 1)
        expected = fp32.gemv(input).data
        weight.gemv(input).data.should eq(expected)
        batch.slice_rows(r, 1).data.should eq(expected)
      end
    end
  end

  it "joins failed tiles and keeps the worker queues usable by concurrent callers" do
    expect_raises(ArgumentError, "tile error") do
      Kernels.parallel(27, 200_000_i64) { |first, _| raise ArgumentError.new("tile error") if first.zero? }
    end
    outputs = Array.new(3) { Array.new(257, 0) }
    WaitGroup.wait do |wg|
      outputs.each_with_index do |output, index|
        wg.spawn do
          Kernels.parallel(output.size, 200_000_i64) do |first, last|
            (first...last).each { |i| output[i] += index + i }
          end
        end
      end
    end
    outputs.each_with_index { |output, index| output.should eq(Array.new(257) { |i| index + i }) }
  end

  it "keeps long prefill tiles and their partial edges identical to one-row decode" do
    {Format::BF16, Format::NVFP4, Format::Q8_0}.each do |type|
      k, n, m = 1024, 35, 67
      bytes, values = SHAInet::GGUF::BLOCK_SIZE[type]
      data = Bytes.new(k // values * bytes * n) do |i|
        if type.bf16?
          i.odd? ? (60 + i % 5).to_u8 : (i * 17).to_u8!
        elsif type.q8_0?
          i % 34 == 1 ? (32 + i % 17).to_u8 : (i * 29 + 3).to_u8!
        else
          i % 36 < 4 ? (i * 11 % 127).to_u8 : (i * 29 + 3).to_u8!
        end
      end
      weight = SHAInet::GGUFHostMatrix.new(k, n, type, data.to_unsafe, data.size.to_u64, data)
      x = SHAInet::SimpleMatrix.new(m, k)
      x.data.map_with_index! { |_, i| Math.sin(i * 0.013).to_f32 }
      y = weight.gemv(x)
      m.times { |r| y.slice_rows(r, 1).data.should eq(weight.gemv(x.slice_rows(r, 1)).data) }
    end
  end

  it "applies both sign nibbles to four- and eight-lane IQ grids, including signed zero" do
    {Format::IQ3_S => 74, Format::IQ2_S => 34}.each do |type, offset|
      block = Bytes.new(SHAInet::GGUF::BLOCK_SIZE[type][0])
      decoded = Slice(Float32).new(256)
      {0_u8 => 0_f32, 188_u8 => -1_f32}.each do |high, scale|
        block[1] = high
        8.times do |group|
          32.times { |i| block[offset + i] = (group * 32 + i).to_u8 }
          Kernels.dequant_row(type.value.to_i32, block.to_unsafe, decoded.to_unsafe, 256).should be_true
          decoded.each_with_index do |value, i|
            expected = block[offset + i // 8].bit(i % 8) == 1 ? -scale : scale
            value.unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
          end
        end
      end
    end
  end

  it "keeps GEMV worker rows independent across narrow and wide projections" do
    {12288, 12289}.each do |k|
      n = 17
      w = Bytes.new(k * n * 2) { |i| i.odd? ? (60 + (i // (2 * k)) % 4 * 4).to_u8 : 0_u8 }
      x = Slice(Float32).new(2 * k) { |i| i < k ? 1_f32 : -1_f32 }
      y = Slice(Float32).new(2 * n)
      Kernels.gemv_any_host(Format::F16.value.to_i32, w.to_unsafe, x.to_unsafe, y.to_unsafe, 2, n, k).should be_true
      n.times do |i|
        y[i].should eq(k * (1 << (i % 4)))
        y[n + i].should eq(-y[i])
      end
    end
  end

  # Weighted sums from the original C reference. Multiplication by index
  # makes sign, nibble order and sub-block stride errors observable.
  {
    Format::Q8_0    => 10759.0,
    Format::Q2_K    => 227255.0,
    Format::Q4_K    => 4250564.0,
    Format::Q5_K    => 8890020.0,
    Format::Q6_K    => -1675216.0,
    Format::IQ2_XXS => -4675.875,
    Format::IQ2_XS  => 61137.5,
    Format::IQ3_XXS => 37834.0,
    Format::IQ1_S   => -17300.0,
    Format::IQ4_NL  => -1504.0,
    Format::IQ3_S   => -747156.0,
    Format::IQ2_S   => 29439.125,
    Format::IQ4_XS  => 5314031.0,
    Format::IQ1_M   => 2373.0,
  }.each do |type, expected|
    it "decodes #{type} in GGUF order and uses padded rows in GEMV" do
      t = type.value.to_i32
      block = kernel_block(type)
      k = SHAInet::GGUF::BLOCK_SIZE[type][1]
      decoded = Slice(Float32).new(k + 1, Float32::NAN)
      Kernels.dequant_row(t, block.to_unsafe, decoded.to_unsafe, k).should be_true
      decoded[k].nan?.should be_true
      k.times.sum { |i| decoded[i].to_f64 * (i + 1) }.should eq(expected)

      # One full block and a partial block per row, with distinct weights.
      w = Bytes.new(block.size * 4)
      w[0, block.size].copy_from(block)
      w[3 * block.size, block.size].copy_from(block)
      x = Slice(Float32).new(k + 1, 0_f32)
      x[0], x[k] = 1_f32, -2_f32
      y = Slice(Float32).new(2, Float32::NAN)
      Kernels.gemv_any_host(t, w.to_unsafe, x.to_unsafe, y.to_unsafe, 1, 2, k + 1).should be_true
      y.to_a.should eq([decoded[0], -2 * decoded[0]])
    end
  end

  it "decodes dense GGUF rows and multiplies with the tied embedding orientation" do
    {
      Format::F32  => Bytes[0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 0, 63, 0, 0, 64, 64],
      Format::F16  => Bytes[0, 60, 0, 192, 0, 56, 0, 66],
      Format::BF16 => Bytes[128, 63, 0, 192, 0, 63, 64, 64],
    }.each do |type, bytes|
      t = type.value.to_i32
      Kernels.supported?(type).should be_true
      x = Slice[1_f32, 2_f32, -1_f32, 1_f32]
      y = Slice(Float32).new(4)
      Kernels.dequant_row(t, bytes.to_unsafe, y.to_unsafe, 4).should be_true
      y.to_a.should eq([1_f32, -2_f32, 0.5_f32, 3_f32])
      Kernels.gemv_any_host(t, bytes.to_unsafe, x.to_unsafe, y.to_unsafe, 2, 2, 2).should be_true
      y.to_a.should eq([-3_f32, 6.5_f32, -3_f32, 2.5_f32])
    end
  end

  it "declines unknown and unsupported types before accessing data" do
    w = Pointer(UInt8).null
    x = Pointer(Float32).null
    Kernels.supported?(Format::Q3_K).should be_false
    [-1, Format::Q3_K.value.to_i32].each do |t|
      Kernels.dequant_row(t, w, x, 256).should be_false
      Kernels.gemv_any_host(t, w, x, x, 1, 1, 256).should be_false
    end
  end

  it "uses ties-to-even per Q8 block and falls back to fp32 on override or partial blocks" do
    previous = ENV["SHAINET_CPU_Q8"]?
    begin
      x = Slice(Float32).new(512, 0_f32)
      x[0], x[1], x[256], x[257] = 127_f32, 0.5_f32, 254_f32, -3_f32
      y = Slice(Float32).new(1)
      {Format::Q4_K, Format::Q6_K}.each do |type|
        block = kernel_block(type)
        w = Bytes.new(2 * block.size) { |i| block[i % block.size] }
        row = Slice(Float32).new(256)
        Kernels.dequant_row(type.value.to_i32, w.to_unsafe, row.to_unsafe, 256).should be_true
        [{"1", 512, -4_f32}, {"0", 512, -2.5_f32}, {"1", 258, -2.5_f32}].each do |setting, k, v|
          ENV["SHAINET_CPU_Q8"] = setting
          if type.q4_k?
            Kernels.gemv_q4k(x.to_unsafe, w.to_unsafe, y.to_unsafe, 1, 1, k).should be_true
          else
            Kernels.gemv_q6k(x.to_unsafe, w.to_unsafe, y.to_unsafe, 1, 1, k).should be_true
          end
          y[0].should eq(381 * row[0] + v * row[1])
        end
      end
    ensure
      ENV["SHAINET_CPU_Q8"] = previous
    end
  end

  it "keeps mixed K-block scales exact across tokens, columns and a partial batch" do
    m, n, k = 131, 7, 768
    x = SHAInet::SimpleMatrix.new(m, k)
    # Integral activations with a peak of 127 make Q8 quantization lossless.
    x.data.map_with_index! { |_, i| ((i * 71 + i // 13) % 7 - 3).to_f32 }
    m.times { |r| (k // 256).times { |b| x[r, b * 256] = r.even? ? 127_f32 : -127_f32 } }
    {Format::Q4_K, Format::Q6_K}.each do |type|
      bytes = SHAInet::GGUF::BLOCK_SIZE[type][0]
      data = Bytes.new(n * k // 256 * bytes) { |i| (i * 17 + i // 9).to_u8! }
      (data.size // bytes).times do |b|
        offset = b * bytes
        if type.q4_k?
          data[offset, 4].copy_from(Bytes[0, 32, 0, 40])
        else
          data[offset + 208, 2].copy_from(Bytes[0, 32])
        end
      end
      weight = SHAInet::GGUFHostMatrix.new(k, n, type, data.to_unsafe, data.size.to_u64, data)
      actual = weight.gemv(x)
      expected = SHAInet::SimpleMatrix.new(m, n)
      Kernels.gemv_any_host(type.value.to_i32, data.to_unsafe, x.data.to_unsafe, expected.data.to_unsafe, m, n, k)
      actual.data.should eq(expected.data)
    end
  end

  it "overwrites row-major SGEMM output across worker and column tile boundaries" do
    m, n, k = 5, 517, 137
    a = Slice(Float32).new(m * k) { |i| (i % 7 - 3).to_f32 }
    b = Slice(Float32).new(n * k) { |i| (i % 11 - 5).to_f32 }
    c = Slice(Float32).new(m * n, Float32::NAN)
    Kernels.sgemm(a.to_unsafe, b.to_unsafe, c.to_unsafe, m, n, k).should be_true
    c.each_with_index do |v, i|
      row, col = i.divmod(n)
      v.should eq(k.times.sum { |j| a[row * k + j] * b[j * n + col] })
    end
  end
end
