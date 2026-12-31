require "./spec_helper"

# Qwen4-35B-A3B (GGUF qwen4exp). The pieces below are checked against plain host arithmetic; the
# model as a whole against llama.cpp, by the gated example at the end (it needs the 30 GB GGUF).

private def sigmoid(x : Float64) : Float64
  1.0 / (1.0 + Math.exp(-x))
end

private def upload(v : Array(Float32), rows : Int32, cols : Int32) : SHAInet::CudaMatrix
  m = SHAInet::CudaMatrix.new(rows, cols)
  m.raw_data.to_unsafe.copy_from(v.to_unsafe, v.size)
  m.mark_host_modified!
  m.sync_to_device!("spec")
  m
end

private def download(m : SHAInet::CudaMatrix) : Array(Float32)
  m.mark_device_dirty!
  m.sync_from_device!("spec")
  m.raw_data.dup
end

private def close_to(a : Array(Float32), b : Array(Float64), tol = 1e-4)
  a.size.should eq(b.size)
  a.each_with_index { |v, i| v.to_f64.should be_close(b[i], tol * (1.0 + b[i].abs)) }
end

describe SHAInet::Qwen4Images do
  it "splices only intersecting image rows and advances text positions by the longest edge" do
    images = SHAInet::Qwen4Images.new
    first = SHAInet::SimpleMatrix.new(6, 2)
    first.data.size.times { |i| first.data[i] = i.to_f32 }
    images.spans[2] = SHAInet::Qwen4Image.new(3, 2, first)
    images.spans[10] = SHAInet::Qwen4Image.new(1, 2, SHAInet::SimpleMatrix.new(2, 2, 7_f32))
    chunk = SHAInet::SimpleMatrix.new(5, 2, -1_f32)
    images.inject!(chunk, 6)
    chunk.data.should eq([8, 9, 10, 11, -1, -1, -1, -1, 7, 7])
    images.position(1).should eq({1, 1, 1})
    images.position(7).should eq({2, 3, 4})
    images.position(8).should eq({5, 5, 5})
    images.position(11).should eq({7, 8, 7})
    images.position(12).should eq({9, 9, 9})
  end

  it "rejects a different cached image with identical pad IDs but allows new images after the prefix" do
    cached = SHAInet::Qwen4Images.new
    current = SHAInet::Qwen4Images.new
    image = SHAInet::Qwen4Image.new(1, 1, SHAInet::SimpleMatrix.new(1, 2))
    cached.spans[3] = image
    current.spans[3] = image
    current.spans[8] = image
    SHAInet::Qwen4Images.same_prefix?(cached, current, 8).should be_true
    current.spans[3] = SHAInet::Qwen4Image.new(1, 1, SHAInet::SimpleMatrix.new(1, 2, 1_f32))
    SHAInet::Qwen4Images.same_prefix?(cached, current, 8).should be_false
  end
end

describe SHAInet::Qwen4Stack do
  describe ".top_indices" do
    it "returns the k largest, ties to the lower index" do
      v = [1.0_f32, 5.0_f32, 3.0_f32, 5.0_f32, 0.0_f32, 5.0_f32]
      SHAInet::Qwen4Stack.top_indices(v, 2).sort.should eq([1, 3])
      SHAInet::Qwen4Stack.top_indices(v, 4).sort.should eq([1, 2, 3, 5])
      SHAInet::Qwen4Stack.top_indices(v, 10).should eq((0...6).to_a)
    end

    it "agrees with a sort on random scores" do
      rng = Random.new(7)
      20.times do
        v = Array(Float32).new(3000) { rng.rand.to_f32 }
        k = rng.rand(1..600)
        want = (0...v.size).to_a.sort_by { |i| {-v[i], i} }.first(k).sort
        SHAInet::Qwen4Stack.top_indices(v, k).sort.should eq(want)
      end
    end
  end

  describe "QSA" do
    it "scores host keys causally and preserves the partial block across rewind and restore" do
      data = Bytes.new(16)
      w = SHAInet::GGUFHostMatrix.new(2, 2, SHAInet::GGUF::GGMLType::F32, data.to_unsafe, 16_u64, data)
      norm = [1_f32, 1_f32]
      qsa = SHAInet::Qwen4Stack::QSA.new(w, w, norm, norm, 1, 2, 2, 1, 0, 10000.0, 1e-6_f32)
      qsa.append!([1_f32, 0_f32] * 2 + [0_f32, 1_f32] * 3)
      qsa.select([0_f32, 1_f32], 2).should eq([0, 1, 2])
      qsa.select([0_f32, 1_f32], 4).should eq([2, 3, 4])
      raw, pooled = qsa.raw.dup, qsa.pooled_host
      qsa.truncate!(3)
      qsa.pooled_host.size.should eq(2)
      qsa.append!([0_f32, 1_f32])
      qsa.pooled_host.should eq(pooled)
      qsa.clear!
      qsa.pooled_host.should be_empty
      qsa.restore!(raw, 2, pooled)
      qsa.select([1_f32, 0_f32], 4).should eq([0, 1, 4])
    end

    it "uses each host query's own V cells and rejects future cells before advancing the cache" do
      block = SHAInet::LlamaBlock.new(2, 1, 2)
      eye = SHAInet::SimpleMatrix.new(2, 2)
      eye[0, 0] = eye[1, 1] = 1_f32
      block.w_v = block.w_o = eye
      expect_raises(ArgumentError) { block.attend_cached(eye, [[1], nil]) }
      block.cached_length.should eq(0)
      block.attend_cached(eye, [nil, [0]]).data.should eq([1, 0, 1, 0])
      block.attend_cached(eye, [[1], [2]] of Array(Int32)?).data.should eq([0, 1, 1, 0])
    end

    it "goes sparse only past blocks * kpool + kpool - 1 tokens" do
      SHAInet::Qwen4Stack::QSA.sparse_at?(2050, 4, 512).should be_false
      SHAInet::Qwen4Stack::QSA.sparse_at?(2051, 4, 512).should be_true
    end
  end
end

describe "Qwen4 CUDA kernels" do
  it "rotates a partial image chunk by interleaved time, row and column, preserving the tail" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    rows = upload([1, 1, 1, 0, 0, 0, 7, 8].map(&.to_f32) * 2, 2, 8)
    freq = upload([1_f32, 1_f32, 1_f32], 1, 3)
    SHAInet::CUDA.qwen4_image_rope(rows.device_ptr.not_nil!, freq.device_ptr.not_nil!, 5, 2, 3, 2, 1, 8, 6)
    expected = [[5, 5, 7], [5, 6, 5]].flat_map do |positions|
      positions.map { |p| Math.cos(p) } + positions.map { |p| Math.sin(p) } + [7.0, 8.0]
    end
    close_to(download(rows), expected)
  end

  it "match the host arithmetic of llama.cpp's build_hc_mix / build_hc_combine" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_kernels_available?
    rng = Random.new(3)
    t, hc, d, lo = 3, 4, 64, 16
    x = Array(Float32).new(t * hc * d) { (rng.rand * 2 - 1).to_f32 }
    gamma = Array(Float32).new(hc * d) { (rng.rand + 0.5).to_f32 }
    eps = 1e-6_f32

    xn_ref = Array(Float64).new(t * hc * d, 0.0)
    (t * hc).times do |r|
      ss = (0...d).sum { |i| x[r * d + i].to_f64 ** 2 }
      inv = 1.0 / Math.sqrt(ss / d + eps)
      d.times { |i| xn_ref[r * d + i] = x[r * d + i] * inv * gamma[(r % hc) * d + i] }
    end
    xd = upload(x, t, hc * d)
    gd = upload(gamma, 1, hc * d)
    xn = SHAInet::CudaMatrix.new(t, hc * d)
    SHAInet::CUDA.qwen4_hc_norm(xd.device_ptr.not_nil!, gd.device_ptr.not_nil!, xn.device_ptr.not_nil!, t * hc, d, hc, eps).should be_true
    close_to(download(xn), xn_ref)

    ld = lo + hc
    li = Array(Float32).new(t * ld) { (rng.rand * 4 - 2).to_f32 }
    lid = upload(li, t, ld)
    lod = SHAInet::CudaMatrix.new(t, lo)
    wd = SHAInet::CudaMatrix.new(t, hc)
    SHAInet::CUDA.qwen4_hc_lo(lid.device_ptr.not_nil!, lod.device_ptr.not_nil!, wd.device_ptr.not_nil!, t, lo, hc, ld, 0.25_f32, true).should be_true
    lo_ref = [] of Float64
    w_ref = [] of Float64
    t.times do |r|
      lo.times { |j| v = li[r * ld + j] * 0.25; lo_ref << v * sigmoid(v) }
      hc.times { |s| w_ref << 2.0 * sigmoid(li[r * ld + lo + s] * 0.25) }
    end
    close_to(download(lod), lo_ref)
    close_to(download(wd), w_ref)

    gate = Array(Float32).new(t * hc * d) { (rng.rand * 2 - 1).to_f32 }
    gt = upload(gate, t, hc * d)
    xnh = upload(xn_ref.map(&.to_f32), t, hc * d)
    mixed = SHAInet::CudaMatrix.new(t, d)
    SHAInet::CUDA.qwen4_hc_mixed(xnh.device_ptr.not_nil!, gt.device_ptr.not_nil!, mixed.device_ptr.not_nil!, t, hc, d).should be_true
    mixed_ref = Array(Float64).new(t * d) do |k|
      r, i = k.divmod(d)
      (0...hc).sum { |s| xn_ref[(r * hc + s) * d + i] * sigmoid(gate[(r * hc + s) * d + i]) } / hc
    end
    close_to(download(mixed), mixed_ref)

    blk = Array(Float32).new(t * d) { (rng.rand * 2 - 1).to_f32 }
    bd = upload(blk, t, d)
    wts = w_ref.map(&.to_f32)
    wtd = upload(wts, t, hc)
    SHAInet::CUDA.qwen4_hc_combine(xd.device_ptr.not_nil!, bd.device_ptr.not_nil!, wtd.device_ptr.not_nil!, t, hc, d).should be_true
    comb_ref = Array(Float64).new(t * hc * d) do |k|
      r = k // (hc * d)
      s = (k // d) % hc
      x[k].to_f64 + blk[r * d + k % d].to_f64 * wts[r * hc + s]
    end
    close_to(download(xd), comb_ref)
  end

  it "adds the sigmoid-gated shared expert" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_kernels_available?
    rng = Random.new(5)
    t, d = 2, 300
    o = Array(Float32).new(t * d) { rng.rand.to_f32 }
    sh = Array(Float32).new(t * d) { rng.rand.to_f32 }
    x = Array(Float32).new(t * d) { (rng.rand - 0.5).to_f32 }
    g = Array(Float32).new(d) { (rng.rand - 0.5).to_f32 }
    od = upload(o, t, d)
    SHAInet::CUDA.qwen4_shared_gate_add(od.device_ptr.not_nil!, upload(sh, t, d).device_ptr.not_nil!,
      upload(x, t, d).device_ptr.not_nil!, upload(g, 1, d).device_ptr.not_nil!, t, d).should be_true
    want = Array(Float64).new(t * d) do |k|
      r = k // d
      gate = sigmoid((0...d).sum { |i| x[r * d + i].to_f64 * g[i] })
      o[k].to_f64 + sh[k].to_f64 * gate
    end
    close_to(download(od), want)
  end

  it "scores QSA blocks as the sum over heads of relu(q . k), scaled" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_kernels_available?
    rng = Random.new(9)
    n, heads, dim = 37, 4, 128
    pk = Array(Float32).new(n * dim) { (rng.rand - 0.5).to_f32 }
    q = Array(Float32).new(heads * dim) { (rng.rand - 0.5).to_f32 }
    out_d = SHAInet::CudaMatrix.new(1, n)
    SHAInet::CUDA.qwen4_qsa_scores(upload(pk, n, dim).device_ptr.not_nil!, upload(q, heads, dim).device_ptr.not_nil!,
      out_d.device_ptr.not_nil!, n, heads, dim, 0.125_f32).should be_true
    want = Array(Float64).new(n) do |j|
      (0...heads).sum { |h| Math.max(0.0, (0...dim).sum { |i| q[h * dim + i].to_f64 * pk[j * dim + i] }) } * 0.125
    end
    close_to(download(out_d), want)
  end

  it "gathers selected KV rows per head" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_kernels_available?
    heads, cap, rb = 2, 10, 12
    src = Bytes.new(heads * cap * rb) { |i| (i % 251).to_u8 }
    sel = [7, 0, 3]
    sp = Pointer(Void).null
    dp = Pointer(Void).null
    ip = Pointer(Void).null
    SHAInet::CUDA.malloc(pointerof(sp), src.size.to_u64)
    SHAInet::CUDA.malloc(pointerof(dp), (heads * sel.size * rb).to_u64)
    SHAInet::CUDA.malloc(pointerof(ip), (sel.size * 4).to_u64)
    SHAInet::CUDA.memcpy(sp, src.to_unsafe.as(Pointer(Void)), src.size.to_u64, SHAInet::CUDA::MemcpyKind::HostToDevice)
    SHAInet::CUDA.memcpy(ip, sel.to_unsafe.as(Pointer(Void)), (sel.size * 4).to_u64, SHAInet::CUDA::MemcpyKind::HostToDevice)
    SHAInet::CUDA.kv_gather_rows(dp.as(Pointer(UInt8)), sp.as(Pointer(UInt8)), ip.as(Pointer(Int32)), sel.size, heads, cap, sel.size, rb).should be_true
    got = Bytes.new(heads * sel.size * rb)
    SHAInet::CUDA.memcpy(got.to_unsafe.as(Pointer(Void)), dp, got.size.to_u64, SHAInet::CUDA::MemcpyKind::DeviceToHost)
    heads.times do |h|
      sel.each_with_index do |c, i|
        got[(h * sel.size + i) * rb, rb].should eq(src[(h * cap + c) * rb, rb])
      end
    end
    {sp, dp, ip}.each { |p| SHAInet::CUDA.free(p) }
  end
end

describe SHAInet::GGUFExpertCache do
  it "reads pinned and mapped projections correctly after alternating evictions" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    parts = [144, 288, 432].map_with_index do |n, part|
      data = Bytes.new(4 * n) { |i| (part * 10 + i // n).to_u8 }
      SHAInet::GGUFExpertCache::Part.new(256, n // 144, SHAInet::GGUF::GGMLType::Q4_K, data.to_unsafe, n.to_u64)
    end
    cache = SHAInet::GGUFExpertCache.new(parts, 4, 1, pin_count: 2)
    cache.pinned_bytes.should eq(2 * (144 + 288 + 432))
    parts.each_with_index do |p, i|
      cache.host_part(1, i).should eq(p.host + p.bytes)
      cache.host_part(2, i).should_not eq(p.host + 2 * p.bytes)
    end
    [2, 1, 3, 0, 2].each do |e|
      cache.view(e, 0)
      parts.each_with_index do |p, i|
        device = cache.view_resident(e, i).dev_ptr
        got = Bytes.new(p.bytes.to_i)
        SHAInet::CUDA.memcpy(got.to_unsafe.as(Pointer(Void)), device.as(Pointer(Void)), p.bytes,
          SHAInet::CUDA::MemcpyKind::DeviceToHost)
        got.should eq(Bytes.new(p.bytes.to_i, (10 * i + e).to_u8))
      end
    end
    cache.hits.should eq(0)
    cache.misses.should eq(5)
    expect_raises(Exception, /not resident/) { cache.view_resident(1, 0) }
  end

  it "serves every expert's bytes through an LRU of fewer slots" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    n_exp = 6
    k, n = 256, 4 # one Q4_K block per row
    bytes = (n * 144).to_u64
    host = Bytes.new((bytes * n_exp).to_i32) { |i| (i * 7 % 256).to_u8 }
    part = SHAInet::GGUFExpertCache::Part.new(k, n, SHAInet::GGUF::GGMLType::Q4_K, host.to_unsafe, bytes)
    cache = SHAInet::GGUFExpertCache.new([part], n_exp, 3)
    order = [0, 1, 2, 4, 0, 5, 4, 3, 1]
    order.each do |e|
      v = cache.view(e, 0)
      got = Bytes.new(bytes.to_i32)
      SHAInet::CUDA.memcpy(got.to_unsafe.as(Pointer(Void)), v.dev_ptr.as(Pointer(Void)), bytes, SHAInet::CUDA::MemcpyKind::DeviceToHost)
      got.should eq(host[e * bytes.to_i32, bytes.to_i32])
    end
    # 0, 1, 2 start resident: 4 misses (evicts 0), 0 misses (evicts 1), 5 misses (evicts 2),
    # 4 hits, 3 misses (evicts 0), 1 misses.
    cache.misses.should eq(5)
    cache.hits.should eq(4)
  end
end

describe "MTP draft argmax" do
  it "matches first-maximum selection across thread boundaries, including NaNs" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    dst = SHAInet::CudaMatrix.new(1, 1)
    row = Array(Float32).new(1031, -10_f32)
    row[12] = Float32::NAN
    row[255] = row[1024] = -1_f32
    {255, 0}.each do |expected|
      row[0] = Float32::NAN if expected == 0
      logits = upload(row, 1, row.size)
      SHAInet::CUDA.draft_argmax(logits.device_ptr.not_nil!, row.size,
        dst.device_ptr.not_nil!.as(Pointer(Int32))).should eq(expected)
    end
  end
end

private class PLEProbe < SHAInet::Qwen4Stack
  def check_lookup(p : PLE, start : Int32, rows : Int32)
    expected = ple_inputs(p, start, rows)
    actual = ple_short_inputs(p, start, rows).as(SHAInet::CudaMatrix)
    actual.sync_from_device!("spec")
    actual.raw_data.should eq(expected.data)
  end

  def compare_ordered(p : PLE, res : Array(Float32), t : Int32, keep : Int32)
    initial = p.hist.dup
    expected = res.dup
    ple_forward(p, expected, t, 0)
    pending = p.verify_padded.try(&.dup)
    p.commit!(keep) if pending
    history = p.hist.dup

    p.hist = initial
    device = SHAInet::SimpleMatrix.new(t, res.size // t)
    device.data.to_unsafe.copy_from(res.to_unsafe, res.size)
    out_dev = device.to_cuda
    case ENV["SHAINET_QWEN4_PLE_DECODE"]?
    when nil, "ordered"
      ple_forward_device(p, out_dev, t, 0).should be_true
    else
      ple_forward_device(p, out_dev, t, 0).should be_false if ENV["SHAINET_QWEN4_PLE_DECODE"] == "0"
      ple_forward_device(p, out_dev, t, 0, decode: false, ordered: true).should be_true
    end
    out_dev.sync_from_device!("spec")
    out_dev.raw_data.should eq(expected)
    # A host inspection can materialize a pending window before commit.
    p.verify_padded.should eq(pending) if t == 2
    p.commit!(keep) if pending
    p.hist.should eq(history)
    out_dev.free!
  end

  def compare_ple(p : PLE, res : Array(Float32), t : Int32)
    initial = p.hist.dup
    expected = res.dup
    ple_forward(p, expected, t, 0)
    history = p.hist.dup
    pending = p.verify_padded
    if SHAInet::GatedDeltaNetBlock.verify? && device_capable?
      before = SHAInet::CudaMatrix.sync_stats[:matrix_creation_count]
      repeated = res.dup
      ple_forward(p, repeated, t, 0)
      repeated.should eq(expected)
      SHAInet::CudaMatrix.sync_stats[:matrix_creation_count].should eq(before)
    end
    p.hist = initial.dup
    p.verify_padded = nil
    device = SHAInet::SimpleMatrix.new(t, res.size // t)
    device.data.to_unsafe.copy_from(res.to_unsafe, res.size)
    out_dev = device.to_cuda
    ple_forward_device(p, out_dev, t, 0, decode: true, ordered: false).should be_true
    out_dev.sync_from_device!("spec")
    expected.each_with_index { |v, i| out_dev.raw_data[i].should be_close(v, 1e-4) }
    history.each_with_index { |v, i| p.hist[i].should be_close(v, 1e-4) }
    if pending
      got = p.verify_padded.not_nil!
      pending.each_with_index { |v, i| got[i].should be_close(v, 1e-4) }
    else
      p.verify_padded.should be_nil
    end
  end
end

describe "Qwen4 short PLE" do
  it "decodes IQ4_NL identically from staged rows and direct pinned lookups across EOS and missing context" do
    pending! "no CUDA lookup" unless SHAInet::CUDA.qwen4_ple_ordered_available? && SHAInet::CUDA.qwen4_route_available? &&
                                     SHAInet::CPUKernels.available?
    rng = Random.new(763)
    table = rng.random_bytes(16 * 7 * 72)
    (table.size // 18).times { |i| table[i * 18 + 1] = 0x20_u8 }
    pin = SHAInet::PinnedWeights.allocate_bytes(table.size.to_u64).not_nil!
    pin.ptr.copy_from(table.to_unsafe, table.size)
    weight = SHAInet::DenseCudaWeight.from_simple(SHAInet::SimpleMatrix.new(1, 1))
    head = SHAInet::Qwen4Stack::HC.new([1_f32], weight, weight, 1, false)
    stack = PLEProbe.new(1, 1, 1e-6_f32, [] of SHAInet::Qwen4Stack::Layer, head)
    stack.history.concat([3, 7, 11, 9, 2, -1, 8, 4, 11, 6, 1])
    {nil, pin}.each do |ram|
      p = SHAInet::Qwen4Stack::PLE.new(weight, weight, [1_f32], [1_f32], [1_f32], [1_f32, 2_f32], 2, 3,
        table.to_unsafe, SHAInet::GGUF::GGMLType::IQ4_NL, 72_i64, 128, 8, 3, 11,
        [UInt64::MAX, 19_u64, 547_u64], Array.new(16) { |i| i.to_u64 * 7 }, Array.new(16, 7_u64), 1, ram)
      stack.check_lookup(p, 0, 1)
      stack.check_lookup(p, 1, 4)
      stack.check_lookup(p, 3, 8)
    end
  end

  it "preserves ordered host reductions and partial convolution history at Qwen4 width" do
    pending! "no ordered PLE" unless SHAInet::CUDA.qwen4_ple_ordered_available? && SHAInet::CPUKernels.available?
    rng = Random.new(730)
    d, hc = 2048, 4
    w = d * hc
    random = ->(n : Int32) { Array.new(n) { (rng.rand - 0.5).to_f32 } }
    weight = ->(cols : Int32) do
      m = SHAInet::SimpleMatrix.new(32, cols)
      m.data.map! { (rng.rand - 0.5).to_f32 }
      SHAInet::DenseCudaWeight.from_simple(m)
    end
    table = rng.random_bytes(4 * 18)
    4.times { |i| table[i * 18 + 1] = 0x20_u8 }
    key, value = weight.call(w), weight.call(d)
    p = SHAInet::Qwen4Stack::PLE.new(key, value, random.call(w), random.call(w), random.call(w), random.call(w * 4), 4, 3,
      table.to_unsafe, SHAInet::GGUF::GGMLType::IQ4_NL, 18_i64, 32, 1, 2, 0, [1_u64, 3_u64], [0_u64], [4_u64], w)
    p.hist = random.call(w * 9)
    head = SHAInet::Qwen4Stack::HC.new(p.norm_key, key, value, 1, false)
    stack = PLEProbe.new(d, hc, 1e-6_f32, [] of SHAInet::Qwen4Stack::Layer, head)
    stack.history.concat([1, 2, 0, 3, 4, 5, 6, 7])
    prev = SHAInet::GatedDeltaNetBlock.verify?
    begin
      {1, 4, 2, 8, 3}.each do |rows|
        SHAInet::GatedDeltaNetBlock.verify = rows > 1
        stack.compare_ordered(p, random.call(rows * w), rows, Math.min(2, rows))
      end
      p.reset!
      p.hist.all?(&.zero?).should be_true
      p.verify_padded.should be_nil
    ensure
      SHAInet::GatedDeltaNetBlock.verify = prev
    end
  end

  it "matches the host residual and pending history for decode and speculative rows" do
    pending! "no PLE kernels" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_ple_device_available? && SHAInet::CPUKernels.available?
    rng = Random.new(43)
    d, hc = 32, 2
    w = d * hc
    weight = ->(cols : Int32) do
      m = SHAInet::SimpleMatrix.new(32, cols)
      m.data.map! { (rng.rand - 0.5).to_f32 }
      SHAInet::DenseCudaWeight.from_simple(m)
    end
    gamma = Array.new(w, 1_f32)
    conv = Array.new(w * 3) { (rng.rand - 0.5).to_f32 }
    table = Bytes.new(18 * 4) { rng.rand(256).to_u8 }
    4.times { |i| table[i * 18] = 0_u8; table[i * 18 + 1] = 0x20_u8 }
    key, value = weight.call(w), weight.call(d)
    p = SHAInet::Qwen4Stack::PLE.new(key, value, gamma, gamma, gamma, conv, 3, 2,
      table.to_unsafe, SHAInet::GGUF::GGMLType::IQ4_NL, 18_i64, 32, 1, 2, 0, [1_u64, 3_u64], [0_u64], [4_u64], w)
    head = SHAInet::Qwen4Stack::HC.new(gamma, key, value, 1, false)
    stack = PLEProbe.new(d, hc, 1e-6_f32, [] of SHAInet::Qwen4Stack::Layer, head)
    stack.history.concat([1, 2])
    prev = SHAInet::GatedDeltaNetBlock.verify?
    begin
      {1, 2}.each do |t|
        SHAInet::GatedDeltaNetBlock.verify = t == 2
        stack.compare_ple(p, Array.new(t * w) { rng.rand.to_f32 }, t)
      end
    ensure
      SHAInet::GatedDeltaNetBlock.verify = prev
    end
  end
end

describe "MoEFF#forward_device_pairs" do
  it "matches the per-expert decode path, row by row" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.moe_pairs_available?
    d, ff, n_exp, top_k = 256, 256, 4, 2
    rng = Random.new(11)
    # Q4_K rows with small, finite fp16 scales (0x211F ~ 0.01) and random quants.
    q4k = ->(rows : Int32) do
      b = Bytes.new(rows * 144) { rng.rand(256).to_u8 }
      rows.times do |r|
        o = r * 144
        b[o] = 0x1F_u8
        b[o + 1] = 0x21_u8
        b[o + 2] = 0x1F_u8
        b[o + 3] = 0x21_u8
      end
      b
    end
    moe = SHAInet::MoEFF.new(d, ff, n_exp, top_k, true)
    router = SHAInet::SimpleMatrix.new(d, n_exp)
    router.data.map! { (rng.rand - 0.5).to_f32 }
    moe.router = router.to_cuda
    keep = [] of Bytes
    n_exp.times do |e|
      g, u, dn = q4k.call(ff), q4k.call(ff), q4k.call(d)
      keep << g << u << dn
      ex = moe.experts[e]
      ex.gate_proj = SHAInet::GGUFMatrix.new(d, ff, SHAInet::GGUF::GGMLType::Q4_K, g.to_unsafe, g.size)
      ex.up_proj = SHAInet::GGUFMatrix.new(d, ff, SHAInet::GGUF::GGMLType::Q4_K, u.to_unsafe, u.size)
      ex.down_proj = SHAInet::GGUFMatrix.new(ff, d, SHAInet::GGUF::GGMLType::Q4_K, dn.to_unsafe, dn.size)
    end
    t = 3
    xs = Array(Float32).new(t * d) { (rng.rand - 0.5).to_f32 }
    got = download(moe.forward_device_pairs(upload(xs, t, d)).not_nil!)
    t.times do |r|
      row = download(moe.forward_device_row(upload(xs[r * d, d], 1, d)))
      d.times { |i| got[r * d + i].should be_close(row[i], 1e-3 * (1.0 + row[i].abs)) }
    end
  end
end

# Q4_K rows with small, finite fp16 scales (0x211F ~ 0.01) and random quants.
private def q4k_rows(rows : Int32, cols : Int32, rng : Random) : Bytes
  per = cols // 256 * 144
  b = Bytes.new(rows * per) { rng.rand(256).to_u8 }
  (rows * cols // 256).times do |blk|
    o = blk * 144
    b[o] = 0x1F_u8
    b[o + 1] = 0x21_u8
    b[o + 2] = 0x1F_u8
    b[o + 3] = 0x21_u8
  end
  b
end

describe SHAInet::GGUFMoEGrouped do
  # A prefill slice through the grouped int8 GEMMs against one GEMM chain per expert, with resident
  # experts and with an expert cache of fewer slots (the uncached ones go through the copy buffers).
  {nil, 0, 2, 8}.each do |pinned|
    it "matches the per-expert prefill path#{pinned ? " with #{pinned} pinned experts" : ""}" do
      pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.mmq_grouped_available?
      d, ff, n_exp, top_k = 256, 512, 8, 2
      rng = Random.new(5)
      moe = SHAInet::MoEFF.new(d, ff, n_exp, top_k, true)
      router = SHAInet::SimpleMatrix.new(d, n_exp)
      router.data.map! { (rng.rand - 0.5).to_f32 }
      moe.router = router.to_cuda
      parts = [{d, ff}, {d, ff}, {ff, d}].map { |(k, n)| {k, n, q4k_rows(n_exp * n, k, rng)} }
      cache = nil
      if pinned
        list = parts.map do |(k, n, b)|
          SHAInet::GGUFExpertCache::Part.new(k, n, SHAInet::GGUF::GGMLType::Q4_K, b.to_unsafe, (b.size // n_exp).to_u64)
        end
        cache = SHAInet::GGUFExpertCache.new(list, n_exp, 3, pinned)
        cache.pinned_bytes.should be > 0 if pinned > 0
      end
      n_exp.times do |e|
        ws = parts.map_with_index do |(k, n, b), pi|
          if c = cache
            SHAInet::GGUFCachedMatrix.new(c, e, pi, k, n).as(SHAInet::QuantizedWeight)
          else
            per = b.size // n_exp
            SHAInet::GGUFMatrix.new(k, n, SHAInet::GGUF::GGMLType::Q4_K, b.to_unsafe + e * per, per).as(SHAInet::QuantizedWeight)
          end
        end
        moe.experts[e].gate_proj = ws[0]
        moe.experts[e].up_proj = ws[1]
        moe.experts[e].down_proj = ws[2]
      end
      t = 77
      xs = Array(Float32).new(t * d) { (rng.rand - 0.5).to_f32 }
      SHAInet::GGUFMoEGrouped.enabled = true
      got = download(moe.forward_device_batch(upload(xs, t, d)).not_nil!)
      begin
        SHAInet::GGUFMoEGrouped.enabled = false
        want = download(moe.forward_device_batch(upload(xs, t, d)).not_nil!)
      ensure
        SHAInet::GGUFMoEGrouped.enabled = true
      end
      scale = want.max_of(&.abs)
      got.each_with_index { |v, i| v.should be_close(want[i], 1e-4 * scale) }
      cache.try(&.misses).should eq(0) if pinned # the batched paths stream misses, never admit them
    end
  end
end

# A gated GQA attention layer with Q4_K weights, so the device attention paths take it.
private def q4k_attention_block(d : Int32, heads : Int32, kv_heads : Int32, head_dim : Int32, seed : Int32) : SHAInet::LlamaBlock
  rng = Random.new(seed)
  blk = SHAInet::LlamaBlock.new(d, heads, 1, 1e-6, 10000.0, kv_heads, head_dim, allocate: false)
  w = ->(k : Int32, n : Int32) do
    b = q4k_rows(n, k, rng)
    SHAInet::GGUFMatrix.new(k, n, SHAInet::GGUF::GGMLType::Q4_K, b.to_unsafe, b.size)
  end
  blk.w_q = w.call(d, heads * head_dim)
  blk.w_gate_attn = w.call(d, heads * head_dim)
  blk.w_k = w.call(d, kv_heads * head_dim)
  blk.w_v = w.call(d, kv_heads * head_dim)
  blk.w_o = w.call(heads * head_dim, d)
  blk.kv_max_context = 4096
  blk
end

describe "LlamaBlock#attend_cached_device_rows_selected" do
  it "keeps independent GGUF projections bit-identical across an eight-row device verify window" do
    pending! "no QSA decode kernels" unless SHAInet::CUDA.qwen4_qsa_decode_available?
    d, rows = 256, 8
    block = q4k_attention_block(d, 4, 2, 128, 42)
    pending! "unsupported cache" unless block.qsa_decode_capable?
    rng = Random.new(17)
    input = Array.new(d * rows) { (rng.rand - 0.5).to_f32 }
    # Every query sees its own causal prefix.
    table = SHAInet::CudaMatrix.new(rows, rows + 1)
    ptr = table.raw_data.to_unsafe.as(Pointer(Int32))
    rows.times do |r|
      ptr[r] = r + 1
      (r + 1).times { |j| ptr[rows + r * rows + j] = j }
    end
    table.mark_host_modified!
    table.sync_to_device!("spec")
    addr = table.device_ptr.not_nil!.as(Pointer(Int32))
    sel = SHAInet::CUDA::QSASelection.new(addr + rows, addr, rows)
    result = SHAInet::CudaMatrix.new(rows, d)
    block.attend_verify_selected(upload(input, rows, d), result, sel).should be_true
    block.truncate_cache!(0)
    row = SHAInet::CudaMatrix.new(1, d)
    want = (0...rows).flat_map do |r|
      block.attend_cached_device_selected(upload(input[r * d, d], 1, d), row, sel.row(r)).should be_true
      download(row)
    end
    download(result).should eq(want)
  end

  {"f16", "q4"}.each do |dtype|
    it "matches one selected row at a time (#{dtype} cache)" do
      pending! "no CUDA" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.qwen4_selected_attention_available?
      prev = ENV["SHAINET_KV_DTYPE"]?
      ENV["SHAINET_KV_DTYPE"] = dtype
      begin
        d, heads, kv_heads, head_dim = 256, 4, 2, 128
        a = q4k_attention_block(d, heads, kv_heads, head_dim, 3)
        b = q4k_attention_block(d, heads, kv_heads, head_dim, 3)
        rng = Random.new(8)
        dense, sparse = 700, 12
        x0 = Array(Float32).new(dense * d) { (rng.rand - 0.5).to_f32 }
        {a, b}.each do |blk|
          out0 = SHAInet::CudaMatrix.new(dense, d)
          blk.attend_cached_device(upload(x0, dense, d), out0).should be_true
        end
        xs = Array(Float32).new(sparse * d) { (rng.rand - 0.5).to_f32 }
        # Selections of varied sizes, two of them past one 512-key split, each ending at its own cell.
        sels = Array(Array(Int32)).new(sparse) do |r|
          p = dense + r
          n = [5, 40, 600, 130, 1, 520][r % 6]
          cells = (0...p).to_a.shuffle(rng).first(n - 1).sort!
          cells << p
        end
        want = [] of Float32
        sparse.times do |r|
          o = SHAInet::CudaMatrix.new(1, d)
          a.attend_cached_device_selected(upload(xs[r * d, d], 1, d), o, sels[r]).should be_true
          want.concat(download(o))
        end
        got_m = SHAInet::CudaMatrix.new(sparse, d)
        b.attend_cached_device_rows_selected(upload(xs, sparse, d), got_m, sels).should be_true
        got = download(got_m)
        # The batched projections read int8 activations where one row reads fp32, so compare by
        # direction per row.
        sparse.times do |r|
          dot = na = nb = 0.0
          d.times do |i|
            g = got[r * d + i].to_f64
            w = want[r * d + i].to_f64
            dot += g * w
            na += g * g
            nb += w * w
          end
          # A one-cell row is its own V, which carries the whole projection difference (0.998).
          # The others read cells both blocks wrote identically: 0.999999 here, and below 0.993 with
          # each row given the next row's selection.
          (dot / Math.sqrt(na * nb)).should be > (sels[r].size == 1 ? 0.99 : 0.9999)
        end
        b.cached_length.should eq(dense + sparse)
      ensure
        prev ? (ENV["SHAINET_KV_DTYPE"] = prev) : ENV.delete("SHAINET_KV_DTYPE")
      end
    end
  end
end

describe "CPU reference dequant" do
  it "reads Q8_0 and IQ4_NL blocks" do
    pending! "no CPU kernels" unless SHAInet::CPUKernels.available?
    q8 = Bytes.new(34)
    q8[0] = 0x00_u8
    q8[1] = 0x3c_u8 # fp16 1.0
    32.times { |j| q8[2 + j] = (j - 16).to_i8!.to_u8! }
    buf = Pointer(Float32).malloc(32)
    SHAInet::CPUKernels.dequant_row(SHAInet::GGUF::GGMLType::Q8_0.value.to_i32, q8.to_unsafe, buf, 32).should be_true
    32.times { |j| buf[j].should eq((j - 16).to_f32) }

    nl = Bytes.new(18)
    nl[0] = 0x00_u8
    nl[1] = 0x40_u8 # fp16 2.0
    16.times { |j| nl[2 + j] = ((j & 0xf) | ((15 - j) << 4)).to_u8 }
    table = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    SHAInet::CPUKernels.dequant_row(SHAInet::GGUF::GGMLType::IQ4_NL.value.to_i32, nl.to_unsafe, buf, 32).should be_true
    9.times do |j|
      buf[j].should eq(2.0_f32 * table[j])
      buf[j + 16].should eq(2.0_f32 * table[15 - j])
    end
  end
end

# The whole model against llama.cpp: its greedy continuation of "The capital of France is" (llama.cpp
# 9cc2807, CPU, the same IQ3_S file) is [11751, 13, 561, 6511, 314, 9338, 369, 524, 53347, 13, 14833,
# 11, 11751, 369, 524, 53347], " Paris. The capital of France is not Lyon. Therefore, Paris is not
# Lyon". Token 8 is close between " Lyon" and " London": the int8-activation and fp32 expert paths
# pick different ones, so the check is the first eight tokens and that the ninth is one of the pair. Set QWEN4_GGUF to the first shard to run it; tagged perf, as it loads 30 GB.
describe "Qwen4-35B-A3B", tags: "perf" do
  it "greedy-decodes what llama.cpp does" do
    path = ENV["QWEN4_GGUF"]?
    pending! "set QWEN4_GGUF to the Qwen4-35B-A3B GGUF" unless path && File.exists?(path)
    before = SHAInet::CudaMatrix.sync_stats[:matrix_creation_count]
    net = SHAInet::HFLoader.load_gguf_qwen4(path)
    net.use_kv_cache = true
    toks = [760, 6511, 314, 9338, 369]
    gen = [] of Int32
    9.times do
      x = SHAInet::SimpleMatrix.new(toks.size, 1)
      toks.each_with_index { |id, i| x[i, 0] = id.to_f32 }
      o = net.run(x, stealth: true)
      r = o.rows - 1
      best = 0
      o.cols.times { |c| best = c if o[r, c] > o[r, best] }
      gen << best
      toks = [best]
    end
    gen[0, 8].should eq([11751, 13, 561, 6511, 314, 9338, 369, 524])
    [53347, 6924].should contain(gen[8])
    SHAInet::CudaMatrix.sync_stats[:matrix_creation_count].should eq(before) unless SHAInet::CUDA.fully_available?
  end
end
