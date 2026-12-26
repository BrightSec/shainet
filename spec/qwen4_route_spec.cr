require "./spec_helper"

private def routed_layer(parts, experts, slots, pinned, router, reuse = false)
  d = 256
  moe = SHAInet::MoEFF.new(d, d, experts, 8, true)
  moe.router = router.to_cuda
  cache = SHAInet::GGUFExpertCache.new(parts, experts, slots, pinned, reuse: reuse)
  moe.experts.each_with_index do |ex, e|
    ex.gate_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 0, d, d)
    ex.up_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 1, d, d)
    ex.down_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 2, d, d)
  end
  {moe, cache}
end

describe "Qwen4 device routing" do
  it "lends cold slots without copying weights and keeps host and device routes coherent" do
    pending! "no slot routing kernel" unless SHAInet::CUDA.qwen4_route_slots_available?
    d, ne, slots = 256, 128, 80
    rng = Random.new(351)
    router = SHAInet::SimpleMatrix.new(d, ne)
    ne.times { |e| router[e // 8, e] = (e % 8 + 1).to_f32 }
    input = ->(rows : Int32, start : Int32) do
      x = SHAInet::SimpleMatrix.new(rows, d)
      rows.times { |r| x[r, start + r] = 1_f32 }
      x.to_cuda
    end
    layers = Array.new(2) do
      parts = Array.new(3) do
        w = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
        (ne * d).times { |i| w[i * 144, 4].fill(0x10_u8) }
        SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, (d * 144).to_u64)
      end
      ref, _ = routed_layer(parts, ne, ne, 0, router)
      gpu, cache = routed_layer(parts, ne, slots, ne, router, reuse: true)
      gpu.enable_device_routing(cache).should be_true
      cache.seed_prefill(Array.new(ne) { |e| ne - e })
      {ref, gpu, cache}
    end
    check = ->(layer : Int32, rows : Int32, start : Int32) do
      ref, gpu, _ = layers[layer]
      x = input.call(rows, start)
      gpu.forward_device_pairs(x).not_nil!.to_flat_array.should eq(ref.forward_device_pairs(x).not_nil!.to_flat_array)
    end
    check.call(0, 8, 0)
    check.call(1, 1, 0)
    caches = layers.map(&.[2])
    total = caches.sum(&.device_bytes)
    SHAInet::GGUFExpertCache.balance!(caches).should eq(16)
    caches.map(&.n_slots).should eq([96, 64])
    caches.sum(&.device_bytes).should eq(total)
    caches.sum(&.misses).should eq(0)

    # Fill some borrowed slots, read back with other slots still empty, then
    # make a host admission. A full swap in the donor must not alias them.
    check.call(0, 1, 10)
    caches[0].misses.should eq(8)
    caches[0].batch_ptr(80, 0).null?.should be_false
    caches[0].view(88, 0)
    check.call(0, 2, 10)
    caches[0].misses.should eq(16)
    check.call(1, 8, 8)
    check.call(0, 2, 10)
    caches[0].misses.should eq(16)
    check.call(1, 8, 0)
  end

  it "matches host prefill with tied routes, pinned misses and a partial final warp group" do
    pending! "no GPU route kernel" unless SHAInet::CUDA.qwen4_route_available?
    d, ne, rows = 256, 37, 19
    rng = Random.new(267)
    parts = Array.new(3) do
      w = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
      (ne * d).times { |i| w[i * 144, 4].fill(0x10_u8) }
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, (d * 144).to_u64)
    end
    router = SHAInet::SimpleMatrix.new(d, ne)
    router.data.map! { rng.rand(4).to_f32 }
    x = SHAInet::SimpleMatrix.new(rows, d)
    rows.times { |r| x[r, r] = 1_f32 }
    host, _ = routed_layer(parts, ne, ne, 0, router)
    gpu, cache = routed_layer(parts, ne, 8, ne, router)
    gpu.enable_device_routing(cache).should be_true
    input = x.to_cuda
    expected = host.forward_device_batch(input).not_nil!.to_flat_array
    gpu.forward_device_batch(input).not_nil!.to_flat_array.should eq(expected)
    cache.streamed.should be > 0
  end

  it "seeds the first prefill by demand, preserving the chosen projections across later prefills" do
    pending! "no reuse kernel" unless SHAInet::CUDA.qwen4_route_reuse_available?
    d, ne, slots = 256, 16, 8
    bytes = d * 144
    parts = Array.new(3) do |p|
      w = Bytes.new(ne * bytes) { |i| (p * ne + i // bytes).to_u8 }
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, bytes.to_u64)
    end
    cache = SHAInet::GGUFExpertCache.new(parts, ne, slots, ne, reuse: true)
    cache.seed_pending?.should be_true
    counts = Array.new(ne) { |i| i >= 9 ? i : 1 }
    cache.seed_prefill(counts)
    cache.seed_prefill(counts.reverse)
    cache.seed_pending?.should be_false
    ne.times do |e|
      3.times do |p|
        ptr = cache.batch_ptr(e, p)
        if e == 0 || e >= 9
          got = Bytes.new(bytes)
          SHAInet::CUDA.memcpy(got.to_unsafe.as(Pointer(Void)), ptr.as(Pointer(Void)), bytes.to_u64,
            SHAInet::CUDA::MemcpyKind::DeviceToHost).should eq(0)
          got.should eq(Bytes.new(bytes, (p * ne + e).to_u8))
        else
          ptr.null?.should be_true
        end
      end
    end
    partial = SHAInet::GGUFExpertCache.new(parts, ne, slots, slots, reuse: true)
    partial.reuse?.should be_false
    partial.batch_ptr(0, 0).null?.should be_false
  end

  it "retains staged weights after their last reader and protects recent decode hits" do
    pending! "no grouped reuse" unless SHAInet::CUDA.qwen4_route_reuse_available? && SHAInet::CUDA.mmq_grouped_available?
    d, ne, slots = 256, 32, 16
    rng = Random.new(236)
    parts = Array.new(3) do
      w = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
      (ne * d).times { |i| w[i * 144, 4].fill(0x10_u8) }
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, (d * 144).to_u64)
    end
    router = SHAInet::SimpleMatrix.new(d, ne)
    ne.times { |e| router[e // 8, e] = (1 + e % 8).to_f32 }
    ref, _ = routed_layer(parts, ne, ne, 0, router)
    gpu, cache = routed_layer(parts, ne, slots, ne, router, reuse: true)
    gpu.enable_device_routing(cache).should be_true
    cache.seed_prefill(Array.new(ne) { |e| e.in?(8...24) ? 1 : 0 })
    budget = cache.device_bytes
    input = ->(counts : Array(Int32)) do
      x = SHAInet::SimpleMatrix.new(counts.sum, d)
      r = 0
      counts.each_with_index do |n, col|
        n.times do
          x[r, col] = 1_f32
          r += 1
        end
      end
      x.to_cuda
    end
    prefill = ->(counts : Array(Int32)) do
      x = input.call(counts)
      expected = ref.forward_device_batch(x).not_nil!.to_flat_array
      gpu.forward_device_batch(x).not_nil!.to_flat_array.should eq(expected)
      x.free!
    end
    decode = ->(col : Int32) do
      x = input.call(Array.new(4) { |i| i == col ? 1 : 0 })
      expected = ref.forward_device_pairs(x).not_nil!.to_flat_array
      gpu.forward_device_pairs(x).not_nil!.to_flat_array.should eq(expected)
      x.free!
    end

    # Several groups reuse both staging buffers. IDs 0..7 run too early
    # to replace 8..15, while 24..31 can replace them after their last use.
    prefill.call([300, 220, 240, 264])
    cache.streamed.should eq(16)
    prefill.call([0, 0, 0, 10])
    if ENV["SHAINET_QWEN4_PREFILL_REUSE"]? == "0"
      cache.streamed.should eq(24)
      next
    end
    cache.streamed.should eq(16)
    decode.call(3)
    cache.misses.should eq(0)

    # Neither a long tail nor a single use in a short tail admits 0..7.
    # Repeated use can replace cold 16..23 but not recently decoded 24..31.
    prefill.call([65, 0, 0, 0])
    prefill.call([1, 0, 0, 9])
    prefill.call([10, 0, 0, 0])
    cache.streamed.should eq(40)
    decode.call(0)
    decode.call(3)
    cache.misses.should eq(0)

    # All slots are now recent. Even a repeated miss must stay transient.
    prefill.call([0, 10, 0, 0])
    cache.streamed.should eq(48)
    decode.call(0)
    decode.call(3)
    cache.misses.should eq(0)
    cache.device_bytes.should eq(budget)
  end

  it "protects late hits, promotes reused experts and keeps host fallback coherent" do
    pending! "no reuse kernel" unless SHAInet::CUDA.qwen4_route_reuse_available?
    d, ne, slots = 256, 16, 10
    rng = Random.new(40)
    parts = Array.new(3) do
      w = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
      (ne * d).times { |i| w[i * 144, 4].fill(0x10_u8) }
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, (d * 144).to_u64)
    end
    router = SHAInet::SimpleMatrix.new(d, ne)
    # 0 is initially the oldest slot and the last selection. The first
    # miss must not evict it. Then cycle through one-off experts.
    choices = [[10, 1, 2, 3, 4, 5, 6, 0], [11, 1, 2, 3, 4, 5, 6, 7],
               [12, 1, 2, 3, 4, 5, 6, 7], [13, 1, 2, 3, 4, 5, 6, 7]]
    choices.each_with_index do |ids, r|
      ids.each_with_index { |e, rank| router[r, e] = (8 - rank).to_f32 }
    end
    host, _ = routed_layer(parts, ne, ne, 0, router)
    gpu, cache = routed_layer(parts, ne, slots, ne, router, reuse: true)
    gpu.enable_device_routing(cache).should be_true
    choices.size.times do |i|
      x = SHAInet::SimpleMatrix.new(1, d)
      x[0, i] = 1_f32
      input = x.to_cuda
      gpu.forward_device_pairs(input).not_nil!.to_flat_array.should eq(host.forward_device_pairs(input).not_nil!.to_flat_array)
      cache.misses.should eq(1) if i.zero?
    end
    cache.batch_ptr(0, 0).null?.should be_false
    cache.batch_ptr(10, 0).null?.should be_true
    cache.view(14, 0)
    cache.view_resident(14, 2).dev_ptr.should eq(cache.batch_ptr(14, 2))
  end

  it "matches host top-8, expert order, eviction and counters across decode, verify and host transitions" do
    pending! "no GPU route kernel" unless SHAInet::CUDA.qwen4_route_available?
    d, ne = 256, 256
    rng = Random.new(17)
    parts = Array.new(3) do
      weights = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
      (ne * d).times do |i|
        weights[i * 144, 4].fill(0x10_u8)
      end
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, weights.to_unsafe, (d * 144).to_u64)
    end
    router = SHAInet::SimpleMatrix.new(d, ne)
    router.data.map! { (rng.rand - 0.5).to_f32 }
    ne.times { |e| router[0, e] = e >= 243 ? 1.0_f32 : 0.0_f32 }
    {64, ne}.each do |slots|
      host, reference = routed_layer(parts, ne, slots, 0, router)
      gpu, cache = routed_layer(parts, ne, slots, ne, router)
      gpu.enable_device_routing(cache).should be_true
      {1, 2, 8, 8, 1}.each_with_index do |rows, step|
        x = SHAInet::SimpleMatrix.new(rows, d)
        rows.times { |r| x[r, r == 0 ? 0 : step * 8 + r] = 1.0_f32 }
        input = x.to_cuda
        want = host.forward_device_pairs(input).not_nil!.to_flat_array
        before = SHAInet::CudaMatrix.sync_sources_stats["from_device:moe_router"]? || 0
        gpu.forward_device_pairs(input).not_nil!.to_flat_array.should eq(want)
        (SHAInet::CudaMatrix.sync_sources_stats["from_device:moe_router"]? || 0).should eq(before)
        next unless step == 2
        # A prefill-style lookup, followed by a host decode admission, must see
        # the current device-resident weights and update the next device LRU.
        ne.times { |e| cache.batch_ptr(e, 0).null?.should eq(reference.batch_ptr(e, 0).null?) }
        cache.view(155, 0)
        reference.view(155, 0)
      end
      cache.hits.should eq(reference.hits)
      cache.misses.should eq(reference.misses)
      ne.times { |e| cache.batch_ptr(e, 0).null?.should eq(reference.batch_ptr(e, 0).null?) }
    end
    partial, cache = routed_layer(parts, ne, 16, 16, router)
    partial.enable_device_routing(cache).should be_false
  end

  it "keeps all 64 pending experts valid across a full swap and a shared-expert exception" do
    pending! "no reuse kernel" unless SHAInet::CUDA.qwen4_route_reuse_available?
    d, ne, slots = 256, 256, 64
    rng = Random.new(512)
    parts = Array.new(3) do
      w = Bytes.new(ne * d * 144) { rng.rand(256).to_u8 }
      (ne * d).times { |i| w[i * 144, 4].fill(0x10_u8) }
      SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, w.to_unsafe, (d * 144).to_u64)
    end
    router = SHAInet::SimpleMatrix.new(d, ne)
    x = SHAInet::SimpleMatrix.new(8, d)
    8.times do |r|
      x[r, r] = 1_f32
      8.times { |j| router[r, 192 + 8 * r + j] = (j + 1).to_f32 }
    end
    input = x.to_cuda
    host, _ = routed_layer(parts, ne, ne, 0, router)
    gpu, cache = routed_layer(parts, ne, slots, ne, router, reuse: true)
    gpu.enable_device_routing(cache).should be_true
    expect_raises(Exception, "interrupted shared expert") do
      gpu.forward_device_pairs(input) { raise "interrupted shared expert" }
    end
    cache.misses.should eq(64)
    gpu.forward_device_pairs(input).not_nil!.to_flat_array.should eq(host.forward_device_pairs(input).not_nil!.to_flat_array)
    cache.hits.should eq(64)
  end
end

describe "Qwen4 cached MoE pair routing" do
  {true, false}.each do |normalize|
    it "keeps selected slots valid and counts each pair once (normalized: #{normalize})" do
      pending! "no CUDA pair kernels" unless SHAInet::CUDA.fully_available? && SHAInet::CUDA.moe_pairs_available?
      d, ne = 256, 4
      moe = SHAInet::MoEFF.new(d, d, ne, 2, normalize)
      router = SHAInet::SimpleMatrix.new(d, ne)
      logits = [{2, 2, 2, 3}, {2, 0, 3, 1}, {1, 2, 3, 0}]
      logits.each_with_index { |row, r| row.each_with_index { |v, e| router[r, e] = v.to_f32 } }
      moe.router = router.to_cuda

      # One Q4_K block per row, constant weight (e + 1) / 8 in all three projections.
      host = Bytes.new(ne * d * 144)
      (ne * d).times do |r|
        block = host[r * 144, 144]
        block[1] = 0x30_u8 # fp16 scale 0.125
        block[4, 4].fill(1_u8)
        block[12, 4].fill(1_u8)
        block[16, 128].fill(((r // d + 1) * 0x11).to_u8)
      end
      part = SHAInet::GGUFExpertCache::Part.new(d, d, SHAInet::GGUF::GGMLType::Q4_K, host.to_unsafe, (d * 144).to_u64)
      cache = SHAInet::GGUFExpertCache.new([part, part, part], ne, 3)
      moe.experts.each_with_index do |ex, e|
        ex.gate_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 0, d, d)
        ex.up_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 1, d, d)
        ex.down_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 2, d, d)
      end

      # [3, 0] (tie at the cutoff), [2, 0]. Loading 3 evicts 0 before it is selected.
      x = SHAInet::SimpleMatrix.new(2, d)
      x[0, 0] = x[1, 1] = 1.0_f32
      input = x.to_cuda
      2.times do |step|
        result = moe.forward_device_pairs(input).not_nil!
        cache.misses.should eq(2)
        cache.hits.should eq(2 + 4 * step)
        {3, 2}.each_with_index do |best, r|
          denom = normalize ? Math.exp(3.0) + Math.exp(2.0) : logits[r].sum { |v| Math.exp(v.to_f64) }
          expected = {best, 0}.sum do |e|
            w = (e + 1) / 8.0
            Math.exp(logits[r][e].to_f64) / denom * d * w**3 / (1.0 + Math.exp(-w))
          end
          result[r, 0].should be_close(expected, 1e-5)
        end
      end

      # [3, 0], [2, 1] cannot fit together. Leave the LRU untouched for fallback.
      x[1, 1] = 0.0_f32
      x[1, 2] = 1.0_f32
      moe.forward_device_pairs(x.to_cuda).should be_nil
      cache.misses.should eq(2)
      cache.hits.should eq(6)

      # Single-token decode reuses the larger metadata allocation with a different layout.
      single = moe.forward_device_pairs(x.slice_rows(0, 1).to_cuda).not_nil!
      single[0, 0].should eq(moe.forward_device_pairs(input).not_nil![0, 0])
      cache.misses.should eq(2)
      cache.hits.should eq(12)
    end
  end
end
