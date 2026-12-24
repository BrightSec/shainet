require "./spec_helper"

private def routed_layer(parts, experts, slots, pinned, router)
  d = 256
  moe = SHAInet::MoEFF.new(d, d, experts, 8, true)
  moe.router = router.to_cuda
  cache = SHAInet::GGUFExpertCache.new(parts, experts, slots, pinned)
  moe.experts.each_with_index do |ex, e|
    ex.gate_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 0, d, d)
    ex.up_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 1, d, d)
    ex.down_proj = SHAInet::GGUFCachedMatrix.new(cache, e, 2, d, d)
  end
  {moe, cache}
end

describe "Qwen4 device routing" do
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
