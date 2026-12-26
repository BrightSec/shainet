require "./spec_helper"

describe SHAInet::DFlash2 do
  it "drafts from the longest recent suffix including the anchor, preferring newer ties" do
    suffix = (1..11).to_a
    first = suffix + [12, 13, 14, 15]
    second = suffix + [12, 21, 22, 23]
    history = first + second + suffix
    SHAInet::DFlash2.lookup(history, 12, 3).should eq([21, 22, 23])
    SHAInet::DFlash2.lookup(history, 12, 1).should eq([21])
    SHAInet::DFlash2.lookup(history, 99, 3).should be_nil
    longer = [42] + first + second + [42] + suffix
    SHAInet::DFlash2.lookup(longer, 12, 3).should eq([13, 14, 15])
  end

  it "declines short, incomplete and expired matches and handles overlapping repeats" do
    suffix = (1..11).to_a
    prefix = suffix + [12, 13, 14, 15]
    SHAInet::DFlash2.lookup(prefix + suffix[1..], 12, 3).should be_nil
    SHAInet::DFlash2.lookup(Array.new(18, 7), 7, 7).should be_nil
    SHAInet::DFlash2.lookup(prefix + Array.new(4096, 0) + suffix, 12, 3).should be_nil
    SHAInet::DFlash2.lookup([] of Int32, 12, 3).should be_nil
    SHAInet::DFlash2.lookup(Array.new(19, 7), 7, 7).should eq(Array.new(7, 7))
  end

  it "matches four separate Q5_K projections for each fused decode and verify width" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    rng = Random.new(544)
    weights = [2048, 2048, 4096, 4096].map do |cols|
      data = rng.random_bytes(cols * 8 * 176)
      (cols * 8).times do |i|
        data[i * 176 + 1] = 0x16_u8
        data[i * 176 + 3] = 0x14_u8
      end
      SHAInet::GGUFMatrix.new(2048, cols, SHAInet::GGUF::GGMLType::Q5_K, data.to_unsafe, data.size)
    end
    (1..8).each do |rows|
      input = SHAInet::SimpleMatrix.new(rows, 2048)
      input.data.map! { (rng.rand - 0.5).to_f32 }
      x = input.to_cuda
      outputs = weights.map { |w| SHAInet::CudaMatrix.new(rows, w.cols) }
      ran = SHAInet::CUDA.qwen4_gdn_q5(x.device_ptr.not_nil!, weights[0].dev_ptr, weights[1].dev_ptr,
        weights[2].dev_ptr, weights[3].dev_ptr, outputs[0].device_ptr.not_nil!, outputs[1].device_ptr.not_nil!,
        outputs[2].device_ptr.not_nil!, outputs[3].device_ptr.not_nil!, rows)
      pending! "no fused GDN kernel" unless ran
      weights.each_with_index do |w, i|
        expected = SHAInet::GGUFMatrix.with_decode_rows { w.gemv(x) }
        outputs[i].mark_device_dirty!
        outputs[i].to_flat_array.should eq(expected.to_flat_array)
        outputs[i].free!
        expected.free!
      end
      x.free!
    end
    weights.each(&.free!)
  end

  it "computes both GDN gate projections with the scalar reduction for the whole block" do
    pending! "no DFlash2 CUDA kernels" unless SHAInet::CUDA.dflash2_available?
    rng = Random.new(751)
    rows, d, heads = 8, 2048, 32
    random_matrix = ->(m : Int32, n : Int32) do
      x = SHAInet::SimpleMatrix.new(m, n)
      x.data.map! { (rng.rand - 0.5).to_f32 }
      x.to_cuda
    end
    x = random_matrix.call(rows, d)
    wa = random_matrix.call(d, heads)
    wb = random_matrix.call(d, heads)
    a, b, ref_a, ref_b = Array.new(4) { SHAInet::CudaMatrix.new(rows, heads) }
    SHAInet::CUDA.dflash2_gates(x.device_ptr.not_nil!, wa.device_ptr.not_nil!, wb.device_ptr.not_nil!,
      a.device_ptr.not_nil!, b.device_ptr.not_nil!, d, heads, rows).should be_true
    rows.times do |r|
      SHAInet::CUDA.gdn_ab_proj(x.device_ptr.not_nil! + r * d, wa.device_ptr.not_nil!, wb.device_ptr.not_nil!,
        ref_a.device_ptr.not_nil! + r * heads, ref_b.device_ptr.not_nil! + r * heads, d, heads).should be_true
    end
    {a, b, ref_a, ref_b}.each(&.mark_device_dirty!)
    a.to_flat_array.should eq(ref_a.to_flat_array)
    b.to_flat_array.should eq(ref_b.to_flat_array)
  end

  it "projects Q5_K and Q6_K verify rows exactly like independent decode steps" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    rng = Random.new(1337)
    d, cols = 512, 25
    input = SHAInet::SimpleMatrix.new(8, d)
    input.data.map! { (rng.rand - 0.5).to_f32 }
    {SHAInet::GGUF::GGMLType::Q5_K, SHAInet::GGUF::GGMLType::Q6_K}.each do |type|
      size, values = SHAInet::GGUF::BLOCK_SIZE[type]
      blocks = cols * d // values
      data = Bytes.new(blocks * size) { rng.rand(256).to_u8 }
      blocks.times do |b|
        if type.q5_k?
          data[b * size, 4].fill(0x21_u8)
        else
          data[b * size + 208, 2].fill(0x21_u8)
        end
      end
      weight = SHAInet::GGUFMatrix.new(d, cols, type, data.to_unsafe, data.size)
      want = (0...8).flat_map { |i| weight.gemv(input.slice_rows(i, 1).to_cuda).to_flat_array }
      {2, 3, 4, 8}.each do |rows|
        x = input.slice_rows(0, rows).to_cuda
        got = SHAInet::GGUFMatrix.with_decode_rows { weight.gemv(x) }
        got.to_flat_array.should eq(want.first(rows * cols))
      end
    end
  end

  it "preserves scalar Q6_K reductions for four and eight rows at Qwen4 projection widths" do
    pending! "no CUDA" unless SHAInet::CUDA.fully_available?
    rng = Random.new(506)
    [{2048, 512}, {512, 2048}, {256, 8192}, {4096, 2048}, {2048, 4096}].each do |(k, n)|
      input = SHAInet::SimpleMatrix.new(8, k)
      input.data.map! { (rng.rand - 0.5).to_f32 }
      blocks = n * (k // 256)
      data = rng.random_bytes(blocks * 210)
      blocks.times { |b| data[b * 210 + 209] = 0x21_u8 }
      weight = SHAInet::GGUFMatrix.new(k, n, SHAInet::GGUF::GGMLType::Q6_K, data.to_unsafe, data.size)
      want = (0...8).flat_map { |r| weight.gemv(input.slice_rows(r, 1).to_cuda).to_flat_array }
      {4, 8}.each do |rows|
        x = input.slice_rows(0, rows).to_cuda
        got = SHAInet::GGUFMatrix.with_decode_rows { weight.gemv(x) }
        got.to_flat_array.should eq(want.first(rows * n))
        x.free!
        got.free!
      end
      weight.free!
    end
  end

  it "rejects incompatible feature positions and attention layouts before loading weights" do
    config = JSON.parse(<<-JSON
      {
        "architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320,
        "num_hidden_layers":5,"intermediate_size":6144,"num_attention_heads":16,
        "num_key_value_heads":2,"head_dim":128,"sliding_window":2048,
        "is_causal":true,"rope_theta":10000000,"partial_rotary_factor":1.0,
        "rms_norm_eps":1e-6,"use_gemma_norm":false,"rope_is_neox_style":true,
        "hidden_act":"silu","attention_bias":false,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "dflash_config":{"attention_mode":"gqa","target_layer_ids":[19,23,27,31,35],
          "output_multiplier":1.0,"final_logit_softcapping":null,
          "block_size":8,"mask_token_id":248077,"selector_rank":256,"selector_top_k":16,
          "conv_kernel_size":2,"conv_group_size":16}
      }
      JSON
    )
    SHAInet::DFlash2.validate_config!(config)
    config["dflash_config"]["target_layer_ids"].as_a.reverse!
    expect_raises(ArgumentError) { SHAInet::DFlash2.validate_config!(config) }
    config["dflash_config"]["target_layer_ids"].as_a.reverse!
    config.as_h["is_causal"] = JSON::Any.new(false)
    expect_raises(ArgumentError) { SHAInet::DFlash2.validate_config!(config) }
  end

  it "commits only the accepted prefix and restores overwritten sliding-window rows", tags: "perf" do
    dir = ENV["DFLASH2_DIR"]?
    pending! "set DFLASH2_DIR to the BF16 sidecar directory" unless dir && SHAInet::CUDA.dflash2_available?
    flash = SHAInet::DFlash2.load(dir)
    capture = ->(m : SHAInet::CudaMatrix) do
      {20, 24, 28, 32, 36}.each { |i| flash.capture(i, m) }
    end
    rng = Random.new(427)
    input = SHAInet::SimpleMatrix.new(8, 2048)
    input.data.map! { (rng.rand - 0.5).to_f32 }
    window = input.to_cuda
    expect_raises(Exception, /out of order/) { flash.capture(24, window) }
    (1..8).each do |keep|
      flash.clear!
      capture.call(window)
      flash.commit(0, 8, keep)
      partial = flash.snapshot
      partial.length.should eq(keep)
      flash.clear!
      capture.call(input.slice_rows(0, keep).to_cuda)
      flash.commit(0, keep, keep)
      flash.snapshot.data.should eq(partial.data)
    end
    prefix = flash.snapshot
    capture.call(SHAInet::SimpleMatrix.new(2051, 2048, 0.125_f32).to_cuda)
    flash.commit(8, 2051, 2051)
    flash.snapshot.bytes.should eq(2048 * 10 * 256 * 4)
    flash.restore!(prefix)
    flash.snapshot.should eq(prefix)
    flash.clear!
    flash.length.should eq(0)
  end

  it "replays the draft backbone at new positions across ring wrap and rewind", tags: "perf" do
    dir = ENV["DFLASH2_DIR"]?
    pending! "set DFLASH2_DIR with CUDA graph replay available" unless dir && SHAInet::CUDA.draft_graph?(2048)
    SHAInet::CUDA.draft_graph?(1016).should be_false
    flash = SHAInet::DFlash2.load(dir)
    rng = Random.new(337)
    emb = flash.@emb
    hidden = flash.@hidden
    args = {flash.@weights.to_unsafe, emb.device_ptr.not_nil!, flash.@kv, flash.@scratch, hidden.device_ptr.not_nil!, flash.@selector}
    graph = SHAInet::CUDA.draft_capture(*args)
    graph.null?.should be_false
    begin
      {2047, 2055, 1017}.each do |pos|
        ring = Bytes.new(10 * Math.min(2048, pos) * 256 * 4)
        data = ring.to_unsafe.as(Pointer(Float32))
        (ring.size // 4).times { |i| data[i] = (rng.rand - 0.5).to_f32 }
        flash.restore!(SHAInet::DFlash2::Snapshot.new(pos, ring))
        emb.raw_data.map! { (rng.rand - 0.5).to_f32 }
        emb.mark_host_modified!
        emb.sync_to_device!
        SHAInet::CUDA.dflash2_predict(*args, pos)
        hidden.mark_device_dirty!
        expected = hidden.to_flat_array
        hidden.zero!
        SHAInet::CUDA.draft_replay(graph, flash.@scratch, pos)
        hidden.mark_device_dirty!
        hidden.to_flat_array.should eq(expected)
      end
    ensure
      SHAInet::CUDA.graph_destroy(graph)
    end
  end

  it "verifies greedy proposals against the target and resumes the same draft from a parked prefix", tags: "perf" do
    path, dir = ENV["QWEN4_GGUF"]?, ENV["DFLASH2_DIR"]?
    pending! "set QWEN4_GGUF and DFLASH2_DIR" unless path && dir && SHAInet::CUDA.dflash2_available?
    old_dir, old_k = ENV["SHAINET_DFLASH2"]?, ENV["SHAINET_SPEC_K"]?
    begin
      ENV["SHAINET_DFLASH2"] = dir
      ENV["SHAINET_SPEC_K"] = "7"
      net = SHAInet::HFLoader.load_gguf_qwen4(path)
      net.use_kv_cache = true
      net.dflash?.should be_true
      net.mtp.should be_nil
      prompt = [760, 6511, 314, 9338, 369]
      logits = net.run(prompt, stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix)
      anchor = SHAInet::Sampler.greedy(logits)
      net.save_cache!(prompt.size)
      snap = net.snapshot_cache
      drafts = net.draft_tokens(anchor, 7)
      drafts.size.should eq(7)
      {1, 3, 6}.each { |k| net.draft_tokens(anchor, k).should eq(drafts.first(k)) }
      adaptive = net.draft_tokens(anchor, 3, adaptive: true)
      adaptive.size.in?({1, 3}).should be_true
      adaptive.should eq(drafts.first(adaptive.size))
      net.draft_tokens(anchor, 2, adaptive: true).should eq(drafts.first(2))
      net.cached_positions.should eq(prompt.size)
      tokens = [anchor] + drafts
      rows = net.verify(tokens)
      rows.rows.should eq(8)
      SHAInet::Sampler.greedy(rows, 0).should eq(13)
      net.commit_verify!(prompt.size, tokens, 1)
      net.cached_positions.should eq(prompt.size + 1)
      net.qwen4.not_nil!.dflash.not_nil!.length.should eq(net.cached_positions)
      net.restore_cache!.should eq(prompt.size)
      net.draft_tokens(anchor, 7).should eq(drafts)
      # The target must score the same prefix regardless of draft confidence.
      {2, 4, 2, 4}.each do |width|
        window = tokens.first(width)
        verified = net.verify(window)
        verified.data.first(2 * rows.cols).should eq(rows.data.first(2 * rows.cols))
        net.commit_verify!(prompt.size, window, 2)
        net.cached_positions.should eq(prompt.size + 2)
        net.restore_cache!.should eq(prompt.size)
      end
      if SHAInet::CUDA.dflash2_shortlist_available?
        {1, 20}.each do |k|
          compact = net.verify_for_sampling(tokens, k)
          compact.logits.cols.should eq(k)
          actual = SHAInet::Sampler.new(temperature: 0.8, top_p: 0.95, top_k: k, rng: Random.new(42))
          reference = SHAInet::Sampler.new(temperature: 0.8, top_p: 0.95, top_k: k, rng: Random.new(42))
          tokens.size.times do |r|
            compact.sample(actual, r).should eq(reference.sample(rows, r))
          end
          actual.rng.rand.should eq(reference.rng.rand)
          net.commit_verify!(prompt.size, tokens, 1)
          net.restore_cache!.should eq(prompt.size)
        end
        sampler = SHAInet::Sampler.new(top_k: 20, top_p: 0.95, rng: Random.new(42))
        block = net.draft_for_sampling(anchor, 3, sampler)
        if ENV["SHAINET_DFLASH2_SAMPLING"]? == "1" && SHAInet::CUDA.dflash2_scores_available?
          block.distributions.not_nil!.size.should eq(3)
          window = [anchor] + block.ids
          scores = net.verify_for_sampling(window, 20)
          keep = 1
          block.ids.each_with_index do |id, r|
            break unless scores.sample(sampler, r, block) == id
            keep += 1
          end
          net.commit_verify!(prompt.size, window, keep)
          net.qwen4.not_nil!.history.should eq(prompt + window.first(keep))
          net.restore_cache!.should eq(prompt.size)
          again = net.draft_for_sampling(anchor, 3, SHAInet::Sampler.new(top_k: 20, top_p: 0.95, rng: Random.new(42)))
          again.should eq(block)
        else
          block.ids.should eq(drafts.first(3))
          block.distributions.should be_nil
        end
        {1, 40}.each do |limit|
          fallback = net.draft_for_sampling(anchor, 3, SHAInet::Sampler.new(top_k: limit))
          fallback.distributions.should be_nil
          fallback.ids.should eq(drafts.first(3))
        end
      end
      # Penalties need the full vocabulary before top-k selection.
      full = net.verify_for_sampling(tokens, 0)
      full.ids.should be_nil
      full.logits.cols.should eq(rows.cols)
      net.commit_verify!(prompt.size, tokens, 1)
      net.clear_cache!
      net.restore_cache_snapshot!(snap).should be_true
      net.draft_tokens(anchor, 7).should eq(drafts)

      # Compare a short greedy continuation against this very target with
      # drafting disabled. Exercise a real acceptance walk, not just logits.
      expected = [anchor]
      7.times do
        next_row = net.run([expected.last], stealth: true, return_matrix: true).as(SHAInet::SimpleMatrix)
        expected << SHAInet::Sampler.greedy(next_row)
      end
      net.restore_cache_snapshot!(snap).should be_true
      generated = [] of Int32
      steps = 0
      while generated.size < 8
        base = net.cached_positions
        candidates = [anchor] + net.draft_tokens(anchor, 7)
        predictions = net.verify(candidates)
        keep = 0
        loop do
          generated << candidates[keep]
          anchor = SHAInet::Sampler.greedy(predictions, keep)
          keep += 1
          break if generated.size == 8 || keep == candidates.size || anchor != candidates[keep]
        end
        net.commit_verify!(base, candidates, keep)
        steps += 1
      end
      generated.should eq(expected)
      steps.should be < 8

      # A history hit skips prediction but must still leave the sidecar
      # aligned after the target rejects the continuation and we rewind.
      net.clear_cache!
      suffix = (100..110).to_a
      repeated = suffix + [111, 112, 113, 114] + suffix
      net.run(repeated, stealth: true, return_matrix: true)
      net.save_cache!(repeated.size)
      flash = net.qwen4.not_nil!.dflash.not_nil!
      hits = flash.lookup_hits
      neural = net.draft_tokens(111, 3)
      proposals = net.draft_tokens(111, 3, lookup: true)
      if ENV["SHAINET_DFLASH2_LOOKUP"]? == "0"
        proposals.should eq(neural)
        flash.lookup_hits.should eq(hits)
      else
        proposals.should eq([112, 113, 114])
        flash.lookup_hits.should eq(hits + 1)
      end
      window = [111] + proposals
      net.verify_for_sampling(window, 20)
      net.commit_verify!(repeated.size, window, 1)
      flash.length.should eq(repeated.size + 1)
      net.qwen4.not_nil!.history.should eq(repeated + [111])
      net.restore_cache!.should eq(repeated.size)
      net.draft_tokens(111, 3).should eq(neural)
    ensure
      old_dir ? (ENV["SHAINET_DFLASH2"] = old_dir) : ENV.delete("SHAINET_DFLASH2")
      old_k ? (ENV["SHAINET_SPEC_K"] = old_k) : ENV.delete("SHAINET_SPEC_K")
    end
  end
end
