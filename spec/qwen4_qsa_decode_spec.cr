require "./spec_helper"

private def qsa_read_cells(sel : SHAInet::CUDA::QSASelection)
  count = 0
  kind = SHAInet::CUDA::MemcpyKind::DeviceToHost
  SHAInet::CUDA.memcpy(pointerof(count).as(Pointer(Void)), sel.counts.as(Pointer(Void)), 4_u64, kind).should eq(0)
  count.should be <= sel.ld
  cells = Array(Int32).new(count, 0)
  SHAInet::CUDA.memcpy(cells.to_unsafe.as(Pointer(Void)), sel.cells.as(Pointer(Void)), count.to_u64 * 4, kind).should eq(0)
  cells
end

private def qsa_matrix(rows, cols, rng)
  m = SHAInet::SimpleMatrix.new(rows, cols)
  m.data.map! { (rng.rand - 0.5).to_f32 }
  m
end

describe "Qwen4 sparse decode" do
  it "pools verify keys exactly across partial commits, suffix flushes and a rewind into prefill" do
    pending! "no key pooling kernel" unless SHAInet::CUDA.qwen4_qsa_pool_available?
    rng = Random.new(914)
    dim = 128
    gamma = qsa_matrix(1, dim, rng)
    gd = gamma.to_cuda
    w = SHAInet::DenseCudaWeight.new(gd)
    host, gpu = Array.new(2) { SHAInet::Qwen4Stack::QSA.new(w, w, gamma.data, gamma.data, 3, dim, 4, 512, 64, 1e6, 1e-6_f32) }
    prompt = qsa_matrix(2051, dim, rng)
    host.append!(prompt)
    gpu.append!(prompt)
    96.times do |step|
      rows = step % 8 + 1
      keys = qsa_matrix(rows, dim, rng)
      host.append!(keys)
      gpu.append_device!(keys.to_cuda, gd.device_ptr.not_nil!).should be_true
      if step % 3 == 1
        keep = host.positions - rows + 1
        host.truncate!(keep)
        gpu.truncate!(keep)
      end
      gpu.positions.should eq(host.positions)
      gpu.n_pooled.should eq(host.n_pooled)
    end
    gpu.pooled_host.should eq(host.pooled_host)
    gpu.raw.should eq(host.raw)
    keys = qsa_matrix(8, dim, rng)
    gpu.append_device!(keys.to_cuda, gd.device_ptr.not_nil!).should be_true
    {host, gpu}.each(&.truncate!(2049))
    gpu.append_device!(keys.to_cuda, gd.device_ptr.not_nil!).should be_true
    host.append!(keys)
    {host, gpu}.each(&.append!(keys))
    gpu.raw.should eq(host.raw)
    gpu.pooled_host.should eq(host.pooled_host)
  end

  it "keeps tied blocks in index order, ignores invisible blocks and reverses only the partial tail" do
    pending! "no QSA decode kernels" unless SHAInet::CUDA.qwen4_qsa_decode_available?
    rows, stride, start, pool, k = 8, 1030, 4099, 4, 512
    rng = Random.new(513)
    scores = qsa_matrix(rows, stride, rng)
    rows.times do |r|
      stride.times do |j|
        scores[r, j] = if j >= (start + r + 1) // pool
                         999.0
                       elsif r == 0
                         0.0
                       elsif r.even?
                         rng.rand(4).to_f64
                       else
                         rng.rand
                       end
      end
    end
    sd = scores.to_cuda
    ld = k * pool + pool - 1
    buf = SHAInet::CudaMatrix.new(rows, ld + 1)
    ptr = buf.device_ptr.not_nil!.as(Pointer(Int32))
    sel = SHAInet::CUDA::QSASelection.new(ptr + rows, ptr, ld)
    SHAInet::CUDA.qwen4_qsa_select(sd.device_ptr.not_nil!, sel, stride, rows, start, pool, k).should be_true
    rows.times do |r|
      p = start + r
      visible = scores.data[r * stride, (p + 1) // pool]
      blocks = SHAInet::Qwen4Stack.top_indices(visible, k)
      want = blocks.flat_map { |j| Array.new(pool) { |i| j * pool + i } }
      ((p + 1) % pool).times { |i| want << p - i }
      qsa_read_cells(sel.row(r)).should eq(want)
    end
  end

  it "matches host normalization and selection across the dense boundary and after a verify rewind" do
    pending! "no QSA decode kernels" unless SHAInet::CUDA.qwen4_qsa_decode_available?
    rng = Random.new(17)
    dim, heads, dense = 128, 3, 2051
    gamma = qsa_matrix(1, dim, rng)
    gd = gamma.to_cuda
    w = SHAInet::DenseCudaWeight.new(gd)
    qsa = SHAInet::Qwen4Stack::QSA.new(w, w, gamma.data, gamma.data, heads, dim, 4, 512, 64, 1e6, 1e-6_f32)
    qsa.append!(qsa_matrix(dense, dim, rng))
    {8, 1}.each do |rows|
      first = qsa.positions
      qsa.append!(qsa_matrix(rows, dim, rng))
      width = heads * dim
      q = qsa_matrix(rows + 1, width, rng)
      qd = q.to_cuda
      sel = qsa.select_device(qd, 1, first - 1, gd.device_ptr.not_nil!).not_nil!
      qd.sync_from_device!("spec")
      qd.raw_data[0, width].should eq(q.data[0, width])
      rows.times do |r|
        query = q.data[(r + 1) * width, width]
        want = qsa.select(query, first + r)
        qd.raw_data[(r + 1) * width, width].should eq(query)
        qsa_read_cells(sel.row(r)).should eq(want)
      end
      qsa.truncate!(dense + 4) if rows == 8
    end
  end

  it "matches host prefill selections across a score scratch boundary with a nonzero row offset" do
    rows = 1025
    pending! "no batched QSA kernel" if SHAInet::CUDA.qwen4_qsa_max_rows < rows
    rng = Random.new(117)
    dim, heads, pool, blocks = 8, 2, 4, 32
    gamma = qsa_matrix(1, dim, rng)
    gd = gamma.to_cuda
    w = SHAInet::DenseCudaWeight.new(gd)
    qsa = SHAInet::Qwen4Stack::QSA.new(w, w, gamma.data, gamma.data, heads, dim, pool, blocks, 8, 1e6, 1e-6_f32)
    start = 4096 * pool - rows - 1
    qsa.append!(qsa_matrix(start + rows + 1, dim, rng))
    q = qsa_matrix(rows + 1, heads * dim, rng)
    qd = q.to_cuda
    sel = qsa.select_device(qd, 1, start, gd.device_ptr.not_nil!).not_nil!
    {0, 1, 1023, 1024}.each do |r|
      query = q.data[(r + 1) * q.cols, q.cols]
      qsa_read_cells(sel.row(r)).should eq(qsa.select(query, start + 1 + r))
    end
  end

  {"f16", "fp8", "q4"}.each do |dtype|
    it "matches gathered #{dtype} cache decode exactly for a speculative window" do
      pending! "no QSA decode kernels" unless SHAInet::CUDA.qwen4_qsa_decode_available?
      prev = ENV["SHAINET_KV_DTYPE"]?
      ENV["SHAINET_KV_DTYPE"] = dtype
      begin
        rng = Random.new(23)
        d, dense, rows = 256, 515, 8
        blk = SHAInet::LlamaBlock.new(d, 2, 1, 1e-6, 10000.0, 1, 128, allocate: false)
        w = ->(n : Int32) { SHAInet::DenseCudaWeight.from_simple(qsa_matrix(d, n, rng)) }
        blk.w_q = w.call(d)
        blk.w_k = w.call(128)
        blk.w_v = w.call(128)
        blk.w_o = w.call(d)
        blk.w_gate_attn = w.call(d)
        blk.kv_max_context = 1024
        pending! "unsupported cache" unless blk.kv_dtype.to_s.downcase == dtype && blk.qsa_decode_capable?
        blk.attend_cached_device(qsa_matrix(dense, d, rng).to_cuda, SHAInet::CudaMatrix.new(dense, d)).should be_true
        stride, ld = (dense + rows) // 4, 515
        scores = qsa_matrix(rows, stride, rng)
        scores.data.map!(&.abs)
        sd = scores.to_cuda
        buf = SHAInet::CudaMatrix.new(rows, ld + 1)
        ptr = buf.device_ptr.not_nil!.as(Pointer(Int32))
        sel = SHAInet::CUDA::QSASelection.new(ptr + rows, ptr, ld)
        SHAInet::CUDA.qwen4_qsa_select(sd.device_ptr.not_nil!, sel, stride, rows, dense, 4, 128).should be_true
        xs = Array.new(rows) { qsa_matrix(1, d, rng).to_cuda }
        dst = SHAInet::CudaMatrix.new(1, d)
        want = Array.new(rows) do |r|
          blk.attend_cached_device_selected(xs[r], dst, qsa_read_cells(sel.row(r))).should be_true
          dst.to_flat_array
        end
        blk.truncate_cache!(dense)
        rows.times do |r|
          blk.attend_cached_device_selected(xs[r], dst, sel.row(r)).should be_true
          dst.to_flat_array.should eq(want[r])
        end
        blk.cached_length.should eq(dense + rows)
      ensure
        prev ? (ENV["SHAINET_KV_DTYPE"] = prev) : ENV.delete("SHAINET_KV_DTYPE")
      end
    end
  end
end
