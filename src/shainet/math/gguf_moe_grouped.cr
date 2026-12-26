require "./gguf_matrix"
require "./gguf_expert_cache"

module SHAInet
  # MoE prefill the way llama.cpp's mul_mat_id runs it: the routed experts of a layer in groups, each
  # projection of a group ONE int8 GEMM launch over every expert's rows. Per expert, a 64-row slice
  # of a 2048-token chunk filled four 128x128 tiles of the card; grouped, a launch holds hundreds.
  #
  # Per group: decode each expert's weight into its slot of an int8 scratch, then one launch whose
  # row tiles name the slot. Gate and up read the layer input quantized once, through the routing
  # indices; down reads silu(gate) * up, quantized on the way.
  module GGUFMoEGrouped
    extend self

    # Decoded weights (int8 plus scales) per group, and rows per group.
    DECODE_BYTES = 32_i64 * 1024 * 1024
    GROUP_ROWS   = 2048
    TILE_ROWS    =   64 # BM of mmq_gemm_grouped

    # SHAINET_MOE_GROUPED=0 keeps prefill on one GEMM chain per expert, for A/B runs.
    @@enabled : Bool = ENV.fetch("SHAINET_MOE_GROUPED", "1") != "0"
    @@direct : Bool = ENV.fetch("SHAINET_MOE_DIRECT_PREFILL", "1") != "0"
    @@batch_decode : Bool = ENV.fetch("SHAINET_MOE_BATCH_DECODE", "1") != "0"

    def enabled? : Bool
      @@enabled
    end

    def enabled=(value : Bool)
      @@enabled = value
    end

    # The int8 scratch: the layer input [rows, d], the down input [GROUP_ROWS, ff], decoded weights.
    @@xq = Pointer(Int8).null
    @@xq_n = 0_i64
    @@xs = Pointer(Float32).null
    @@xs_n = 0_i64
    @@xsum = Pointer(Float32).null
    @@xsum_n = 0_i64
    @@hq = Pointer(Int8).null
    @@hq_n = 0_i64
    @@hs = Pointer(Float32).null
    @@hs_n = 0_i64
    @@hsum = Pointer(Float32).null
    @@hsum_n = 0_i64
    @@wq = Pointer(Int8).null
    @@wq_n = 0_i64
    @@ws = Pointer(Float32).null
    @@ws_n = 0_i64
    @@wo = Pointer(Float32).null
    @@wo_n = 0_i64
    @@gate = Pointer(Float32).null
    @@gate_n = 0_i64
    @@up = Pointer(Float32).null
    @@up_n = 0_i64
    @@down = Pointer(Float32).null
    @@down_n = 0_i64
    @@tiles = Pointer(Int32).null
    @@tiles_n = 0_i64

    # Whether every expert's three projections are int8-capable GGUF weights of one type each.
    def capable?(experts : Array(SwiGLUFF)) : Bool
      return false unless GGUFMatrix.mmq? && CUDA.mmq_grouped_available?
      first = experts.first?
      return false unless first
      types = {weight_type(first.gate_proj), weight_type(first.up_proj), weight_type(first.down_proj)}
      return false unless types.all? { |t| t && GGUFMatrix::MMQ_TYPES.includes?(t) }
      return false if types.any? { |t| GGUFMatrix::MMQ_S16_TYPES.includes?(t) } && !GGUFMatrix::MMQ_S16_ON
      g = first.gate_proj.as(QuantizedWeight)
      d = first.down_proj.as(QuantizedWeight)
      return false unless g.rows % 256 == 0 && d.rows % 256 == 0
      experts.all? do |ex|
        weight_type(ex.gate_proj) == types[0] && weight_type(ex.up_proj) == types[1] &&
          weight_type(ex.down_proj) == types[2]
      end
    end

    private def weight_type(w) : GGUF::GGMLType?
      case w
      when GGUFMatrix       then w.ggml_type
      when GGUFCachedMatrix then w.ggml_type
      end
    end

    # The weight and its device bytes for a batched product: a resident GGUFMatrix, a cached expert's
    # slot, or null for an uncached expert, which the caller copies.
    private def weight_ptr(w) : {GGUF::GGMLType, Pointer(UInt8)}
      case w
      when GGUFMatrix       then {w.ggml_type, w.dev_ptr}
      when GGUFCachedMatrix then {w.ggml_type, w.cache.batch_ptr(w.expert, w.part)}
      else                       raise "grouped MoE: not a GGUF weight"
      end
    end

    private def part_of(ex : SwiGLUFF, part : Int32)
      part == 0 ? ex.gate_proj : part == 1 ? ex.up_proj : ex.down_proj
    end

    # Copies of the uncached experts, double-buffered: group k+1's bytes go through pinned memory on a
    # copy stream while group k's GEMMs run. Events order the buffers: `copied` before the decodes read
    # a device buffer, `consumed` before the next copy overwrites it.
    @@copy_stream = Pointer(Void).null
    @@copied = StaticArray(Pointer(Void), 2).new(Pointer(Void).null)
    @@consumed = StaticArray(Pointer(Void), 2).new(Pointer(Void).null)
    @@hbuf = StaticArray(Pointer(UInt8), 2).new(Pointer(UInt8).null)
    @@dbuf = StaticArray(Pointer(UInt8), 2).new(Pointer(UInt8).null)
    @@stage_bytes = 0_u64

    private def staging(bytes : UInt64) : Bool
      if @@copy_stream.null?
        @@copy_stream = CUDA.stream_create_non_blocking
        2.times do |b|
          @@copied[b] = CUDA.event_create
          @@consumed[b] = CUDA.event_create
        end
        return false if @@copy_stream.null? || @@copied.any?(&.null?) || @@consumed.any?(&.null?)
      end
      return true if @@stage_bytes >= bytes
      CUDA.device_synchronize
      2.times do |b|
        CUDA.free_host(@@hbuf[b].as(Pointer(Void))) unless @@hbuf[b].null?
        CUDA.free(@@dbuf[b].as(Pointer(Void))) unless @@dbuf[b].null?
        h = Pointer(Void).null
        dv = Pointer(Void).null
        CUDA.malloc_host(pointerof(h), bytes)
        CUDA.malloc(pointerof(dv), bytes)
        @@hbuf[b] = h.as(Pointer(UInt8))
        @@dbuf[b] = dv.as(Pointer(UInt8))
      end
      @@stage_bytes = bytes
      !(@@dbuf.any?(&.null?) || @@hbuf.any?(&.null?))
    end

    # Resolve group's weights into device pointers [slot * 3 + part], copying the uncached ones into
    # staging buffer b. True when a copy was issued.
    private def stage(experts, group, b : Int32, ptrs : Array(Pointer(UInt8)), types : Array(GGUF::GGMLType)) : Bool
      ptrs.clear
      types.clear
      off = 0_u64
      tail = @@stage_bytes
      Profile.measure("ffn.expert_stage") do
        group.each do |(e, _, _)|
          ex = experts[e]
          3.times do |part|
            w = part_of(ex, part)
            type, ptr = weight_ptr(w)
            if ptr.null?
              cw = w.as(GGUFCachedMatrix)
              bytes = cw.cache.part_bytes(part)
              raise "grouped MoE: expert staging overflow" if bytes > tail - off
              src = cw.cache.host_part(cw.expert, part)
              if off.zero? && tail == @@stage_bytes
                CUDA.stream_wait_event(@@copy_stream, @@consumed[b]) || raise "grouped MoE: staging wait failed"
              end
              if @@direct && cw.cache.pinned?(cw.expert)
                # Immutable pinned weights need no CPU copy or host wait. Fill
                # from the end so mmap misses can still share one packed upload.
                tail -= bytes
                ptr = @@dbuf[b] + tail
                CUDA.memcpy_async(ptr.as(Pointer(Void)), src.as(Pointer(Void)), bytes, CUDA::MemcpyKind::HostToDevice,
                  @@copy_stream) || raise "grouped MoE: pinned expert copy failed"
              else
                if off.zero?
                  CUDA.event_synchronize(@@copied[b]) || raise "grouped MoE: host staging wait failed"
                end
                (@@hbuf[b] + off).copy_from(src, bytes)
                ptr = @@dbuf[b] + off
                off += bytes
              end
            end
            ptrs << ptr
            types << type
          end
        end
      end
      return false if off.zero? && tail == @@stage_bytes
      unless off.zero?
        CUDA.memcpy_async(@@dbuf[b].as(Pointer(Void)), @@hbuf[b].as(Pointer(Void)), off, CUDA::MemcpyKind::HostToDevice,
          @@copy_stream) || raise "grouped MoE: expert copy failed"
      end
      CUDA.event_record(@@copied[b], @@copy_stream) || raise "grouped MoE: copy event failed"
      true
    end

    # dst[t] += sum over the plan rows of weight * expert(x[t]). `plan` is {expert, first row, rows}
    # runs in expert order over the device routing arrays idx (token per row) and wts.
    def forward(experts : Array(SwiGLUFF), x : CudaMatrix, plan : Array(Tuple(Int32, Int32, Int32)),
                idx : Pointer(Int32), wts : Pointer(Float32), dst : CudaMatrix, cache : GGUFExpertCache? = nil) : Bool
      first = experts[plan[0][0]]
      d = x.cols
      ff = first.gate_proj.as(QuantizedWeight).cols
      rows = x.rows
      slot_bytes = ff.to_i64 * d * 11 // 8 # int8 weight, two scale floats and one offset per 32
      slots = Math.max(1_i64, DECODE_BYTES // slot_bytes).to_i32
      cap = Math.max(GROUP_ROWS, plan.max_of { |(_, _, n)| n })
      return false unless buffers(rows, d, ff, slots, cap)
      expert_bytes = (0...3).sum { |part| raw_bytes(part_of(first, part)) }
      return false unless staging(expert_bytes * slots)

      Profile.measure("ffn.grouped_quantize") { CUDA.mmq_quantize_x(x.device_ptr.not_nil!, @@xq, @@xs, @@xsum, rows, d) }
      op = dst.device_ptr.not_nil!

      # Groups: consecutive plan runs while the slots and the row budget last.
      groups = [] of Range(Int32, Int32)
      i = 0
      while i < plan.size
        j = i
        g_rows = 0
        while j < plan.size && j - i < slots && (j == i || g_rows + plan[j][2] <= cap)
          g_rows += plan[j][2]
          j += 1
        end
        groups << (i...j)
        i = j
      end

      # Every group's row tiles {first row, row end, slot}, uploaded once for the layer.
      tiles = [] of Int32
      tile_at = groups.map do |range|
        at = tiles.size // 3
        off0 = plan[range.begin][1]
        range.each_with_index do |pi, slot|
          _, off, n = plan[pi]
          r = off - off0
          while r < off - off0 + n
            tiles << r << Math.min(r + TILE_ROWS, off - off0 + n) << slot
            r += TILE_ROWS
          end
        end
        {at, tiles.size // 3 - at}
      end
      if tiles.size > @@tiles_n
        @@tiles, @@tiles_n = GGUFMatrix.grow(@@tiles, @@tiles_n, tiles.size.to_i64 * 2)
        return false if @@tiles.null?
      end
      CUDA.memcpy(@@tiles.as(Pointer(Void)), tiles.to_unsafe.as(Pointer(Void)), tiles.size.to_u64 * 4,
        CUDA::MemcpyKind::HostToDevice)

      ptrs = Array.new(2) { [] of Pointer(UInt8) }
      types = Array.new(2) { [] of GGUF::GGMLType }
      copied = StaticArray(Bool, 2).new(false)
      targets = cache.try(&.prefill_targets(plan, rows))
      copied[0] = stage(experts, plan[groups[0]], 0, ptrs[0], types[0])
      groups.each_with_index do |range, k|
        b = k & 1
        if k + 1 < groups.size
          copied[b ^ 1] = stage(experts, plan[groups[k + 1]], b ^ 1, ptrs[b ^ 1], types[b ^ 1])
        end
        if copied[b]
          CUDA.stream_wait_event(Pointer(Void).null, @@copied[b]) || raise "grouped MoE: copy wait failed"
        end
        group = plan[range]
        off0 = group[0][1]
        g_rows = group.sum { |(_, _, n)| n }
        run_group(group, off0, g_rows, d, ff, idx + off0, wts + off0, op, ptrs[b], types[b], b, tile_at[k]) do
          if cache && targets
            group.each_with_index do |(e, _, _), i|
              if slot = targets[e]?
                cache.retain_prefill(e, slot, ptrs[b], 3 * i)
              end
            end
          end
        end
      end
      dst.mark_device_dirty!
      true
    end

    private def raw_bytes(w) : UInt64
      case w
      when GGUFCachedMatrix then w.cache.part_bytes(w.part)
      else                       0_u64
      end
    end

    private def run_group(group, off0, g_rows, d, ff, gidx, gw, op, ptrs, types, b, tile_at, &)
      tiles = @@tiles + tile_at[0] * 3
      n_tiles = tile_at[1]
      project(group.size, 0, d, ff, @@xq, @@xs, @@xsum, gidx, @@gate, tiles, n_tiles, ptrs, types)
      project(group.size, 1, d, ff, @@xq, @@xs, @@xsum, gidx, @@up, tiles, n_tiles, ptrs, types)
      Profile.measure("ffn.grouped_swiglu") do
        CUDA.mmq_quantize_swiglu(@@gate, @@up, @@hq, @@hs, @@hsum, g_rows, ff) || raise "grouped MoE: swiglu quantize failed"
      end
      project(group.size, 2, ff, d, @@hq, @@hs, @@hsum, Pointer(Int32).null, @@down, tiles, n_tiles, ptrs, types)
      # All weight reads are queued. Retain selected misses before the next
      # copy into b can start on the independent staging stream.
      yield
      CUDA.event_record(@@consumed[b], Pointer(Void).null) || raise "grouped MoE: consumption event failed"
      # One scatter per expert, in expert order: two experts of a group can share a token, and the
      # scatter kernel is a plain add.
      Profile.measure("ffn.scatter") do
        group.each do |(_, off, n)|
          r = off - off0
          CUDA.scatter_add_rows(op, @@down + r.to_i64 * d, gidx + r, gw + r, n, d)
        end
      end
    end

    # One projection (0 gate, 1 up, 2 down) of a group: k -> n per row.
    private def project(n_slots, part, k, n, xq, xs, xsum, xidx, y, tiles, n_tiles, ptrs, types)
      nb = k // 32
      wq_stride = n.to_i64 * k
      ws_stride = n.to_i64 * nb * 2
      wo_stride = n.to_i64 * nb
      type = types[part]
      Profile.measure("ffn.grouped_decode") do
        unless @@batch_decode && n_slots > 1 && CUDA.mmq_decode_grouped(type.value.to_i32, ptrs.to_unsafe + part,
                 @@wq, @@ws, @@wo, n_slots, n, k)
          n_slots.times do |s|
            CUDA.mmq_decode_rows(type.value.to_i32, ptrs[s * 3 + part], @@wq + s * wq_stride, @@ws + s * ws_stride,
              @@wo + s * wo_stride, 0, n, k) || raise "grouped MoE: no int8 decode for #{type}"
          end
        end
      end
      s16 = GGUFMatrix::MMQ_S16_TYPES.includes?(type)
      Profile.measure("ffn.grouped_gemm") do
        CUDA.mmq_gemm_grouped(type.q4_k?, s16, xq, xs, xsum, @@wq, @@ws, @@wo, y, n, k, tiles, n_tiles, xidx,
          wq_stride, ws_stride, wo_stride) || raise "grouped MoE: GEMM failed"
      end
    end

    private def buffers(rows : Int32, d : Int32, ff : Int32, slots : Int32, cap : Int32) : Bool
      w = ff.to_i64 * d * slots
      @@xq, @@xq_n = GGUFMatrix.grow(@@xq, @@xq_n, rows.to_i64 * d)
      @@xs, @@xs_n = GGUFMatrix.grow(@@xs, @@xs_n, rows.to_i64 * (d // 32))
      @@xsum, @@xsum_n = GGUFMatrix.grow(@@xsum, @@xsum_n, rows.to_i64 * (d // 32))
      @@hq, @@hq_n = GGUFMatrix.grow(@@hq, @@hq_n, cap.to_i64 * ff)
      @@hs, @@hs_n = GGUFMatrix.grow(@@hs, @@hs_n, cap.to_i64 * (ff // 32))
      @@hsum, @@hsum_n = GGUFMatrix.grow(@@hsum, @@hsum_n, cap.to_i64 * (ff // 32))
      @@wq, @@wq_n = GGUFMatrix.grow(@@wq, @@wq_n, w)
      @@ws, @@ws_n = GGUFMatrix.grow(@@ws, @@ws_n, w // 16)
      @@wo, @@wo_n = GGUFMatrix.grow(@@wo, @@wo_n, w // 32)
      @@gate, @@gate_n = GGUFMatrix.grow(@@gate, @@gate_n, cap.to_i64 * ff)
      @@up, @@up_n = GGUFMatrix.grow(@@up, @@up_n, cap.to_i64 * ff)
      @@down, @@down_n = GGUFMatrix.grow(@@down, @@down_n, cap.to_i64 * d)
      !(@@xq.null? || @@xs.null? || @@xsum.null? || @@hq.null? || @@hs.null? || @@hsum.null? || @@wq.null? ||
        @@ws.null? || @@wo.null? || @@gate.null? || @@up.null? || @@down.null?)
    end
  end
end
