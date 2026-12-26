require "./gguf_matrix"
require "../qwen4_route"

module SHAInet
  # Owned separately from the mmap: CUDA cannot reliably register read-only file pages.
  class PinnedWeights
    getter ptr : Pointer(UInt8)
    getter bytes : UInt64

    def self.allocate_bytes(bytes : UInt64) : PinnedWeights?
      return if bytes.zero?
      if ptr = CUDA.try_malloc_host(bytes)
        new(ptr, bytes)
      end
    end

    private def initialize(@ptr, @bytes)
    end

    def finalize
      CUDA.free_host(@ptr.as(Pointer(Void)))
    end
  end

  # The routed experts of one MoE layer, held in a fixed number of device slots.
  # Default eviction is LRU. DFlash can give recent hits priority over first touches.
  #
  # For a model whose experts do not all fit in VRAM (Qwen4-35B-A3B: 15 GB of experts on a 16 GB
  # card). Pinning whole layers on the device and streaming the others makes every streamed layer
  # miss on every token; spreading the same VRAM over all layers as caches lets routing locality do
  # the work, so after warm-up most tokens copy few or no experts.
  #
  # `parts` are the expert tensors ([gate, up, down]) as they sit in host memory: expert e's slice of
  # part p is `bytes` long at `host + e * bytes`. The device pools are part-major, like the GGUF
  # tensors, so the default initial fill is one copy per part.
  class GGUFExpertCache
    record Part, rows : Int32, cols : Int32, type : GGUF::GGMLType, host : Pointer(UInt8), bytes : UInt64

    getter n_experts : Int32
    getter n_slots : Int32
    @hits = 0_u64
    @misses = 0_u64

    @pools : Array(Pointer(UInt8))
    @views : Array(Array(GGUFMatrix)) # [slot][part]
    @slot_of : Array(Int32)           # expert -> slot, -1 when not cached
    @owner : Array(Int32)             # slot -> expert
    @stamp : Array(UInt64)
    @clock = 0_u64
    @pinned : PinnedWeights?
    @pinned_parts = [] of Pointer(UInt8)
    @first_pinned : Int32
    @route_state : CudaMatrix?
    @indirect = false
    @seed_stamp = 0_u64
    @seed_clock = 0_u64
    getter? seed_pending = false
    getter? reuse = false
    @@prefill_reuse : Bool = ENV.fetch("SHAINET_QWEN4_PREFILL_REUSE", "1") != "0"

    def initialize(@parts : Array(Part), @n_experts : Int32, @n_slots : Int32, pin_count : Int32 = 0, *, reuse : Bool = false)
      raise ArgumentError.new("expert cache needs 1..#{@n_experts} slots, got #{@n_slots}") unless 1 <= @n_slots <= @n_experts
      raise ArgumentError.new("invalid pinned expert count") unless 0 <= pin_count <= @n_experts
      @first_pinned = @n_experts
      @pools = @parts.map do |p|
        ptr = Pointer(Void).null
        CUDA.malloc(pointerof(ptr), p.bytes * @n_slots)
        raise "expert cache: cudaMalloc of #{p.bytes * @n_slots} bytes failed" if ptr.null?
        ptr.as(Pointer(UInt8))
      end
      @views = Array.new(@n_slots) do |s|
        @parts.map_with_index { |p, i| GGUFMatrix.from_pool(p.rows, p.cols, p.type, @pools[i] + s.to_u64 * p.bytes, p.bytes) }
      end
      @slot_of = Array(Int32).new(@n_experts) { |e| e < @n_slots ? e : -1 }
      @owner = Array(Int32).new(@n_slots) { |s| s }
      @stamp = Array(UInt64).new(@n_slots, 0_u64)
      # Pin the high IDs first: the initial VRAM fill holds the low IDs. Both copies
      # are immutable, so a later LRU eviction never needs a device-to-host copy.
      if !full? && pin_count > 0 && (pin = PinnedWeights.allocate_bytes(@parts.sum(&.bytes) * pin_count))
        @pinned = pin
        @first_pinned -= pin_count
        dst = pin.ptr
        @parts.each do |p|
          @pinned_parts << dst
          dst.copy_from(p.host + @first_pinned.to_u64 * p.bytes, p.bytes * pin_count)
          dst += p.bytes * pin_count
        end
      end
      @reuse = reuse && @first_pinned == 0 && device_routable?(@parts.first.rows, @parts.first.cols) &&
               CUDA.qwen4_route_reuse_available?
      @seed_pending = @reuse
      seed_default unless @reuse
    end

    # If decode starts without a prefill, use the original contiguous layout.
    private def seed_default
      @parts.each_with_index do |p, i|
        src = @first_pinned.zero? ? @pinned_parts[i] : p.host
        CUDA.memcpy(@pools[i].as(Pointer(Void)), src.as(Pointer(Void)), p.bytes * @n_slots,
          CUDA::MemcpyKind::HostToDevice) == 0 || raise "expert cache: initial upload failed"
      end
      @clock = 3_u64 * @n_slots if @reuse
      @seed_pending = false
    end

    # The loader validates the projection types and their pool bindings
    # after constructing the cache. A declined route keeps ordinary LRU.
    def use_host_routing!
      return unless @seed_pending
      @reuse = false
      seed_default
    end

    # Seed only once, after the first prefill has routed its tokens. The
    # device pools are already budgeted but no arbitrary low IDs were copied.
    def seed_prefill(counts : Array(Int32))
      return unless @seed_pending
      raise ArgumentError.new("expected #{@n_experts} expert counts") unless counts.size == @n_experts
      ranked = (0...@n_experts).to_a.sort_by! { |e| {-counts[e], e} }
      @n_slots.times do |s|
        e = ranked[s]
        @parts.each_with_index do |p, part|
          dst = (@pools[part] + s.to_u64 * p.bytes).as(Pointer(Void))
          CUDA.memcpy_async(dst, host_part(e, part).as(Pointer(Void)), p.bytes, CUDA::MemcpyKind::HostToDevice,
            Pointer(Void).null) || raise "expert cache: prompt upload failed"
        end
      end
      # Publish only after every copy was queued. A failed upload leaves
      # the original layout available to seed_default on retry.
      @slot_of.fill(-1)
      @n_slots.times do |s|
        @owner[s] = e = ranked[s]
        @slot_of[e] = s
        @stamp[s] = (@n_slots - s).to_u64
      end
      @seed_clock = @clock = 4_u64 * @n_slots
      @seed_stamp = @n_slots.to_u64
      @seed_pending = false
    end

    # Pick a bounded set of staged misses to keep for the next turn. Before
    # decode, later prompt slices can refine the first slice's seed ranking.
    # After decode, only short tails may replace cold, unused slots.
    def prefill_targets(plan : Array(Tuple(Int32, Int32, Int32)), rows : Int32) : Hash(Int32, Int32)?
      return unless @@prefill_reuse && @reuse && !@seed_pending
      sync_route_state
      seeding = @clock == @seed_clock
      return if !seeding && rows > 64

      # Borrowed slots can have the sentinel owner @n_experts.
      counts = Array.new(@n_experts + 1, 0)
      missing = [] of Int32
      plan.each do |(e, _, n)|
        counts[e] = n
        next if n < 2
        s = @slot_of[e]
        if s < 0
          missing << e
        elsif !seeding
          @stamp[s] = @clock
        end
      end
      return if missing.empty?

      protected_age = 2_u64 * @n_slots
      victims = (0...@n_slots).select do |s|
        seeding || (counts[@owner[s]].zero? && @clock - @stamp[s] >= protected_age)
      end
      victims.sort_by! { |s| {counts[@owner[s]], @stamp[s]} }
      targets = {} of Int32 => Int32
      missing.sort_by! { |e| {-counts[e], e} }.each do |e|
        break if victims.empty? || targets.size == 32 || counts[@owner[victims.first]] >= counts[e]
        # The grouped plan runs in expert ID order. An earlier expert is
        # safe to overwrite only after this group's projections finish.
        i = victims.index do |s|
          old = @owner[s]
          counts[old].zero? || (old < e && counts[old] < counts[e])
        end
        targets[e] = victims.delete_at(i) if i
      end
      targets
    end

    # Copy on the compute stream before the staging buffer is released.
    # Use views rather than pool offsets: balancing can lend us another layer's slot.
    def retain_prefill(e : Int32, slot : Int32, staged : Array(Pointer(UInt8)), offset : Int32)
      old = @owner[slot]
      @slot_of[old] = -1 if old < @n_experts
      @owner[slot] = @n_experts
      @stamp[slot] = 0_u64
      @parts.each_with_index do |p, i|
        dst = @views[slot][i].dev_ptr.as(Pointer(Void))
        CUDA.memcpy_async(dst, staged[offset + i].as(Pointer(Void)), p.bytes, CUDA::MemcpyKind::DeviceToDevice,
          Pointer(Void).null) || raise "expert cache: retaining staged weight failed"
      end
      @slot_of[e] = slot
      @owner[slot] = e
      # Refining the initial prompt must not count as decode demand for slot balancing.
      @stamp[slot] = @clock == @seed_clock ? @seed_stamp : @clock
    end

    # Once per model, move cold slots between layers with identical layouts.
    # The existing allocations stay put. A donated slot has no owner in its
    # new layer until the first miss, so balancing itself copies no weights.
    def self.balance!(caches : Array(GGUFExpertCache)) : Int32
      return 0 unless CUDA.qwen4_route_slots_available?
      eligible = caches.select { |c| c.reuse? && !c.seed_pending? && !c.@indirect && c.n_slots > 64 && c.n_slots < c.n_experts - 1 }
      moved = 0
      eligible.group_by(&.slot_layout).each_value do |group|
        next if group.size < 2
        demand = group.map(&.decode_demand)
        mean = demand.sum / demand.size
        slots = group.first.n_slots
        # Preserve room for an eight-row top-8 verify and keep the cache partial.
        limit = Math.min(32, Math.min(slots - 64, group.first.n_experts - slots - 1))
        delta = demand.map { |n| (n - mean).round.to_i.clamp(-limit, limit) }
        order = demand.size.times.to_a.sort_by { |i| demand[i] }
        donors = order.select { |i| delta[i] < 0 }
        order.reverse_each do |i|
          while delta[i] > 0 && (j = donors.first?)
            group[i].take_slot(group[j])
            delta[i] -= 1
            delta[j] += 1
            donors.shift if delta[j].zero?
            moved += 1
          end
        end
      end
      moved
    end

    protected def slot_layout
      {@n_experts, @n_slots, @parts.map { |p| {p.type, p.rows, p.cols, p.bytes} }}
    end

    # Even a probationary admission has a newer stamp than the prompt
    # seeds. Count distinct resident experts, not repeated uses of one ID.
    protected def decode_demand : Int32
      sync_route_state
      @stamp.count { |stamp| stamp > @seed_stamp }
    end

    protected def take_slot(donor : GGUFExpertCache)
      @views << donor.release_slot
      @owner << @n_experts
      @stamp << 0_u64
      @n_slots += 1
      remap_slots
    end

    protected def release_slot
      s = victim
      @slot_of[@owner[s]] = -1
      view = @views[s]
      @n_slots -= 1
      if s != @n_slots
        @views[s] = @views.last
        @stamp[s] = @stamp.last
        @owner[s] = @owner.last
        @slot_of[@owner[s]] = s
      end
      @views.pop
      @stamp.pop
      @owner.pop
      remap_slots
      view
    end

    private def remap_slots
      @route_state.try(&.free!)
      @route_state = nil
      @indirect = true
    end

    def pinned_bytes : UInt64
      @pinned.try(&.bytes) || 0_u64
    end

    def device_bytes : UInt64
      @parts.sum(&.bytes) * @n_slots
    end

    def full? : Bool
      @n_slots == @n_experts
    end

    def hits : UInt64
      sync_route_state
      @hits
    end

    def misses : UInt64
      sync_route_state
      @misses
    end

    # A device miss must be resolvable without dereferencing an ordinary file mapping.
    def device_routable?(d : Int32, ff : Int32) : Bool
      return false unless (full? || @first_pinned == 0) && @n_experts <= 256 && @parts.size == 3
      return false unless d > 0 && ff > 0 && d % 256 == 0 && ff % 256 == 0
      @parts.each_with_index do |p, part|
        return false unless p.rows == (part == 2 ? ff : d) && p.cols == (part == 2 ? d : ff)
        block, values = GGUF::BLOCK_SIZE[p.type]
        return false unless p.bytes == p.rows.to_u64 // values * block * p.cols &&
                            p.bytes <= Int32::MAX && p.bytes % 16 == 0
      end
      CUDA.qwen4_route_available?
    end

    # While decoding the device owns the LRU. Transfer it only at host/device
    # transitions, e.g. prefill after a tool call or an explicit statistics query.
    def route_pairs(logits : CudaMatrix, meta : Pointer(Int32))
      route_pairs(logits, meta) { }
    end

    def route_pairs(logits : CudaMatrix, meta : Pointer(Int32), &)
      seed_default if @seed_pending
      raise "unmapped Qwen4 expert backing" unless full? || @first_pinned == 0
      raise "invalid Qwen4 router width" unless logits.cols == @n_experts
      # UInt64 words: clock/hits/misses, owners, timestamps, then (only
      # after balancing) three device pointers per slot in projection order.
      state = @route_state ||= CudaMatrix.new(1, 2 * (3 + (@indirect ? 5 : 2) * @n_slots))
      unless state.device_dirty?
        words = state.raw_data.to_unsafe.as(Pointer(UInt64))
        words[0], words[1], words[2] = @clock, @hits, @misses
        @n_slots.times do |s|
          words[3 + s] = @owner[s].to_u64
          words[3 + @n_slots + s] = @stamp[s]
          if @indirect
            3.times { |p| words[3 + 2 * @n_slots + 3 * s + p] = @views[s][p].dev_ptr.address }
          end
        end
        state.mark_host_modified!
        state.sync_to_device!("moe_lru")
      end
      state.mark_device_dirty!
      CUDA.qwen4_route(logits.device_ptr.not_nil!, meta, state.device_ptr.not_nil!.as(Pointer(UInt64)),
        logits.rows, @n_experts, @n_slots, @pools, @pinned.try(&.ptr) || Pointer(UInt8).null,
        @parts[0].bytes.to_i32, @parts[1].bytes.to_i32, @parts[2].bytes.to_i32, @reuse, @indirect) { yield }
    end

    private def sync_route_state
      state = @route_state
      return unless state && state.device_dirty?
      state.sync_from_device!("moe_lru")
      raise "Qwen4 routing state readback failed" if state.device_dirty?
      words = state.raw_data.to_unsafe.as(Pointer(UInt64))
      @clock, @hits, @misses = words[0], words[1], words[2]
      @slot_of.fill(-1)
      @n_slots.times do |s|
        @owner[s] = e = words[3 + s].to_i32
        @slot_of[e] = s if e < @n_experts
        @stamp[s] = words[3 + @n_slots + s]
      end
    end

    # The default stream orders the replacement after prior readers and before the new GEMVs.
    # A pinned source lets the CPU queue every part without waiting for each copy.
    def view(e : Int32, part : Int32) : GGUFMatrix
      seed_default if @seed_pending
      sync_route_state
      s = @slot_of[e]
      if s < 0
        s = victim
        @slot_of[@owner[s]] = -1 if @owner[s] < @n_experts
        @parts.each_with_index do |p, i|
          dst = @views[s][i].dev_ptr.as(Pointer(Void))
          src = host_part(e, i).as(Pointer(Void))
          if e >= @first_pinned
            CUDA.memcpy_async(dst, src, p.bytes, CUDA::MemcpyKind::HostToDevice, Pointer(Void).null) ||
              raise "expert cache: asynchronous upload failed"
          else
            CUDA.memcpy(dst, src, p.bytes, CUDA::MemcpyKind::HostToDevice)
          end
        end
        @owner[s] = e
        @slot_of[e] = s
        @misses += 1
      elsif part == 0
        @hits += 1
      end
      @stamp[s] = (@clock += 1)
      @views[s][part]
    end

    def view_resident(e : Int32, part : Int32) : GGUFMatrix
      seed_default if @seed_pending
      sync_route_state
      s = @slot_of[e]
      raise "expert #{e} is not resident" if s < 0
      @views[s][part]
    end

    # For a batched product (prefill): a cached expert's view, or, on a miss, the part staged into
    # GGUFMatrix's shared slot WITHOUT entering the cache. A prefill chunk touches nearly every
    # expert once, in index order, and admitting them all would cycle the LRU and evict exactly the
    # experts decode is about to need. With prompt seeding, walking cached
    # experts in index order must not overwrite the demand-based ranking.
    def view_or_stage(e : Int32, part : Int32) : GGUFMatrix
      seed_default if @seed_pending
      sync_route_state
      if (s = @slot_of[e]) >= 0
        @hits += 1 if part == 0
        @stamp[s] = (@clock += 1) unless @reuse
        return @views[s][part]
      end
      @streamed += 1 if part == 0
      p = @parts[part]
      Profile.measure("ffn.expert_stage") do
        GGUFMatrix.stage_host(p.rows, p.cols, p.type, host_part(e, part), p.bytes) ||
          raise "expert cache: could not stage #{p.bytes} bytes"
      end
    end

    getter streamed : UInt64 = 0_u64

    def part_type(part : Int32) : GGUF::GGMLType
      @parts[part].type
    end

    def part_bytes(part : Int32) : UInt64
      @parts[part].bytes
    end

    def pinned?(e : Int32) : Bool
      @first_pinned <= e < @n_experts
    end

    # Expert e's bytes of `part` in host memory.
    def host_part(e : Int32, part : Int32) : Pointer(UInt8)
      return @pinned_parts[part] + (e - @first_pinned).to_u64 * @parts[part].bytes if pinned?(e)
      @parts[part].host + e.to_u64 * @parts[part].bytes
    end

    # A miss is counted as streamed even if the grouped path later retains it.
    def batch_ptr(e : Int32, part : Int32) : Pointer(UInt8)
      seed_default if @seed_pending
      sync_route_state
      if (s = @slot_of[e]) >= 0
        @hits += 1 if part == 0
        @stamp[s] = (@clock += 1) unless @reuse
        return @views[s][part].dev_ptr
      end
      @streamed += 1 if part == 0
      Pointer(UInt8).null
    end

    private def victim : Int32
      best = 0
      @n_slots.times { |s| best = s if @stamp[s] < @stamp[best] }
      best
    end
  end

  # One part of one expert, resolved through its layer's GGUFExpertCache on every product.
  class GGUFCachedMatrix
    include QuantizedWeight

    getter rows : Int32
    getter cols : Int32

    getter cache : GGUFExpertCache

    getter expert : Int32
    getter part : Int32

    def initialize(@cache : GGUFExpertCache, @expert : Int32, @part : Int32, @rows : Int32, @cols : Int32)
    end

    # The device view now, loading the expert into the cache on a miss.
    def resolve : GGUFMatrix
      @cache.view(@expert, @part)
    end

    def ggml_type : GGUF::GGMLType
      @cache.part_type(@part)
    end

    def device_bytes : UInt64
      0_u64
    end

    def gemv(x : CudaMatrix) : CudaMatrix
      gemv_into(x, CudaMatrix.new(x.rows, @cols))
    end

    def gemv_into(x : CudaMatrix, result : CudaMatrix) : CudaMatrix
      w = x.rows > 1 ? @cache.view_or_stage(@expert, @part) : @cache.view(@expert, @part)
      w.gemv_into(x, result)
    end

    def free!
    end
  end
end
