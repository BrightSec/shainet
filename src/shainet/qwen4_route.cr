module SHAInet
  module CUDA
    alias RouteProc = Proc(Pointer(Float32), Pointer(Int32), Pointer(UInt64), Int32, Int32, Int32,
                           Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Int32, Int32, Int32, Int32)
    @@route : RouteProc?
    alias PrefillTop8Proc = Proc(Pointer(Float32), Pointer(Float32), Int32, Int32, Int32)
    @@prefill_top8 : PrefillTop8Proc?
    alias ReuseProc = Proc(Pointer(Float32), Pointer(Int32), Pointer(UInt64), Int32, Int32, Int32,
                           Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Int32, Int32, Int32, Pointer(Void), Int32)
    @@route_reuse : ReuseProc?
    @@route_slots : ReuseProc?
    @@route_stream = Pointer(Void).null
    @@route_ready = Pointer(Void).null
    @@route_done = Pointer(Void).null
    @@route_checked = false
    @@reuse_checked = false

    def qwen4_route_available? : Bool
      return false unless moe_pairs_available?
      {% if flag?(:enable_cuda) %}
        unless @@route_checked
          cap = load_kernel_proc("qwen4_route_available", Proc(Int32))
          @@route = load_kernel_proc("qwen4_route", RouteProc) if cap && cap.call != 0
          @@prefill_top8 = load_kernel_proc("qwen4_prefill_top8", PrefillTop8Proc) if @@route
          @@route_reuse = load_kernel_proc("qwen4_route_reuse", ReuseProc) if @@route
          @@route_slots = load_kernel_proc("qwen4_route_slots", ReuseProc) if @@route
          @@route_checked = true
        end
      {% end %}
      !@@route.nil?
    end

    def qwen4_prefill_top8(logits, dst, rows, experts) : Bool
      return false unless fn = @@prefill_top8
      raise "Qwen4 prefill selection failed" if fn.call(logits, dst, rows, experts).zero?
      true
    end

    def qwen4_route_reuse_available? : Bool
      return false unless qwen4_route_available? && @@route_reuse
      unless @@reuse_checked
        @@reuse_checked = true
        @@route_stream = stream_create_non_blocking
        return false if @@route_stream.null?
        @@route_ready = event_create
        @@route_done = event_create
      end
      !@@route_stream.null? && !@@route_ready.null? && !@@route_done.null?
    end

    def qwen4_route_slots_available? : Bool
      qwen4_route_reuse_available? && !@@route_slots.nil?
    end

    def qwen4_route(logits, meta, state, rows, experts, slots, pools, backing, gate, up, down)
      qwen4_route(logits, meta, state, rows, experts, slots, pools, backing, gate, up, down, false) { }
    end

    def qwen4_route(logits, meta, state, rows, experts, slots, pools, backing, gate, up, down, reuse : Bool, indirect : Bool = false, &)
      args = {logits, meta, state, rows, experts, slots, pools[0], pools[1], pools[2], backing, gate, up, down}
      unless reuse
        fn = @@route || raise "Qwen4 device routing unavailable"
        raise "Qwen4 device routing failed" if fn.call(*args).zero?
        return
      end
      # Order cache mutation after the router and all earlier readers, then
      # let the shared expert run while the routed weights cross PCIe.
      stream = @@route_stream
      event_record(@@route_ready) && stream_wait_event(stream, @@route_ready) || raise "Qwen4 route fork failed"
      begin
        fn = indirect ? @@route_slots : @@route_reuse
        raise "Qwen4 device routing failed" if fn.not_nil!.call(*args, stream).zero?
        yield
      ensure
        event_record(@@route_done, stream) && stream_wait_event(Pointer(Void).null, @@route_done) ||
          raise "Qwen4 route join failed"
      end
    end
  end
end
