module SHAInet
  module CUDA
    alias RouteProc = Proc(Pointer(Float32), Pointer(Int32), Pointer(UInt64), Int32, Int32, Int32,
                           Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Int32, Int32, Int32, Int32)
    @@route : RouteProc?
    @@route_checked = false

    def qwen4_route_available? : Bool
      return false unless moe_pairs_available?
      {% if flag?(:enable_cuda) %}
        unless @@route_checked
          cap = load_kernel_proc("qwen4_route_available", Proc(Int32))
          @@route = load_kernel_proc("qwen4_route", RouteProc) if cap && cap.call != 0
          @@route_checked = true
        end
      {% end %}
      !@@route.nil?
    end

    def qwen4_route(logits, meta, state, rows, experts, slots, pools, backing, gate, up, down)
      fn = @@route || raise "Qwen4 device routing unavailable"
      fn.call(logits, meta, state, rows, experts, slots, pools[0], pools[1], pools[2], backing, gate, up, down) != 0 ||
        raise "Qwen4 device routing failed"
    end
  end
end
