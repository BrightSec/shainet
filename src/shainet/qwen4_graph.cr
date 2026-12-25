module SHAInet
  module CUDA
    alias GDNQ5Proc = Proc(Pointer(Float32), Pointer(UInt8), Pointer(UInt8), Pointer(UInt8), Pointer(UInt8),
                           Pointer(Float32), Pointer(Float32), Pointer(Float32), Pointer(Float32), Int32, Int32)
    @@gdn_q5 : GDNQ5Proc?
    @@gdn_q5_checked = false

    def qwen4_gdn_q5(x, wq, wk, wv, wg, q, k, v, gate, rows) : Bool
      {% if flag?(:enable_cuda) %}
        unless @@gdn_q5_checked
          @@gdn_q5 = load_kernel_proc("qwen4_gdn_q5", GDNQ5Proc)
          @@gdn_q5_checked = true
        end
      {% end %}
      return false unless fn = @@gdn_q5
      status = fn.call(x, wq, wk, wv, wg, q, k, v, gate, rows)
      raise "Qwen4 fused Q5_K projection failed" if status < 0
      status > 0
    end

    alias GraphLaunch = Proc(Pointer(Void), Int32)
    alias GraphDestroy = Proc(Pointer(Void), Nil)
    alias GDNCapture = Proc(Pointer(UInt64), Int32, Int32, Float32, Pointer(Void))
    alias DraftCapture = Proc(LibCUBLAS::Handle, Pointer(Pointer(UInt8)), Pointer(Float32), Pointer(Float32),
                              Pointer(UInt8), Pointer(Float32), Pointer(Float32), Pointer(Void))
    alias DraftReplay = Proc(Pointer(Void), Pointer(UInt8), Int32, Int32)
    @@graph_launch : GraphLaunch?
    @@graph_destroy : GraphDestroy?
    @@gdn_capture : GDNCapture?
    @@draft_capture : DraftCapture?
    @@draft_replay : DraftReplay?
    @@graphs_checked = false
    @@graphs_enabled : Bool = ENV.fetch("SHAINET_QWEN4_GRAPHS", "1") == "1"

    def qwen4_graphs? : Bool
      return false unless @@graphs_enabled
      {% if flag?(:enable_cuda) %}
        unless @@graphs_checked
          return false unless fully_available?
          @@graph_launch = load_kernel_proc("shainet_graph_launch", GraphLaunch)
          @@graph_destroy = load_kernel_proc("shainet_graph_destroy", GraphDestroy)
          @@gdn_capture = load_kernel_proc("qwen4_gdn_capture", GDNCapture)
          @@draft_capture = load_kernel_proc("dflash2_predict_capture", DraftCapture)
          @@draft_replay = load_kernel_proc("dflash2_predict_replay", DraftReplay)
          @@graphs_checked = true
        end
      {% end %}
      !!(@@graph_launch && @@graph_destroy && @@gdn_capture)
    end

    def gdn_capture(pointers, rows, eps)
      @@gdn_capture.not_nil!.call(pointers.to_unsafe, pointers.size, rows, eps)
    end

    def graph_launch(exec)
      @@graph_launch.not_nil!.call(exec) != 0 || raise "CUDA graph launch failed"
    end

    def graph_destroy(exec)
      @@graph_destroy.not_nil!.call(exec) unless exec.null?
    end

    def draft_graph?(pos : Int32) : Bool
      pos > 1024 - DFlash2::BLOCK && qwen4_graphs? && !!(@@draft_capture && @@draft_replay)
    end

    def draft_capture(weights, emb, kv, scratch, hidden, selector)
      {% if flag?(:enable_cuda) %}
        handle = create_handle(tf32: true)
        begin
          @@draft_capture.not_nil!.call(handle, weights, emb, kv, scratch, hidden, selector)
        ensure
          destroy_handle(handle)
        end
      {% else %}
        Pointer(Void).null
      {% end %}
    end

    def draft_replay(exec, scratch, pos)
      @@draft_replay.not_nil!.call(exec, scratch, pos) != 0 || raise "DFlash2 graph launch failed"
    end

    # Each block owns at most one executable. Recheck addresses because
    # a reset, a different verify width or a prefill can replace buffers.
    class GDNGraph
      @exec = Pointer(Void).null
      @pointers = StaticArray(UInt64, 29).new(0_u64)
      @rows = 0
      @eps = 0_f32
      @failed = false

      def run(pointers : StaticArray(UInt64, 29), rows : Int32, eps : Float32) : Bool
        return false if @failed
        if @rows != rows || @eps != eps || @pointers != pointers
          CUDA.graph_destroy(@exec)
          @exec = Pointer(Void).null
          @pointers = pointers
          @rows = rows
          @eps = eps
          return false # warm up new bindings before capture
        end
        if @exec.null?
          @exec = CUDA.gdn_capture(pointers, rows, eps)
          if @exec.null?
            @failed = true
            return false
          end
        end
        CUDA.graph_launch(@exec)
        true
      end

      def finalize
        CUDA.graph_destroy(@exec)
      end
    end
  end
end
