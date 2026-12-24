module SHAInet
  module CUDA
    alias PairGraphCreate = Proc(Pointer(Float32), Pointer(Int32), Pointer(Float32), Pointer(Float32),
                                 Pointer(Float32), Pointer(Float32), Pointer(Float32), Int32, Int32, Int32, Int32, Int32, Int32, Int32, Pointer(Void))
    alias PairGraphLaunch = Proc(Pointer(Void), Int32)
    alias PairGraphDestroy = Proc(Pointer(Void), Nil)
    @@graph_checked = false
    @@graph_create : PairGraphCreate?
    @@graph_launch : PairGraphLaunch?
    @@graph_destroy : PairGraphDestroy?

    def pair_graph? : Bool
      {% if flag?(:enable_cuda) %}
        unless @@graph_checked
          @@graph_create = load_kernel_proc("moe_graph_create", PairGraphCreate)
          @@graph_launch = load_kernel_proc("moe_graph_launch", PairGraphLaunch)
          @@graph_destroy = load_kernel_proc("moe_graph_destroy", PairGraphDestroy)
          @@graph_checked = true
        end
      {% end %}
      !!(@@graph_create && @@graph_launch && @@graph_destroy)
    end

    def new_pair_graph : PairGraph?
      if pair_graph?
        PairGraph.new(@@graph_create.not_nil!, @@graph_launch.not_nil!, @@graph_destroy.not_nil!)
      end
    end

    # Bound to one layer. Never replay a stale pointer after a prefill, MTP
    # window change or workspace allocation. Capture only on a repeated shape.
    class PairGraph
      alias Args = Tuple(Pointer(Float32), Pointer(Int32), Pointer(Float32), Pointer(Float32),
                         Pointer(Float32), Pointer(Float32), Pointer(Float32), Int32, Int32, Int32, Int32, Int32, Int32, Int32)
      @args : Args?
      @exec = Pointer(Void).null
      @failed = false

      getter launches = 0_u64

      def initialize(@create : PairGraphCreate, @launch : PairGraphLaunch, @destroy : PairGraphDestroy)
      end

      def replay(args : Args) : Bool
        return false if @failed
        if @args != args
          release
          @args = args
          return false
        end
        if @exec.null?
          @exec = @create.call(*args)
          if @exec.null?
            @failed = true
            return false
          end
        end
        status = @launch.call(@exec)
        raise "MoE CUDA graph launch failed (CUDA #{status})" unless status.zero?
        @launches += 1
        true
      end

      private def release
        @destroy.call(@exec) unless @exec.null?
        @exec = Pointer(Void).null
      end

      def finalize
        release
      end
    end
  end
end
