module SHAInet
  module CUDA
    # Borrowed until the next QSA selection, like the shared attention workspace.
    record QSASelection, cells : Pointer(Int32), counts : Pointer(Int32), ld : Int32 do
      def row(r : Int32) : self
        self.class.new(cells + r * ld, counts + r, ld)
      end
    end

    alias QsaNormProc = Proc(Pointer(Float32), Pointer(Float32), Pointer(Float64), Int32, Int32, Int32, Int32, Float32, Int32)
    alias QsaPoolProc = Proc(Pointer(Float32), Pointer(Float32), Pointer(Float32), Pointer(Float64), Int32, Int32, Int32, Int32, Float32, Int32)
    alias QsaSelectProc = Proc(Pointer(Float32), Pointer(Int32), Pointer(Int32), Int32, Int32, Int32, Int32, Int32, Int32, Int32)
    @@qsa_decode_checked = false
    @@qsa_norm : QsaNormProc?
    @@qsa_pool : QsaPoolProc?
    @@qsa_select : QsaSelectProc?
    @@qsa_max_rows = 8

    def qwen4_qsa_decode_available? : Bool
      return false unless qwen4_selected_attention_available?
      {% if flag?(:enable_cuda) %}
        unless @@qsa_decode_checked
          @@qsa_decode_checked = true
          @@qsa_norm = load_kernel_proc("qwen4_qsa_norm", QsaNormProc)
          @@qsa_pool = load_kernel_proc("qwen4_qsa_pool", QsaPoolProc)
          @@qsa_select = load_kernel_proc("qwen4_qsa_select", QsaSelectProc)
          if max_rows = load_kernel_proc("qwen4_qsa_max_rows", Proc(Int32))
            @@qsa_max_rows = max_rows.call
          end
        end
      {% end %}
      !!(@@qsa_norm && @@qsa_select)
    end

    def qwen4_qsa_pool_available? : Bool
      qwen4_qsa_decode_available? && !@@qsa_pool.nil?
    end

    def qwen4_qsa_max_rows : Int32
      qwen4_qsa_decode_available? ? @@qsa_max_rows : 0
    end

    def qwen4_qsa_pool(raw, dst, gamma, angles, groups, pool, dim, rot, eps) : Bool
      (fn = @@qsa_pool) ? fn.call(raw, dst, gamma, angles, groups, pool, dim, rot, eps) != 0 : false
    end

    def qwen4_qsa_norm(q : Pointer(Float32), gamma : Pointer(Float32), angles : Pointer(Float64),
                       rows : Int32, heads : Int32, dim : Int32, rot : Int32, eps : Float32) : Bool
      (fn = @@qsa_norm) ? fn.call(q, gamma, angles, rows, heads, dim, rot, eps) != 0 : false
    end

    def qwen4_qsa_select(scores : Pointer(Float32), sel : QSASelection, stride : Int32, rows : Int32,
                         start : Int32, pool : Int32, blocks : Int32) : Bool
      (fn = @@qsa_select) ? fn.call(scores, sel.cells, sel.counts, stride, rows, start, pool, blocks, sel.ld) != 0 : false
    end
  end
end
