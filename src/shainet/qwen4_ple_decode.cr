module SHAInet
  module CUDA
    alias PleOrderedProc = Proc(Pointer(Float32), Pointer(Float32), Pointer(Float32), Pointer(Float32),
                                Pointer(Float32), Pointer(Float32), Pointer(Float32), Pointer(Float32),
                                Pointer(Float32), Int32, Int32, Int32, Int32, Int32, Float32, Int32)
    alias PleCommitProc = Proc(Pointer(Float32), Int32, Int32, Int32, Int32)
    alias PleLookupProc = Proc(Pointer(UInt8), Pointer(Float32), Int32, Pointer(Int32), Int32, Int32,
                               Pointer(UInt64), Pointer(UInt64), Pointer(UInt64), UInt64, Int32)
    @@ple_ordered : PleOrderedProc?
    @@ple_commit : PleCommitProc?
    @@ple_lookup : PleLookupProc?
    @@ple_ordered_checked = false

    def qwen4_ple_ordered_available? : Bool
      {% if flag?(:enable_cuda) %}
        unless @@ple_ordered_checked
          return false unless fully_available?
          @@ple_ordered = load_kernel_proc("qwen4_ple_ordered", PleOrderedProc)
          @@ple_commit = load_kernel_proc("qwen4_ple_commit", PleCommitProc)
          @@ple_lookup = load_kernel_proc("qwen4_ple_iq4", PleLookupProc)
          @@ple_ordered_checked = true
        end
      {% end %}
      !!(@@ple_ordered && @@ple_commit && @@ple_lookup)
    end

    def qwen4_ple_iq4(table, emb, rows, tokens, prefix, eos, multiplier, offset, size, bytes)
      @@ple_lookup.not_nil!.call(table, emb, rows, tokens, prefix, eos, multiplier, offset, size, bytes) != 0 ||
        raise "Qwen4 IQ4_NL lookup failed"
    end

    def qwen4_ple_ordered(key, value, res, gated, padded, nk, nq, nc, conv, rows, hc, d, kernel, dilation, eps)
      @@ple_ordered.not_nil!.call(key, value, res, gated, padded, nk, nq, nc, conv, rows, hc, d, kernel, dilation, eps) != 0 ||
        raise "Qwen4 ordered PLE failed"
    end

    def qwen4_ple_commit(padded, keep, history, width)
      @@ple_commit.not_nil!.call(padded, keep, history, width) != 0 || raise "Qwen4 PLE commit failed"
    end
  end
end
