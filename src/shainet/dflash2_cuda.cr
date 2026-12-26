module SHAInet
  module CUDA
    alias DFlashGates = Proc(Pointer(Float32), Pointer(Float32), Pointer(Float32), Pointer(Float32),
                             Pointer(Float32), Int32, Int32, Int32, Int32)
    @@dflash_gates : DFlashGates?
    alias DFlashCommit = Proc(LibCUBLAS::Handle, Pointer(Pointer(UInt8)), Pointer(Float32), Pointer(Float32),
                              Pointer(UInt8), Int32, Int32, Int32)
    alias DFlashPredict = Proc(LibCUBLAS::Handle, Pointer(Pointer(UInt8)), Pointer(Float32), Pointer(Float32),
                               Pointer(UInt8), Pointer(Float32), Pointer(Float32), Int32, Int32)
    alias DFlashSelect = Proc(Pointer(Float32), Pointer(Float32), Pointer(UInt8), Pointer(UInt8),
                              Pointer(UInt8), Pointer(Int32), Int32, Int32, Int32, Int32)
    @@dflash_commit : DFlashCommit?
    @@dflash_predict : DFlashPredict?
    @@dflash_select : DFlashSelect?
    @@dflash_select_adaptive : DFlashSelect?
    @@dflash_scores : DFlashSelect?
    alias DFlashShortlist = Proc(Pointer(Float32), Pointer(UInt8), Pointer(Float32), Int32, Int32, Int32, Int32)
    @@dflash_shortlist : DFlashShortlist?
    @@shortlist_checked = false

    def dflash2_shortlist_available? : Bool
      {% if flag?(:enable_cuda) %}
        unless @@shortlist_checked
          return false unless dflash2_available?
          @@dflash_shortlist = load_kernel_proc("dflash2_shortlist", DFlashShortlist)
          @@shortlist_checked = true
        end
      {% end %}
      !@@dflash_shortlist.nil?
    end

    def dflash2_shortlist(logits, scratch, out_ptr, vocab, rows, count) : Bool
      (fn = @@dflash_shortlist) ? fn.call(logits, scratch, out_ptr, vocab, rows, count) != 0 : false
    end

    def dflash2_available? : Bool
      {% if flag?(:enable_cuda) %}
        return false unless fully_available?
        dev = major = 0
        return false unless LibCUDARuntime.cudaGetDevice(pointerof(dev)).zero? &&
                            LibCUDARuntime.cudaDeviceGetAttribute(pointerof(major), 75, dev).zero? && major >= 8
        @@dflash_commit ||= load_kernel_proc("dflash2_commit", DFlashCommit)
        @@dflash_predict ||= load_kernel_proc("dflash2_predict", DFlashPredict)
        unless @@dflash_select
          @@dflash_select = load_kernel_proc("dflash2_select", DFlashSelect)
          @@dflash_select_adaptive = load_kernel_proc("dflash2_select_adaptive", DFlashSelect)
          @@dflash_scores = load_kernel_proc("dflash2_scores", DFlashSelect)
        end
        @@dflash_gates ||= load_kernel_proc("gdn_ab_proj_rows", DFlashGates)
      {% end %}
      !!(@@dflash_commit && @@dflash_predict && @@dflash_select && @@dflash_gates)
    end

    def dflash2_gates(x, wa, wb, ap, bp, d_model, heads, rows) : Bool
      return false unless @@dflash_gates || dflash2_available?
      (fn = @@dflash_gates) ? fn.call(x, wa, wb, ap, bp, d_model, heads, rows) != 0 : false
    end

    def dflash2_capture(dst : Pointer(Float32), src : Pointer(Float32), width : Int32, stride : Int32, rows : Int32)
      {% if flag?(:enable_cuda) %}
        bytes = width.to_u64 * 4
        status = LibCUDARuntime.cudaMemcpy2DAsync(dst.as(Pointer(Void)), stride.to_u64 * 4, src.as(Pointer(Void)),
          bytes, bytes, rows.to_u64, MemcpyKind::DeviceToDevice.value, Pointer(Void).null)
        raise "DFlash2 capture failed (CUDA #{status})" unless status.zero?
      {% else %}
        raise "CUDA disabled"
      {% end %}
    end

    def dflash2_commit(weights, taps, kv, scratch, start, rows)
      {% if flag?(:enable_cuda) %}
        handle = create_handle(tf32: true)
        begin
          @@dflash_commit.not_nil!.call(handle, weights, taps, kv, scratch, start, rows) != 0 ||
            raise "DFlash2 context projection failed"
        ensure
          destroy_handle(handle)
        end
      {% else %}
        raise "CUDA disabled"
      {% end %}
    end

    def dflash2_predict(weights, emb, kv, scratch, hidden, selector, pos)
      {% if flag?(:enable_cuda) %}
        handle = create_handle(tf32: true)
        begin
          @@dflash_predict.not_nil!.call(handle, weights, emb, kv, scratch, hidden, selector, pos) != 0 ||
            raise "DFlash2 prediction failed"
        ensure
          destroy_handle(handle)
        end
      {% else %}
        raise "CUDA disabled"
      {% end %}
    end

    def dflash2_adaptive_available? : Bool
      !@@dflash_select_adaptive.nil?
    end

    def dflash2_scores_available? : Bool
      !@@dflash_scores.nil?
    end

    def dflash2_scores(logits, hidden, pred, succ, scratch, out_ptr, anchor, vocab, rows) : Bool
      (fn = @@dflash_scores) ? fn.call(logits, hidden, pred, succ, scratch, out_ptr, anchor, vocab, rows) != 0 : false
    end

    def dflash2_select(logits, hidden, pred, succ, scratch, out_ptr, anchor, vocab, rows, *, adaptive : Bool = false) : Bool
      fn = adaptive ? @@dflash_select_adaptive : @@dflash_select
      fn ? fn.call(logits, hidden, pred, succ, scratch, out_ptr, anchor, vocab, rows) != 0 : false
    end
  end
end
