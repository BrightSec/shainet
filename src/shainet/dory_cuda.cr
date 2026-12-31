module SHAInet::CUDA
  private alias FPtr = Pointer(Float32)
  private alias DoryProject = Proc(Pointer(UInt8), FPtr, FPtr, Int32, Int32, Int32, Int32, Float32, Int32)
  private alias DoryTransform = Proc(FPtr, FPtr, FPtr, FPtr, FPtr, Int32, Int32, Int32)
  private alias DoryBlend = Proc(FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, Int32, Int32, Int32)
  private alias DoryGDP = Proc(FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr, FPtr,
                               Int32, Int32, Int32, Int32, Int32, Int32, Int32, Float32, Int32)
  @@dory_project : DoryProject?
  @@dory_transform : DoryTransform?
  @@dory_blend : DoryBlend?
  @@dory_gdp : DoryGDP?

  def dory_available? : Bool
    {% if flag?(:enable_cuda) %}
      return false unless fully_available?
      @@dory_project ||= load_kernel_proc("dory_project", DoryProject)
      @@dory_transform ||= load_kernel_proc("dory_transform", DoryTransform)
      @@dory_blend ||= load_kernel_proc("dory_blend", DoryBlend)
      @@dory_gdp ||= load_kernel_proc("dory_gdp", DoryGDP)
    {% end %}
    !!(@@dory_project && @@dory_transform && @@dory_blend && @@dory_gdp)
  end

  def dory_project(w, x, dst, type, m, n, k, scale)
    raise "Dory2 projection failed" if @@dory_project.not_nil!.call(w, x, dst, type, m, n, k, scale).zero?
  end

  def dory_transform(x, scale, shift, res, mix, rows, cols)
    raise "Dory2 transform failed" if @@dory_transform.not_nil!.call(x, scale, shift, res, mix, rows, cols).zero?
  end

  def dory_blend(state, candidate, logits, bias, alpha, gate, rows, cols)
    raise "Dory2 blend failed" if @@dory_blend.not_nil!.call(state, candidate, logits, bias, alpha, gate, rows, cols).zero?
  end

  def dory_gdp(dst, state, history, mixed, weights, v, k, q, z, alpha, beta, a, dt, gamma, rows, heads, groups, sk, sv, writes, kernel, eps)
    status = @@dory_gdp.not_nil!.call(dst, state, history, mixed, weights, v, k, q, z, alpha, beta, a, dt,
      gamma, rows, heads, groups, sk, sv, writes, kernel, eps)
    raise "Dory2 gated delta product failed" if status.zero?
  end
end
