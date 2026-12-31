{% skip_file unless flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}

module SHAInet::CPUKernels
  # The binary is portable: check both CPU features and OS support for YMM
  # state before running any AVX instruction, even in a generic release build.
  private def self.avx2? : Bool
    flags = uninitialized UInt32
    asm("cpuid" : "={eax}"(flags) : "{eax}"(0) : "ebx", "ecx", "edx" : "volatile") # ameba:disable Lint/UnusedExpression
    return false if flags < 7
    asm("cpuid" : "={ecx}"(flags) : "{eax}"(1) : "eax", "ebx", "edx" : "volatile") # ameba:disable Lint/UnusedExpression
    return false unless (flags & 0x18000000) == 0x18000000
    asm("xgetbv" : "={eax}"(flags) : "{ecx}"(0) : "edx" : "volatile") # ameba:disable Lint/UnusedExpression
    return false unless (flags & 6) == 6
    asm("cpuid" : "={ebx}"(flags) : "{eax}"(7), "{ecx}"(0) : "eax", "ecx", "edx" : "volatile") # ameba:disable Lint/UnusedExpression
    flags.bit(5) == 1
  end

  private AVX2        = ENV["SHAINET_CPU_AVX2"]? != "0" && avx2?
  private FP4_X2      = FP4.map { |v| (v * 2).to_i8 }
  private HALF_SCALES = Pointer(Float32).malloc(256) { |i| NV_SCALES[i] * 0.5_f32 }

  # Decode 16 signed E2M1 codes with one byte shuffle. The doubled codes
  # are exact integers; halve the scale to compensate. Keep mul/add separate
  # and consume low nibbles first to match the portable eight-lane reduction.
  @[NoInline]
  private def self.dot_nvfp4_avx2(x : Float32*, src : UInt8*, k : Int32) : Float32
    sums = uninitialized Float32[8]
    asm("
      vmovdqu ($3), %xmm4
      vpcmpeqb %xmm5, %xmm5, %xmm5
      vpsrlw $$12, %xmm5, %xmm5
      vpackuswb %xmm5, %xmm5, %xmm5
      vxorps %ymm0, %ymm0, %ymm0
      movq $0, %r8
      movq $1, %r9
      2:
        xorl %ecx, %ecx
      3:
        movzbl (%r9,%rcx), %eax
        vbroadcastss ($4,%rax,4), %ymm3
        vmovq 4(%r9,%rcx,8), %xmm1
        vpsrlw $$4, %xmm1, %xmm2
        vpunpcklqdq %xmm2, %xmm1, %xmm1
        vpand %xmm5, %xmm1, %xmm1
        vpshufb %xmm1, %xmm4, %xmm1
        vpsrldq $$8, %xmm1, %xmm2
        vpmovsxbd %xmm1, %ymm1
        vpmovsxbd %xmm2, %ymm2
        vcvtdq2ps %ymm1, %ymm1
        vcvtdq2ps %ymm2, %ymm2
        vmulps %ymm3, %ymm1, %ymm1
        vmulps %ymm3, %ymm2, %ymm2
        vmulps (%r8), %ymm1, %ymm1
        vmulps 32(%r8), %ymm2, %ymm2
        vaddps %ymm1, %ymm0, %ymm0
        vaddps %ymm2, %ymm0, %ymm0
        addq $$64, %r8
        incq %rcx
        cmpq $$4, %rcx
        jne 3b
        addq $$36, %r9
        cmpq $2, %r8
        jne 2b
      vmovups %ymm0, ($5)
      vzeroupper
    " :: "r"(x), "r"(src), "r"(x + k), "r"(FP4_X2.to_unsafe), "r"(HALF_SCALES), "r"(sums.to_unsafe) # ameba:disable Lint/UnusedExpression
 : "rax", "rcx", "r8", "r9", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "cc", "memory" : "volatile")
    reduce8(sums)
  end

  # Four independent row accumulators share each eight-float weight load.
  @[NoInline]
  private def self.dot4_avx2(x : Float32*, w : Float32*, dst : Float32*, n : Int32, k : Int32) : Nil
    sums = uninitialized Float32[8][4]
    asm("
      vxorps %ymm0, %ymm0, %ymm0
      vxorps %ymm1, %ymm1, %ymm1
      vxorps %ymm2, %ymm2, %ymm2
      vxorps %ymm3, %ymm3, %ymm3
      xorq %rax, %rax
      2:
        vmovups ($0,%rax), %ymm4
        vmulps ($1,%rax), %ymm4, %ymm5
        vaddps %ymm5, %ymm0, %ymm0
        vmulps ($2,%rax), %ymm4, %ymm5
        vaddps %ymm5, %ymm1, %ymm1
        vmulps ($3,%rax), %ymm4, %ymm5
        vaddps %ymm5, %ymm2, %ymm2
        vmulps ($4,%rax), %ymm4, %ymm5
        vaddps %ymm5, %ymm3, %ymm3
        addq $$32, %rax
        cmpq $5, %rax
        jne 2b
      vmovups %ymm0, ($6)
      vmovups %ymm1, 32($6)
      vmovups %ymm2, 64($6)
      vmovups %ymm3, 96($6)
      vzeroupper
    " :: "r"(w), "r"(x), "r"(x + k), "r"(x + 2_i64 * k), "r"(x + 3_i64 * k), "r"(4_i64 * k), "r"(sums.to_unsafe) # ameba:disable Lint/UnusedExpression
 : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "cc", "memory" : "volatile")
    4.times { |i| dst[i.to_i64 * n] = reduce8(sums[i]) }
  end
end
