{% skip_file unless flag?(:x86_64) && !flag?(:interpreted) && !flag?(:win32) %}

module SHAInet::CPUKernels
  # Keep consecutive tokens of the same 256-element block together. A worker
  # expands a weight block once, then consumes all these tokens before moving
  # on. Only the active block (not a second copy of the model) is expanded.
  private def self.project_k_avx2(type, x, w, y, m, n, k)
    blocks = k // 256
    stride = blocks.to_i64 * GGUF::BLOCK_SIZE[type][0]
    batch = (393216 // k).clamp(1, Math.min(128, m))
    scales = Pointer(Float32).malloc(batch * blocks)
    quants = Pointer(Int8).malloc(batch * k)
    sums = Pointer(Int16).malloc(batch * blocks * 16)
    (0...m).step(batch) do |start|
      rows = Math.min(batch, m - start)
      parallel(rows * blocks, 256_i64) do |first, last|
        (first...last).each do |i|
          b, r = i.divmod(rows)
          scales[i] = quantize(x + (start + r).to_i64 * k + b * 256, quants + i * 256, sums + i * 16)
        end
      end
      parallel(n, rows.to_i64 * k) do |first, last|
        accum = uninitialized Float32[128]
        codes = uninitialized UInt8[256]
        factors = uninitialized Int16[128]
        offsets = uninitialized Int16[16]
        dots = uninitialized Int32[256]
        (first...last).each do |col|
          accum.to_unsafe.clear(rows)
          src = w + col * stride
          blocks.times do |b|
            if type.q4_k?
              unpack_k4(src, codes.to_unsafe, factors.to_unsafe, offsets.to_unsafe)
              d = half(src)
              dmin = half(src + 2)
              src += 144
            else
              unpack_k6(src, codes.to_unsafe, factors.to_unsafe, offsets.to_unsafe)
              d = half(src + 208)
              dmin = 0_f32
              src += 210
            end
            i = b * rows
            k_dots(codes.to_unsafe, factors.to_unsafe, offsets.to_unsafe, quants + i * 256, sums + i * 16, dots.to_unsafe, rows)
            src_dot = dots.to_unsafe
            dst = accum.to_unsafe
            if type.q4_k?
              rows.times { |r| dst[r] += scales[i + r] * (d * src_dot[2 * r] - dmin * src_dot[2 * r + 1]) }
            else
              rows.times { |r| dst[r] += scales[i + r] * d * (src_dot[2 * r] &- src_dot[2 * r + 1]) }
            end
          end
          rows.times { |r| y[(start + r).to_i64 * n + col] = accum[r] }
        end
      end
    end
  end

  private def self.unpack_k4(src, codes, factors, offsets)
    {% for g in 0...8 %}
      sc, mn = HFLoader.get_scale_min_k4_host({{ g }}, src + 4)
      offsets[{{ g * 2 }}] = offsets[{{ g * 2 + 1 }}] = mn.to_i16
      factors.as(StaticArray(Int16, 16)*)[{{ g }}] = StaticArray(Int16, 16).new(sc.to_i16)
    {% end %}
    asm("
      vpcmpeqb %ymm0, %ymm0, %ymm0
      vpsrlw $$12, %ymm0, %ymm0
      vpackuswb %ymm0, %ymm0, %ymm0
      xorq %rax, %rax
      2:
        vmovdqu 16($0,%rax), %ymm1
        vpsrlw $$4, %ymm1, %ymm2
        vpand %ymm0, %ymm1, %ymm1
        vpand %ymm0, %ymm2, %ymm2
        vmovdqu %ymm1, ($1,%rax,2)
        vmovdqu %ymm2, 32($1,%rax,2)
        addq $$32, %rax
        cmpq $$128, %rax
        jne 2b
      vzeroupper
    " :: "r"(src), "r"(codes) : "rax", "xmm0", "xmm1", "xmm2", "cc", "memory" : "volatile")
  end

  private def self.unpack_k6(src, codes, factors, offsets)
    {% for g in 0...16 %}
      sc = src[{{ 192 + g }}].to_i8!.to_i16
      offsets[{{ g }}] = sc * 32
      factors.as(StaticArray(Int16, 8)*)[{{ g }}] = StaticArray(Int16, 8).new(sc)
    {% end %}
    # Four 32-byte runs share one plane of two-bit high fields.
    asm("
      vpcmpeqb %ymm0, %ymm0, %ymm0
      vpsrlw $$14, %ymm0, %ymm1
      vpackuswb %ymm1, %ymm1, %ymm1
      vpsllw $$4, %ymm1, %ymm1
      vpsrlw $$12, %ymm0, %ymm0
      vpackuswb %ymm0, %ymm0, %ymm0
      xorq %rax, %rax
      2:
        vmovdqu ($0,%rax,2), %ymm2
        vmovdqu 32($0,%rax,2), %ymm3
        vmovdqu 128($0,%rax), %ymm4
        vpsrlw $$4, %ymm2, %ymm5
        vpsrlw $$4, %ymm3, %ymm6
        vpand %ymm0, %ymm2, %ymm2
        vpand %ymm0, %ymm3, %ymm3
        vpand %ymm0, %ymm5, %ymm5
        vpand %ymm0, %ymm6, %ymm6
        vpsllw $$4, %ymm4, %ymm7
        vpsllw $$2, %ymm4, %ymm8
        vpsrlw $$2, %ymm4, %ymm9
        vpand %ymm1, %ymm7, %ymm7
        vpand %ymm1, %ymm8, %ymm8
        vpand %ymm1, %ymm4, %ymm4
        vpand %ymm1, %ymm9, %ymm9
        vpor %ymm7, %ymm2, %ymm2
        vpor %ymm8, %ymm3, %ymm3
        vpor %ymm4, %ymm5, %ymm5
        vpor %ymm9, %ymm6, %ymm6
        vmovdqu %ymm2, ($1,%rax,4)
        vmovdqu %ymm3, 32($1,%rax,4)
        vmovdqu %ymm5, 64($1,%rax,4)
        vmovdqu %ymm6, 96($1,%rax,4)
        addq $$32, %rax
        cmpq $$64, %rax
        jne 2b
      vzeroupper
    " :: "r"(src), "r"(codes) : "rax", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "cc", "memory" : "volatile")
  end

  # Unsigned codes are at most 63, so adjacent products with signed Q8
  # activations fit in 16 bits. Widen before applying signed group scales.
  # Sum the affine correction separately to preserve the scalar FP32 order.
  @[NoInline]
  private def self.k_dots(codes, factors, offsets, q, sums, dots, rows) : Nil
    asm("
      vmovdqu ($0), %ymm0
      vmovdqu 32($0), %ymm1
      vmovdqu 64($0), %ymm2
      vmovdqu 96($0), %ymm3
      vmovdqu 128($0), %ymm4
      vmovdqu 160($0), %ymm5
      vmovdqu 192($0), %ymm6
      vmovdqu 224($0), %ymm7
      vmovdqu ($2), %ymm8
      xorq %rax, %rax
      xorq %rcx, %rcx
      2:
        vpmaddubsw ($3,%rax,8), %ymm0, %ymm9
        vpmaddubsw 32($3,%rax,8), %ymm1, %ymm10
        vpmaddubsw 64($3,%rax,8), %ymm2, %ymm11
        vpmaddubsw 96($3,%rax,8), %ymm3, %ymm12
        vpmaddwd ($4,%rax), %ymm8, %ymm15
        vpmaddwd ($1), %ymm9, %ymm9
        vpmaddwd 32($1), %ymm10, %ymm10
        vpmaddwd 64($1), %ymm11, %ymm11
        vpmaddwd 96($1), %ymm12, %ymm12
        vpmaddubsw 128($3,%rax,8), %ymm4, %ymm13
        vpmaddubsw 160($3,%rax,8), %ymm5, %ymm14
        vpaddd %ymm10, %ymm9, %ymm9
        vpaddd %ymm12, %ymm11, %ymm11
        vpmaddubsw 192($3,%rax,8), %ymm6, %ymm10
        vpmaddubsw 224($3,%rax,8), %ymm7, %ymm12
        vpmaddwd 128($1), %ymm13, %ymm13
        vpmaddwd 160($1), %ymm14, %ymm14
        vpmaddwd 192($1), %ymm10, %ymm10
        vpmaddwd 224($1), %ymm12, %ymm12
        vpaddd %ymm11, %ymm9, %ymm9
        vpaddd %ymm14, %ymm13, %ymm13
        vpaddd %ymm12, %ymm10, %ymm10
        vpaddd %ymm13, %ymm9, %ymm9
        vpaddd %ymm10, %ymm9, %ymm9
        vphaddd %ymm15, %ymm9, %ymm9
        vphaddd %ymm9, %ymm9, %ymm9
        vextracti128 $$1, %ymm9, %xmm10
        vpaddd %xmm10, %xmm9, %xmm9
        vmovq %xmm9, ($5,%rcx,8)
        addq $$32, %rax
        incq %rcx
        cmpq $6, %rcx
        jne 2b
      vzeroupper
    " :: "r"(codes), "r"(factors), "r"(offsets), "r"(q), "r"(sums), "r"(dots), "r"(rows.to_i64) # ameba:disable Lint/UnusedExpression
 : "rax", "rcx", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory" : "volatile")
  end
end
