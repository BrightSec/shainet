require "json"

module SHAInet
  # Reads tensors from HuggingFace SafeTensors files without any Python dependency.
  # Format: [8-byte u64 LE header_size][JSON header][raw tensor data]
  module SafeTensors
    enum DType
      F16
      BF16
      F32
      F64
      I8
      I16
      I32
      I64
      U8
      U16
      U32
      U64
      BOOL

      def byte_size : Int32
        case self
        when F16, BF16, I16, U16 then 2
        when F32, I32, U32       then 4
        when F64, I64, U64       then 8
        when I8, U8, BOOL        then 1
        else                          raise "Unknown dtype byte size"
        end
      end
    end

    record TensorInfo, dtype : DType, shape : Array(Int64), data_offset_start : Int64, data_offset_end : Int64

    class File
      getter tensors : Hash(String, TensorInfo)
      getter metadata : Hash(String, String)?
      @io : ::IO
      @data_offset : Int64 # byte position where tensor data begins

      def initialize(path : String)
        io = ::File.open(path, "rb")
        @io = io
        file_size = io.size
        @metadata = nil

        # Read header size (first 8 bytes, u64 LE)
        header_size_bytes = Bytes.new(8)
        @io.read_fully(header_size_bytes)
        header_size = IO::ByteFormat::LittleEndian.decode(UInt64, header_size_bytes)

        # Guard against corrupt/malicious files (100MB header limit)
        raise "SafeTensors header too large: #{header_size} bytes" if header_size > 100_000_000_u64

        # Read JSON header
        header_bytes = Bytes.new(header_size.to_i32)
        @io.read_fully(header_bytes)
        header_json = JSON.parse(String.new(header_bytes))

        @data_offset = 8_i64 + header_size.to_i64
        payload_size = file_size - @data_offset
        @tensors = Hash(String, TensorInfo).new

        header_json.as_h.each do |key, value|
          if key == "__metadata__"
            @metadata = value.as_h.transform_values(&.as_s)
            next
          end

          obj = value.as_h
          dtype = DType.parse(obj["dtype"].as_s)
          shape = obj["shape"].as_a.map(&.as_i64)
          offsets = obj["data_offsets"].as_a
          raise ArgumentError.new("SafeTensors: tensor '#{key}' needs two byte offsets") unless offsets.size == 2
          start_offset = offsets[0].as_i64
          end_offset = offsets[1].as_i64
          unless 0 <= start_offset <= end_offset <= payload_size
            raise ArgumentError.new("SafeTensors: tensor '#{key}' byte offsets outside payload")
          end
          raise ArgumentError.new("SafeTensors: tensor '#{key}' has a negative shape dimension") if shape.any? { |dim| dim < 0 }
          expected_bytes = begin
            shape.reduce(1_i64) { |count, dim| count * dim } * dtype.byte_size
          rescue OverflowError
            raise ArgumentError.new("SafeTensors: tensor '#{key}' shape byte size overflows Int64")
          end
          unless end_offset - start_offset == expected_bytes
            raise ArgumentError.new("SafeTensors: tensor '#{key}' byte count does not match shape and dtype (expected #{expected_bytes})")
          end

          @tensors[key] = TensorInfo.new(dtype, shape, start_offset, end_offset)
        end
        complete = true
      ensure
        io.try(&.close) unless complete
      end

      def close
        @io.close
      end

      def tensor_names : Array(String)
        @tensors.keys
      end

      def has_tensor?(name : String) : Bool
        @tensors.has_key?(name)
      end

      # Stream a tensor in its original encoding. Each chunk borrows the caller's
      # buffer until the next iteration.
      def each_raw_chunk(name : String, buffer : Bytes, &)
        raise ArgumentError.new("empty tensor read buffer") if buffer.empty?
        info = @tensors[name]
        @io.seek(@data_offset + info.data_offset_start)
        remaining = info.data_offset_end - info.data_offset_start
        while remaining > 0
          chunk = buffer[0, Math.min(remaining, buffer.size).to_i]
          @io.read_fully(chunk)
          yield chunk
          remaining -= chunk.size
        end
      end

      # Selected rows of a 2-D tensor as fp32 [rows.size, cols], reading only those rows: a large
      # embedding table (Qwen3-TTS's text embedding is 151936 x 2048) needs a handful of rows per
      # prompt, not 1.2 GB.
      def read_rows(name : String, rows : Array(Int32)) : SimpleMatrix
        info = @tensors[name]? || raise "Tensor '#{name}' not found"
        raise ArgumentError.new("read_rows: '#{name}' is not 2-D") unless info.shape.size == 2
        n_rows = info.shape[0]
        cols = info.shape[1].to_i32
        es = info.dtype.byte_size
        raise ArgumentError.new("read_rows: unsupported dtype #{info.dtype}") unless info.dtype.f32? || info.dtype.bf16? || info.dtype.f16?
        res = SimpleMatrix.new(rows.size, cols)
        raw = Bytes.new(cols * es)
        rows.each_with_index do |r, i|
          raise ArgumentError.new("read_rows: row #{r} outside #{name} (#{n_rows} rows)") unless 0 <= r < n_rows
          @io.seek(@data_offset + info.data_offset_start + r.to_i64 * cols * es)
          @io.read_fully(raw)
          base = i * cols
          cols.times do |c|
            v = case info.dtype
                when .f32?
                  IO::ByteFormat::LittleEndian.decode(Float32, raw[c * 4, 4])
                when .bf16?
                  bf16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[c * 2, 2]))
                else
                  f16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[c * 2, 2]))
                end
            res.data[base + c] = v
          end
        end
        res
      end

      # Read a tensor as Float32 array (handles F32 and F16 conversion)
      def read_f32(name : String) : Array(Float32)
        info = @tensors[name]? || raise "Tensor '#{name}' not found"
        byte_count = (info.data_offset_end - info.data_offset_start).to_i64

        @io.seek(@data_offset + info.data_offset_start)
        raw = Bytes.new(byte_count)
        @io.read_fully(raw)

        case info.dtype
        when .f32?
          count = (byte_count // 4).to_i32
          Array(Float32).new(count) do |i|
            IO::ByteFormat::LittleEndian.decode(Float32, raw[i * 4, 4])
          end
        when .f16?
          count = (byte_count // 2).to_i32
          Array(Float32).new(count) do |i|
            f16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[i * 2, 2]))
          end
        when .bf16?
          count = (byte_count // 2).to_i32
          Array(Float32).new(count) do |i|
            bf16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[i * 2, 2]))
          end
        when .f64?
          count = (byte_count // 8).to_i32
          Array(Float32).new(count) do |i|
            IO::ByteFormat::LittleEndian.decode(Float64, raw[i * 8, 8]).to_f32
          end
        else
          raise "Unsupported dtype #{info.dtype} for float conversion"
        end
      end

      # Read a tensor as Float64 array
      def read_f64(name : String) : Array(Float64)
        info = @tensors[name]? || raise "Tensor '#{name}' not found"
        byte_count = (info.data_offset_end - info.data_offset_start).to_i64

        @io.seek(@data_offset + info.data_offset_start)
        raw = Bytes.new(byte_count)
        @io.read_fully(raw)

        case info.dtype
        when .f32?
          count = (byte_count // 4).to_i32
          Array(Float64).new(count) do |i|
            IO::ByteFormat::LittleEndian.decode(Float32, raw[i * 4, 4]).to_f64
          end
        when .f64?
          count = (byte_count // 8).to_i32
          Array(Float64).new(count) do |i|
            IO::ByteFormat::LittleEndian.decode(Float64, raw[i * 8, 8])
          end
        when .f16?
          count = (byte_count // 2).to_i32
          Array(Float64).new(count) do |i|
            f16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[i * 2, 2])).to_f64
          end
        when .bf16?
          count = (byte_count // 2).to_i32
          Array(Float64).new(count) do |i|
            bf16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, raw[i * 2, 2])).to_f64
          end
        else
          raise "Unsupported dtype #{info.dtype} for float conversion"
        end
      end

      # Read tensor into a 2D SimpleMatrix (row-major)
      # Read a tensor already transposed, allocating ONLY the destination.
      #
      # `read_matrix(name).transpose` holds both orientations at once, and on this codebase every
      # HF weight needs transposing ([out, in] on disk, [in, out] for x * W). That doubling is
      # what OOM-killed a 9B fp32 load: Boehm's heap does not shrink, so each tensor's discarded
      # Read `size` bytes into `ptr` in chunks, avoiding Crystal IO#read_fully's Int32 overflow
      # on buffers > 2 GB. The 27B's embedding and lm_head are both 2.54 GB bf16.
      private def read_fully_large(ptr : Pointer(UInt8), size : Int64)
        remaining = size
        offset = 0_i64
        while remaining > 0
          n = Math.min(remaining, 1_073_741_824_i64).to_i32
          @io.read_fully(Slice.new(ptr + offset, n))
          offset += n
          remaining -= n
        end
      end

      # intermediate raises the high-water mark permanently even with a collect after every
      # layer. Streaming bf16 straight from the read buffer into the transposed destination keeps
      # per-tensor churn to one matrix plus one byte buffer.
      def read_matrix_transposed(name : String) : SimpleMatrix
        info = @tensors[name]? || raise "Tensor '#{name}' not found"
        shape = info.shape
        return read_matrix(name) if shape.size == 1

        rows, cols = matrix_dimensions(name, shape)
        dst = SimpleMatrix.new(cols, rows)
        byte_count = (info.data_offset_end - info.data_offset_start).to_i64
        @io.seek(@data_offset + info.data_offset_start)
        raw = Pointer(UInt8).malloc(byte_count)
        read_fully_large(raw, byte_count)

        case info.dtype
        when .f32?
          ptr = raw.as(Pointer(Float32))
          rows.times { |i| cols.times { |j| dst[j, i] = ptr[i * cols + j] } }
        when .bf16?
          ptr = raw.as(Pointer(UInt16))
          rows.times do |i|
            cols.times do |j|
              bits = ptr[i * cols + j].to_u32 << 16
              dst[j, i] = pointerof(bits).as(Pointer(Float32)).value
            end
          end
        when .f16?
          ptr = raw.as(Pointer(UInt16))
          rows.times { |i| cols.times { |j| dst[j, i] = f16_to_f32(ptr[i * cols + j]) } }
        else
          # Uncommon dtypes fall back to the general reader; correctness over peak memory.
          src = read_matrix(name)
          src.rows.times { |i| src.cols.times { |j| dst[j, i] = src[i, j] } }
        end
        dst
      end

      def read_matrix(name : String) : SimpleMatrix
        info = @tensors[name]? || raise "Tensor '#{name}' not found"
        rows, cols = matrix_dimensions(name, info.shape)

        m = SimpleMatrix.new(rows, cols)
        count = rows * cols
        byte_count = (info.data_offset_end - info.data_offset_start).to_i64
        @io.seek(@data_offset + info.data_offset_start)

        case info.dtype
        when .f32?
          # Fast path: raw memcpy (F32 LE on disk -> F32 LE in memory)
          expected = count.to_i64 * 4
          raise "SafeTensors: tensor '#{name}' byte_count #{byte_count} != expected #{expected}" if byte_count != expected
          raw_ptr = Pointer(UInt8).malloc(byte_count)
          read_fully_large(raw_ptr, byte_count)
          raw_ptr.copy_to(m.data.to_unsafe.as(Pointer(UInt8)), byte_count)
        when .bf16?
          # Stream bf16 -> fp32 in chunks to avoid a single 2.5 GB Bytes allocation.
          # Crystal's Bytes.new and IO#read_fully overflow on > 2 GB because the GC allocation
          # and the read loop use Int32 internally.
          chunk_elems = 1_048_576 # 1M elements = 2 MB bf16 per chunk
          chunk_buf = Bytes.new(chunk_elems * 2)
          offset = 0
          remaining = count
          while remaining > 0
            n = Math.min(remaining, chunk_elems)
            @io.read_fully(chunk_buf[0, n * 2])
            ptr = chunk_buf.to_unsafe.as(Pointer(UInt16))
            n.times do |i|
              bits = ptr[i].to_u32 << 16
              m.data[offset + i] = pointerof(bits).as(Pointer(Float32)).value
            end
            offset += n
            remaining -= n
          end
        when .f16?
          raw_ptr = Pointer(UInt8).malloc(byte_count)
          read_fully_large(raw_ptr, byte_count)
          ptr = raw_ptr.as(Pointer(UInt16))
          count.times { |i| m.data[i] = f16_to_f32(ptr[i]) }
        else
          # Remaining dtypes (f64 etc.) through the general reader.
          data = read_f32(name)
          data.size.times { |i| m.data[i] = data[i] }
        end
        m
      end

      private def matrix_dimensions(name : String, shape : Array(Int64)) : {Int32, Int32}
        case shape.size
        when 1
          {1, shape[0].to_i32}
        when 2
          {shape[0].to_i32, shape[1].to_i32}
        when 3
          # Depthwise convolution weights [channels, 1, kernel] have a matrix layout.
          return {shape[0].to_i32, shape[2].to_i32} if shape[1] == 1
          raise ArgumentError.new("Cannot read tensor '#{name}' with shape #{shape} as matrix")
        else
          raise ArgumentError.new("Cannot read tensor '#{name}' with shape #{shape} as matrix")
        end
      end

      private def f16_to_f32(bits : UInt16) : Float32
        sign = (bits >> 15).to_u32
        exp = ((bits >> 10) & 0x1F).to_u32
        mant = (bits & 0x3FF).to_u32

        if exp == 0
          # Subnormal or zero
          if mant == 0
            f32_bits = sign << 31
          else
            # Subnormal: normalize
            e = -14
            m = mant
            while (m & 0x400) == 0
              m <<= 1
              e -= 1
            end
            m &= 0x3FF
            f32_bits = (sign << 31) | ((127 + e).to_u32 << 23) | (m.to_u32 << 13)
          end
        elsif exp == 31
          # Inf or NaN
          f32_bits = (sign << 31) | (0xFF_u32 << 23) | (mant.to_u32 << 13)
        else
          # Normal
          f32_bits = (sign << 31) | ((exp + 112).to_u32 << 23) | (mant.to_u32 << 13)
        end

        pointerof(f32_bits).as(Pointer(Float32)).value
      end

      private def bf16_to_f32(bits : UInt16) : Float32
        # BF16 is just the upper 16 bits of F32
        f32_bits = bits.to_u32 << 16
        pointerof(f32_bits).as(Pointer(Float32)).value
      end
    end

    # A model split across multiple .safetensors shards (large models ship as
    # model-00001-of-0000N.safetensors + a model.safetensors.index.json whose
    # "weight_map" maps each tensor name to its shard file). Presents the same
    # read interface as File, routing each tensor read to the owning shard.
    class ShardedFile
      @shards : Hash(String, File) # shard filename -> open File
      @owner : Hash(String, File)  # tensor name -> owning shard File

      def initialize(model_dir : String, index_path : String)
        index = JSON.parse(::File.read(index_path))
        weight_map = index["weight_map"].as_h
        @shards = Hash(String, File).new
        @owner = Hash(String, File).new
        weight_map.each do |tensor, shard_any|
          shard = shard_any.as_s
          f = (@shards[shard] ||= File.new(::File.join(model_dir, shard)))
          @owner[tensor] = f
        end
      end

      def has_tensor?(name : String) : Bool
        @owner.has_key?(name)
      end

      def tensor_names : Array(String)
        @owner.keys
      end

      def read_f32(name : String) : Array(Float32)
        (@owner[name]? || raise "Tensor '#{name}' not found in any shard").read_f32(name)
      end

      def read_f64(name : String) : Array(Float64)
        (@owner[name]? || raise "Tensor '#{name}' not found in any shard").read_f64(name)
      end

      def read_matrix(name : String) : SimpleMatrix
        (@owner[name]? || raise "Tensor '#{name}' not found in any shard").read_matrix(name)
      end

      def read_matrix_transposed(name : String) : SimpleMatrix
        (@owner[name]? || raise "Tensor '#{name}' not found in any shard").read_matrix_transposed(name)
      end

      def read_rows(name : String, rows : Array(Int32)) : SimpleMatrix
        (@owner[name]? || raise "Tensor '#{name}' not found in any shard").read_rows(name, rows)
      end

      # Shape and dtype of a tensor, from its owning shard's header.
      def tensors : Hash(String, TensorInfo)
        @tensor_infos ||= begin
          h = Hash(String, TensorInfo).new
          @owner.each { |name, f| (info = f.tensors[name]?) && (h[name] = info) }
          h
        end
      end

      @tensor_infos : Hash(String, TensorInfo)? = nil

      def close
        @shards.each_value(&.close)
      end
    end
  end
end
