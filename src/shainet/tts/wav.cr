module SHAInet
  # Minimal RIFF/WAVE writer: mono 16-bit PCM from float samples in [-1, 1].
  module WAV
    def self.encode(samples : Array(Float32), sample_rate : Int32) : Bytes
      io = IO::Memory.new(44 + samples.size * 2)
      write(io, samples, sample_rate)
      io.to_slice
    end

    def self.write(path : String, samples : Array(Float32), sample_rate : Int32) : Nil
      File.open(path, "wb") { |f| write(f, samples, sample_rate) }
    end

    # Read a WAV file as mono float samples: 8/16/24/32-bit PCM or 32/64-bit float, channels averaged.
    # Returns {samples, sample_rate}.
    def self.read(path : String) : {Array(Float32), Int32}
      File.open(path, "rb") { |f| read(f) }
    end

    def self.read(io : IO) : {Array(Float32), Int32}
      le = IO::ByteFormat::LittleEndian
      head = Bytes.new(12)
      io.read_fully(head)
      raise ArgumentError.new("not a RIFF/WAVE file") unless String.new(head[0, 4]) == "RIFF" && String.new(head[8, 4]) == "WAVE"
      format = channels = rate = bits = 0
      loop do
        id = Bytes.new(4)
        io.read_fully(id)
        size = io.read_bytes(UInt32, le).to_i64
        case String.new(id)
        when "fmt "
          fmt = Bytes.new(size)
          io.read_fully(fmt)
          format = le.decode(UInt16, fmt[0, 2]).to_i
          channels = le.decode(UInt16, fmt[2, 2]).to_i
          rate = le.decode(UInt32, fmt[4, 4]).to_i
          bits = le.decode(UInt16, fmt[14, 2]).to_i
          format = le.decode(UInt16, fmt[24, 2]).to_i if format == 0xFFFE && size >= 26 # WAVE_FORMAT_EXTENSIBLE
        when "data"
          raise ArgumentError.new("WAV data before its fmt chunk") if channels == 0
          data = Bytes.new(size)
          io.read_fully(data)
          return {decode(data, format, channels, bits), rate}
        else
          io.skip(size + (size & 1))
        end
      end
    end

    private def self.decode(data : Bytes, format : Int32, channels : Int32, bits : Int32) : Array(Float32)
      le = IO::ByteFormat::LittleEndian
      width = bits // 8
      frames = data.size // (width * channels)
      Array(Float32).new(frames) do |f|
        acc = 0.0
        channels.times do |ch|
          o = (f * channels + ch) * width
          acc += case {format, bits}
                 when {1, 8}  then (data[o].to_i - 128) / 128.0
                 when {1, 16} then le.decode(Int16, data[o, 2]) / 32768.0
                 when {1, 24} then ((data[o].to_i32 | (data[o + 1].to_i32 << 8) | (data[o + 2].to_i32 << 16)) << 8 >> 8) / 8388608.0
                 when {1, 32} then le.decode(Int32, data[o, 4]) / 2147483648.0
                 when {3, 32} then le.decode(Float32, data[o, 4]).to_f64
                 when {3, 64} then le.decode(Float64, data[o, 8])
                 else              raise ArgumentError.new("unsupported WAV encoding: format #{format}, #{bits}-bit")
                 end
        end
        (acc / channels).to_f32
      end
    end

    # Band-limited resampling (Hann-windowed sinc, 32 zero crossings), for reference clips that are
    # not at the model's 24 kHz.
    def self.resample(samples : Array(Float32), from : Int32, to : Int32) : Array(Float32)
      return samples if from == to
      ratio = to.to_f64 / from
      cutoff = Math.min(1.0, ratio) * 0.97
      half = 32
      n = (samples.size * ratio).ceil.to_i
      Array(Float32).new(n) do |i|
        center = i / ratio
        lo = (center - half / cutoff).floor.to_i
        hi = (center + half / cutoff).ceil.to_i
        acc = 0.0
        (lo..hi).each do |j|
          next if j < 0 || j >= samples.size
          x = (j - center) * cutoff
          sinc = x.abs < 1e-9 ? 1.0 : Math.sin(Math::PI * x) / (Math::PI * x)
          win = x.abs >= half ? 0.0 : 0.5 + 0.5 * Math.cos(Math::PI * x / half)
          acc += sinc * win * cutoff * samples[j]
        end
        acc.to_f32
      end
    end

    def self.write(io : IO, samples : Array(Float32), sample_rate : Int32) : Nil
      le = IO::ByteFormat::LittleEndian
      data_bytes = samples.size * 2
      io << "RIFF"
      io.write_bytes((36 + data_bytes).to_u32, le)
      io << "WAVEfmt "
      io.write_bytes(16_u32, le) # fmt chunk size
      io.write_bytes(1_u16, le)  # PCM
      io.write_bytes(1_u16, le)  # mono
      io.write_bytes(sample_rate.to_u32, le)
      io.write_bytes((sample_rate * 2).to_u32, le) # byte rate
      io.write_bytes(2_u16, le)                    # block align
      io.write_bytes(16_u16, le)                   # bits per sample
      io << "data"
      io.write_bytes(data_bytes.to_u32, le)
      samples.each { |s| io.write_bytes((s.clamp(-1.0_f32, 1.0_f32) * 32767.0_f32).round.to_i16, le) }
    end
  end
end
