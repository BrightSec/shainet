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
