require "./spec_helper"

describe SHAInet::WAV do
  it "writes a mono 16-bit PCM RIFF header and clamped samples" do
    b = SHAInet::WAV.encode([0.0_f32, 1.0_f32, -1.0_f32, 2.0_f32], 24000)
    b.size.should eq(44 + 8)
    String.new(b[0, 4]).should eq("RIFF")
    String.new(b[8, 8]).should eq("WAVEfmt ")
    le = IO::ByteFormat::LittleEndian
    le.decode(UInt32, b[4, 4]).should eq(36 + 8)
    le.decode(UInt16, b[22, 2]).should eq(1)     # channels
    le.decode(UInt32, b[24, 4]).should eq(24000) # sample rate
    le.decode(UInt16, b[34, 2]).should eq(16)    # bits
    String.new(b[36, 4]).should eq("data")
    le.decode(UInt32, b[40, 4]).should eq(8)
    (0...4).map { |i| le.decode(Int16, b[44 + 2 * i, 2]) }.should eq([0, 32767, -32767, 32767])
  end
end
