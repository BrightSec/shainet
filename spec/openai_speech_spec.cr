require "spec"
require "../examples/openai_speech"

private SPEAKERS    = ["aiden", "ryan", "vivian"]
private LANGUAGES   = ["chinese", "english"]
private NO_SPEAKERS = [] of String

private def parse(body : String) : OpenAISpeech::Request
  OpenAISpeech.parse(body, SPEAKERS, LANGUAGES)
end

private def rejects(body : String, message : String)
  ex = expect_raises(OpenAISpeech::RequestError) { parse(body) }
  ex.message.to_s.should contain(message)
end

describe OpenAISpeech do
  it "parses an OpenAI speech request with defaults" do
    r = parse(%({"model":"tts-1","input":"Hello there.","voice":"Ryan"}))
    r.input.should eq("Hello there.")
    r.voice.should eq("ryan")
    r.format.should eq("wav")
    r.language.should eq("auto")
    r.instructions.should be_nil
    r.model.should eq("tts-1")
  end

  it "accepts pcm, a language, speed 1, instructions and the object form of voice" do
    r = parse(%({"input":"x","voice":{"id":"vivian"},"response_format":"PCM","language":"English","speed":1,"instructions":"calm"}))
    r.voice.should eq("vivian")
    r.format.should eq("pcm")
    r.language.should eq("english")
    r.instructions.should eq("calm")
    OpenAISpeech.content_type(r.format).should eq("audio/pcm")
  end

  it "rejects what it cannot serve, naming the alternatives" do
    rejects(%({"voice":"ryan"}), "'input' is required")
    rejects(%({"input":"  ","voice":"ryan"}), "must not be empty")
    rejects(%({"input":"#{"a" * 4097}","voice":"ryan"}), "limit is 4096")
    rejects(%({"input":"hi"}), "Voices: aiden, ryan, vivian")
    rejects(%({"input":"hi","voice":"alloy"}), "Unknown voice 'alloy'")
    rejects(%({"input":"hi","voice":"ryan","response_format":"mp3"}), "Supported: wav, pcm")
    rejects(%({"input":"hi","voice":"ryan","speed":1.5}), "1.0 only")
    rejects(%({"input":"hi","voice":"ryan","language":"klingon"}), "Languages: auto, chinese, english")
    rejects(%({"input":"hi","voice":"ryan","stream_format":"sse"}), "not supported")
    rejects(%([1, 2]), "JSON object")
    rejects(%({bad), "Invalid request body")
  end

  it "takes a voice-design description from instructions, or from voice when that is all a client sends" do
    r = OpenAISpeech.parse(%({"input":"x","voice":"ignored","instructions":"an old raspy man"}), NO_SPEAKERS, LANGUAGES, design: true)
    r.voice.should eq("")
    r.instructions.should eq("an old raspy man")
    r = OpenAISpeech.parse(%({"input":"x","voice":"a booming warlord"}), NO_SPEAKERS, LANGUAGES, design: true)
    r.instructions.should eq("a booming warlord")
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x"}), NO_SPEAKERS, LANGUAGES, design: true) }
    ex.message.to_s.should contain("describe the voice")
  end

  it "lists saved voices for a Base model and points at voice creation" do
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x","voice":"hermit"}), NO_SPEAKERS, LANGUAGES, clone: true) }
    ex.message.to_s.should contain("none yet")
    ex.message.to_s.should contain("POST /v1/audio/voices")
    OpenAISpeech.parse(%({"input":"x","voice":"Hermit"}), ["hermit"], LANGUAGES, clone: true).voice.should eq("hermit")
  end

  it "parses a voice-creation request and refuses unsafe names" do
    v = OpenAISpeech.parse_voice_create(%({"name":"Old_Hermit","audio":"data:audio/wav;base64,UklGRg==","text":"hi"}))
    v.name.should eq("old_hermit")
    String.new(v.audio).should eq("RIFF")
    v.text.should eq("hi")
    OpenAISpeech.parse_voice_create(%({"name":"a","audio":"UklGRg=="})).text.should be_nil
    ["../etc", "a/b", "", ".hidden", "x" * 65].each do |bad|
      expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse_voice_create(%({"name":#{bad.to_json},"audio":"UklGRg=="})) }
    end
    expect_raises(OpenAISpeech::RequestError, /required/) { OpenAISpeech.parse_voice_create(%({"name":"a"})) }
  end

  it "encodes pcm as clamped 16-bit little-endian samples" do
    b = OpenAISpeech.pcm16([0.0_f32, 1.0_f32, -2.0_f32])
    b.size.should eq(6)
    (0...3).map { |i| IO::ByteFormat::LittleEndian.decode(Int16, b[2 * i, 2]) }.should eq([0, 32767, -32767])
  end

  it "lists voices and languages" do
    j = JSON.parse(OpenAISpeech.voices_json("m", SPEAKERS, LANGUAGES))
    j["voices"].as_a.map(&.as_s).should eq(SPEAKERS)
    j["languages"].as_a.first.as_s.should eq("auto")
  end
end
